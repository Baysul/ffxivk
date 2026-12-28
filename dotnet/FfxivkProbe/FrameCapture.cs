using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json.Nodes;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.System.Resource;
using FFXIVClientStructs.FFXIV.Client.System.Resource.Handle;
using FFXIVClientStructs.Interop;
using FFXIVClientStructs.STD;

namespace FfxivkProbe;

/// <summary>Records one whole frame, to replay without the game.</summary>
/// <remarks>The native library records everything but the shaders. D3D11 does not give their bytecode back and the engine
/// keeps it for vertex shaders only, so this finds out which file each one came from and saves those files. The format of
/// the table is in crates/ffxivk-frame/src/shaders.rs.</remarks>
internal sealed unsafe class FrameCapture(string directory)
{
    private const uint ShaderPackageType = 0x7368706B; // "shpk"
    private const uint ShaderCodeType = 0x73686364; // "shcd"
    private const int VertexShaderObject = 0x70;

    private sealed record Source(string Path, int Index, nint EngineObject);

    private readonly byte[] directoryText = Encoding.UTF8.GetBytes(directory);
    private readonly byte[] gameVersion = Encoding.UTF8.GetBytes(ReadGameVersion());
    private readonly byte[] modules = Encoding.UTF8.GetBytes(string.Join('\n', ListModules()));
    private readonly nint moduleBase = Process.GetCurrentProcess().MainModule!.BaseAddress;

    /// <summary>Starts to record the queue that is about to run, on the thread that runs it.</summary>
    public bool Begin(ImmediateContext* context, RenderCommandBufferGroup* commands, uint count)
    {
        var device = Device.Instance();
        fixed (byte* directoryStart = directoryText, gameVersionStart = gameVersion, modulesStart = modules)
        {
            var request = new Native.CaptureRequest
            {
                Directory = directoryStart,
                DirectoryLength = (nuint)directoryText.Length,
                GameVersion = gameVersionStart,
                GameVersionLength = (nuint)gameVersion.Length,
                Modules = modulesStart,
                ModulesLength = (nuint)modules.Length,
                ModuleBase = (ulong)moduleBase,
                GameDevice = (ulong)device,
                ImmediateContext = (ulong)context,
                Entries = (ulong)commands,
                EntryCount = count,
                D3DContext = device->D3D11DeviceContext,
            };
            return Native.CaptureBegin(&request) != 0;
        }
    }

    /// <summary>Saves the shaders and returns what to tell the user. Call it on the framework thread, right after the
    /// frame, while its shaders are still loaded.</summary>
    public IEnumerable<string> Finish(IDataManager data)
    {
        var text = Native.CaptureReport();
        File.WriteAllText(Path.Combine(directory, "report.json"), text);
        var report = JsonNode.Parse(text)!;
        if (report["failure"] is { } failure)
            return [$"The frame was not recorded: {failure}"];

        var missing = SaveShaders(report["shaders"]!.AsArray(), data);
        List<string> lines =
        [
            $"Recorded {report["draws"]} draws and {report["calls"]} calls in {report["milliseconds"]} ms, {report["megabytes"]} MB: {directory}",
            .. report["problems"]!.AsArray().Select(problem => $"Problem: {problem}"),
        ];
        if (missing.Count > 0)
            lines.Add($"Problem: no file found for {missing.Count} shaders: {string.Join(", ", missing)}");
        return lines;
    }

    /// <summary>Returns the shaders that no file was found for.</summary>
    private List<string> SaveShaders(JsonArray used, IDataManager data)
    {
        var sources = FindSources();
        var files = new Dictionary<string, string?>();
        var table = new StringBuilder();
        var missing = new List<string>();
        Directory.CreateDirectory(Path.Combine(directory, "shaders"));
        foreach (var shader in used)
        {
            // "Vertex" becomes "vs", and so on.
            var stage = $"{char.ToLowerInvariant(shader!["stage"]!.GetValue<string>()[0])}s";
            var address = (nint)shader["object"]!.GetValue<ulong>();
            if (!sources.TryGetValue((stage, address), out var source))
            {
                missing.Add($"{stage} 0x{address:x}");
                continue;
            }
            if (!files.TryGetValue(source.Path, out var file))
            {
                if (ReadFile(source.Path, data) is { } bytes)
                {
                    file = $"{files.Count:d3}-{Path.GetFileName(source.Path)}";
                    File.WriteAllBytes(Path.Combine(directory, "shaders", file), bytes);
                }
                files.Add(source.Path, file);
            }
            if (file is null)
                missing.Add($"{stage} {source.Path}");
            else
                table.Append($"0x{address:x}\t0x{source.EngineObject:x}\t{stage}\t{file}\t{source.Index}\n");
        }
        File.WriteAllText(Path.Combine(directory, "shaders.tsv"), table.ToString());
        return missing;
    }

    /// <summary>Finds every loaded shader, by stage and D3D11 object.</summary>
    private static Dictionary<(string Stage, nint Object), Source> FindSources()
    {
        var sources = new Dictionary<(string, nint), Source>();
        foreach (ref var container in ResourceManager.Instance()->ResourceGraph->Containers)
        {
            foreach (var types in container.CategoryMaps)
            {
                if (types.Value == null)
                    continue;
                foreach (var type in *types.Value)
                {
                    if (type.Item1 is not (ShaderPackageType or ShaderCodeType) || type.Item2.Value == null)
                        continue;
                    foreach (var entry in *type.Item2.Value)
                        AddShaders(sources, entry.Item2.Value, type.Item1 == ShaderPackageType);
                }
            }
        }
        return sources;
    }

    private static void AddShaders(Dictionary<(string, nint), Source> sources, ResourceHandle* handle, bool isPackage)
    {
        if (handle == null)
            return;
        var path = handle->FileName.ToString();
        if (isPackage)
        {
            var package = ((ShaderPackageResourceHandle*)handle)->ShaderPackage;
            if (package == null)
                return;
            AddStage("vs", package->VertexShaders.Vector, shader => (nint)shader->DirectXObject);
            AddStage("ps", package->PixelShaders.Vector, shader => (nint)shader->DirectXObject);
            AddStage("hs", package->HullShaders.Vector, shader => (nint)shader->DirectXObject);
            AddStage("ds", package->DomainShaders.Vector, shader => (nint)shader->DirectXObject);
            AddStage("gs", package->GeometryShaders.Vector, shader => (nint)shader->DirectXObject);
            return;
        }

        // The handle does not say which stage this is, but its object can only be in use for the right one.
        var code = (nint)((ShaderCodeResourceHandle*)handle)->Shader;
        if (code == 0)
            return;
        Add("vs", 0, code, Memory.Read<nint>((nuint)code + VertexShaderObject) ?? 0);
        foreach (var stage in (string[])["ps", "hs", "ds", "gs", "cs"])
            Add(stage, 0, code, (nint)((PixelShader*)code)->DirectXObject);

        void AddStage<T>(string stage, StdVector<Pointer<T>> shaders, ObjectOf<T> objectOf) where T : unmanaged
        {
            for (var index = 0; index < shaders.Count; index++)
            {
                if (shaders[index].Value is var shader && shader != null)
                    Add(stage, index, (nint)shader, objectOf(shader));
            }
        }

        void Add(string stage, int index, nint engineObject, nint d3dObject)
        {
            if (d3dObject != 0)
                sources.TryAdd((stage, d3dObject), new Source(path, index, engineObject));
        }
    }

    private delegate nint ObjectOf<T>(T* shader) where T : unmanaged;

    private static byte[]? ReadFile(string path, IDataManager data)
    {
        // Penumbra names a replaced file "|collection|path on disk".
        if (path.StartsWith('|'))
            path = path[(path.IndexOf('|', 1) + 1)..];
        if (!Path.IsPathRooted(path))
            return data.GetFile(path)?.Data;
        return File.Exists(path) ? File.ReadAllBytes(path) : null;
    }

    private static string ReadGameVersion() =>
        File.ReadAllText(Path.Combine(Path.GetDirectoryName(Environment.ProcessPath)!, "ffxivgame.ver")).Trim();

    private static IEnumerable<string> ListModules()
    {
        using var process = Process.GetCurrentProcess();
        return [.. process.Modules.Cast<ProcessModule>().Select(module => module.FileName)];
    }
}

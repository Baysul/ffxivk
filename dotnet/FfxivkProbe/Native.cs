using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

namespace FfxivkProbe;

/// <summary>The exports of ffxivk_probe.dll (tools/ffxivk-probe).</summary>
internal static unsafe class Native
{
    private const string Dll = "ffxivk_probe";
    private const uint ExpectedVersion = 2;

    private static nint library;

    static Native() => NativeLibrary.SetDllImportResolver(typeof(Native).Assembly, (name, _, _) => name == Dll ? library : 0);

    /// <summary>Loads a copy named after its content, so a rebuild never rewrites a file the game has mapped. It is never
    /// unloaded: the render thread may still be in it when the hook is removed.</summary>
    public static void Load(string pluginDirectory, string copyDirectory)
    {
        var bytes = File.ReadAllBytes(Path.Combine(pluginDirectory, $"{Dll}.dll"));
        var hash = Convert.ToHexStringLower(SHA256.HashData(bytes))[..16];
        var copy = Path.Combine(copyDirectory, $"{Dll}_{hash}.dll");
        if (!File.Exists(copy))
        {
            Directory.CreateDirectory(copyDirectory);
            File.WriteAllBytes($"{copy}.tmp", bytes);
            File.Move($"{copy}.tmp", copy, true);
        }
        library = NativeLibrary.Load(copy);
        if (Version() != ExpectedVersion)
            throw new InvalidOperationException($"{copy} is version {Version()}, expected {ExpectedVersion}");
        Marshal.PrelinkAll(typeof(Native));
    }

    public static string Report()
    {
        // The hook and the audit are off by now, so the length cannot change between the two calls.
        var buffer = new byte[Report(null, 0)];
        fixed (byte* pointer = buffer)
            Report(pointer, (nuint)buffer.Length);
        return Encoding.UTF8.GetString(buffer);
    }

    [DllImport(Dll, EntryPoint = "ffxivk_probe_version")] private static extern uint Version();
    [DllImport(Dll, EntryPoint = "ffxivk_probe_report")] private static extern nuint Report(byte* buffer, nuint capacity);
    [DllImport(Dll, EntryPoint = "ffxivk_probe_frame")] public static extern void Frame(void* device, void* entries, uint count);
    [DllImport(Dll, EntryPoint = "ffxivk_probe_frame_end")] public static extern void FrameEnd();
    [DllImport(Dll, EntryPoint = "ffxivk_probe_attach")] public static extern byte Attach(uint index, nint target);
    [DllImport(Dll, EntryPoint = "ffxivk_probe_detach")] public static extern uint Detach();
    [DllImport(Dll, EntryPoint = "ffxivk_probe_reset")] public static extern void Reset();
}

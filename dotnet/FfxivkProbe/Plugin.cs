using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using Dalamud.Game.Command;
using Dalamud.Hooking;
using Dalamud.IoC;
using Dalamud.Plugin;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;

namespace FfxivkProbe;

public sealed unsafe class Plugin : IDalamudPlugin
{
    private const string Command = "/ffxivkprobe";
    private const string FrameArgument = "frame";
    private const string Tag = "ffxivk";

    [PluginService] private static IDalamudPluginInterface PluginInterface { get; set; } = null!;
    [PluginService] private static IGameInteropProvider Interop { get; set; } = null!;
    [PluginService] private static ICommandManager CommandManager { get; set; } = null!;
    [PluginService] private static IChatGui Chat { get; set; } = null!;
    [PluginService] private static IPluginLog Log { get; set; } = null!;
    [PluginService] private static IFramework Framework { get; set; } = null!;
    [PluginService] private static IDataManager Data { get; set; } = null!;

    private readonly Hook<ProcessCommandsDelegate> hook;
    private bool[] audited = [];
    private bool counting;

    /// <summary>The recording that the next frame is for.</summary>
    private FrameCapture? waiting;

    private delegate void ProcessCommandsDelegate(ImmediateContext* context, RenderCommandBufferGroup* commands, uint count);

    public Plugin()
    {
        Native.Load(PluginInterface.AssemblyLocation.DirectoryName!, Path.Combine(PluginInterface.ConfigDirectory.FullName, "native"));
        hook = Interop.HookFromAddress<ProcessCommandsDelegate>((nint)ImmediateContext.MemberFunctionPointers.ProcessCommands, OnProcessCommands);
        CommandManager.AddHandler(Command, new CommandInfo(OnCommand) { HelpMessage = $"Start counting, or stop and write the report. \"{Command} {FrameArgument}\" records one whole frame, which stops the game for some seconds." });
    }

    public void Dispose()
    {
        CommandManager.RemoveHandler(Command);
        if (counting)
            Audit.Stop();
        hook.Dispose();
    }

    private void OnProcessCommands(ImmediateContext* context, RenderCommandBufferGroup* commands, uint count)
    {
        if (Interlocked.Exchange(ref waiting, null) is { } capture)
        {
            var recording = capture.Begin(context, commands, count);
            hook.Original(context, commands, count);
            if (recording)
                Native.CaptureEnd();
            Framework.RunOnTick(() => FinishFrame(capture));
        }
        else if (counting)
        {
            Native.Frame(Device.Instance(), commands, count);
            hook.Original(context, commands, count);
            Native.FrameEnd();
        }
        else
        {
            hook.Original(context, commands, count);
        }
    }

    private void OnCommand(string command, string arguments)
    {
        if (arguments.Trim() == FrameArgument)
            StartFrame();
        else if (counting)
            StopCounting();
        else
            StartCounting();
    }

    private void StartFrame()
    {
        if (hook.IsEnabled)
        {
            Chat.PrintError($"Stop the other recording first, with {Command}.", Tag);
            return;
        }
        try
        {
            var directory = Path.Combine(PluginInterface.ConfigDirectory.FullName, "frames", $"{DateTime.Now:yyyyMMdd-HHmmss}");
            Directory.CreateDirectory(directory);
            waiting = new FrameCapture(directory);
            hook.Enable();
        }
        catch (Exception e)
        {
            Fail(e, "The frame could not be recorded");
        }
    }

    private void FinishFrame(FrameCapture capture)
    {
        hook.Disable();
        try
        {
            foreach (var line in capture.Finish(Data))
                Chat.Print(line, Tag);
        }
        catch (Exception e)
        {
            Fail(e, "The recording could not be finished");
        }
    }

    private void StartCounting()
    {
        if (hook.IsEnabled)
        {
            Chat.PrintError("A frame is being recorded.", Tag);
            return;
        }
        Native.Reset();
        audited = Audit.Start(PluginInterface.UiBuilder.DeviceHandle);
        counting = true;
        hook.Enable();
        Chat.Print($"Counting. {Command} again to stop.", Tag);
    }

    private void StopCounting()
    {
        hook.Disable();
        counting = false;
        var changed = Audit.Stop();
        try
        {
            var path = Path.Combine(PluginInterface.ConfigDirectory.FullName, $"census-{DateTime.Now:yyyyMMdd-HHmmss}.json");
            File.WriteAllText(path, Annotate(Native.Report(), changed));
            Chat.Print($"Wrote {path}", Tag);
        }
        catch (Exception e)
        {
            Fail(e, "The report could not be written");
        }
    }

    private static void Fail(Exception e, string what)
    {
        Log.Error(e, what);
        Chat.PrintError($"{what}. See /xllog.", Tag);
    }

    /// <summary>Says where each function and caller is, because addresses mean nothing after the game exits.</summary>
    private string Annotate(string report, uint changed)
    {
        var root = JsonNode.Parse(report)!;
        root["audited"] = new JsonArray([.. audited.Select(on => JsonValue.Create(on))]);
        root["audited_objects_changed_by_others"] = changed;
        using var process = Process.GetCurrentProcess();
        var modules = process.Modules.Cast<ProcessModule>().ToArray();
        foreach (var entry in root["callbacks"]!.AsArray().Concat(root["calls"]!.AsArray()))
        {
            var address = entry!["function"]!.GetValue<ulong>();
            var module = modules.FirstOrDefault(m => address >= (ulong)m.BaseAddress && address < (ulong)m.BaseAddress + (ulong)m.ModuleMemorySize);
            entry["location"] = module is null ? ManagedCode.Name(address) ?? "outside every module" : $"{module.ModuleName}+0x{address - (ulong)module.BaseAddress:x}";
        }
        return root.ToJsonString(new JsonSerializerOptions { WriteIndented = true });
    }
}

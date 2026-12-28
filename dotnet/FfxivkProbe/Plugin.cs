using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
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

    [PluginService] private static IDalamudPluginInterface PluginInterface { get; set; } = null!;
    [PluginService] private static IGameInteropProvider Interop { get; set; } = null!;
    [PluginService] private static ICommandManager CommandManager { get; set; } = null!;
    [PluginService] private static IChatGui Chat { get; set; } = null!;
    [PluginService] private static IPluginLog Log { get; set; } = null!;

    private readonly Hook<ProcessCommandsDelegate> hook;
    private bool[] audited = [];

    private delegate void ProcessCommandsDelegate(ImmediateContext* context, RenderCommandBufferGroup* commands, uint count);

    public Plugin()
    {
        Native.Load(PluginInterface.AssemblyLocation.DirectoryName!, Path.Combine(PluginInterface.ConfigDirectory.FullName, "native"));
        hook = Interop.HookFromAddress<ProcessCommandsDelegate>((nint)ImmediateContext.MemberFunctionPointers.ProcessCommands, OnProcessCommands);
        CommandManager.AddHandler(Command, new CommandInfo(OnCommand) { HelpMessage = "Start recording, or stop and write the report." });
    }

    public void Dispose()
    {
        CommandManager.RemoveHandler(Command);
        if (hook.IsEnabled)
            Audit.Stop();
        hook.Dispose();
    }

    private void OnProcessCommands(ImmediateContext* context, RenderCommandBufferGroup* commands, uint count)
    {
        Native.Frame(Device.Instance(), commands, count);
        hook.Original(context, commands, count);
        Native.FrameEnd();
    }

    private void OnCommand(string command, string arguments)
    {
        if (!hook.IsEnabled)
        {
            Native.Reset();
            audited = Audit.Start(PluginInterface.UiBuilder.DeviceHandle);
            hook.Enable();
            Chat.Print($"Recording. {Command} again to stop.", "ffxivk");
            return;
        }
        hook.Disable();
        var changed = Audit.Stop();
        try
        {
            var path = Path.Combine(PluginInterface.ConfigDirectory.FullName, $"census-{DateTime.Now:yyyyMMdd-HHmmss}.json");
            File.WriteAllText(path, Annotate(Native.Report(), changed));
            Chat.Print($"Wrote {path}", "ffxivk");
        }
        catch (Exception e)
        {
            Log.Error(e, "The report could not be written");
            Chat.PrintError("The report could not be written. See /xllog.", "ffxivk");
        }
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

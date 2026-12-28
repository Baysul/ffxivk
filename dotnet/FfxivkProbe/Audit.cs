using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;

namespace FfxivkProbe;

/// <summary>Points the native audit at the D3D11 objects in use, and keeps them alive meanwhile.</summary>
/// <remarks>The game may hold ReShade's wrappers, while Dalamud and the plugins that ask it for a device hold what is
/// inside. Without ReShade both are the same object, and the second attach is refused.</remarks>
internal static unsafe class Audit
{
    private const int GetImmediateContext = 40;
    private static readonly Guid Device3D11 = new("db6f6ddb-ac77-4e88-8253-819df9bbf140");

    private static readonly List<nint> Held = [];

    /// <summary>Returns which objects are audited, in the native library's order.</summary>
    public static bool[] Start(nint dalamudDevice)
    {
        var device = Device.Instance();
        nint innerDevice = 0, innerContext = 0;
        if (dalamudDevice != 0 && Marshal.QueryInterface(dalamudDevice, in Device3D11, out innerDevice) >= 0)
            ((delegate* unmanaged<nint, nint*, void>)(*(nint**)innerDevice)[GetImmediateContext])(innerDevice, &innerContext);

        nint[] objects = [(nint)device->D3D11DeviceContext, (nint)device->D3D11Forwarder, (nint)device->SwapChain->DXGISwapChain, innerContext, innerDevice];
        foreach (var target in objects.AsSpan(0, 3))
        {
            if (target != 0)
                Marshal.AddRef(target);
        }
        foreach (var target in objects)
        {
            if (target != 0)
                Held.Add(target);
        }

        var attached = new bool[objects.Length];
        for (var index = 0; index < objects.Length; index++)
            attached[index] = Native.Attach((uint)index, objects[index]) != 0;
        return attached;
    }

    /// <summary>Returns how many objects another program had changed meanwhile.</summary>
    public static uint Stop()
    {
        var changed = Native.Detach();
        foreach (var target in Held)
            Marshal.Release(target);
        Held.Clear();
        return changed;
    }
}

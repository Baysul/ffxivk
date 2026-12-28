using System;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;

namespace FfxivkProbe;

/// <summary>Names the .NET method that an address belongs to, with the plugin it was loaded for.</summary>
/// <remarks>.NET has no public way to do this, so it follows the runtime's own records (RealCodeHeader in codeman.h and
/// MethodDesc in method.hpp, read at tag v10.0.14). Every step is a read that fails instead of crashing, and the header
/// must point back to the function record it was found from before anything in it is used.</remarks>
internal static unsafe class ManagedCode
{
    private const int FunctionRecordSize = 12;
    private const int MethodDescOffset = 24;
    private const int FunctionRecordsOffset = 36;
    private const int MethodFlagsOffset = 6;
    private const int MethodKindMask = 7;
    private const int DynamicMethod = 7;

    /// <summary>A method's exception handlers have their own records after the method's own.</summary>
    private const int MostRecords = 64;

    public static string? Name(ulong address)
    {
        var record = RtlLookupFunctionEntry(address, out var codeBase, 0);
        for (var index = 0; record != 0 && index < MostRecords; index++)
        {
            var first = record - (nuint)(index * FunctionRecordSize);
            var header = first - FunctionRecordsOffset;
            if (Read<uint>(first) is not { } start || Read<nuint>(codeBase + start - 8) != header)
                continue;
            if (Read<nint>(header + MethodDescOffset) is not { } method || Read<ushort>((nuint)method + MethodFlagsOffset) is not { } flags)
                return null;
            return (flags & MethodKindMask) == DynamicMethod ? ".NET stub or generated method" : Describe(method);
        }
        return null;
    }

    private static string Describe(nint method)
    {
        try
        {
            if (MethodBase.GetMethodFromHandle(RuntimeMethodHandle.FromIntPtr(method)) is not { } found)
                return ".NET method without a name";
            var assembly = found.Module.Assembly;
            return $"[{AssemblyLoadContext.GetLoadContext(assembly)?.Name}] {assembly.GetName().Name}!{found.DeclaringType?.FullName}.{found.Name}";
        }
        catch (ArgumentException e)
        {
            // A method of a generic type. The message has its name.
            return $".NET: {e.Message}";
        }
    }

    private static T? Read<T>(nuint address) where T : unmanaged
    {
        T value;
        return ReadProcessMemory(-1, address, &value, (nuint)sizeof(T), null) ? value : null;
    }

    [DllImport("kernel32")] private static extern nuint RtlLookupFunctionEntry(ulong address, out nuint codeBase, nint history);
    [DllImport("kernel32")] [return: MarshalAs(UnmanagedType.Bool)] private static extern bool ReadProcessMemory(nint process, nuint address, void* buffer, nuint size, nuint* read);
}

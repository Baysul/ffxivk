using System.Runtime.InteropServices;

namespace FfxivkProbe;

/// <summary>Reads that fail instead of crashing.</summary>
internal static unsafe class Memory
{
    public static T? Read<T>(nuint address) where T : unmanaged
    {
        T value;
        return ReadProcessMemory(-1, address, &value, (nuint)sizeof(T), null) ? value : null;
    }

    [DllImport("kernel32")] [return: MarshalAs(UnmanagedType.Bool)] private static extern bool ReadProcessMemory(nint process, nuint address, void* buffer, nuint size, nuint* read);
}

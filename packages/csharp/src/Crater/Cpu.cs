namespace Crater
{
    /// <summary>All operations on the CPU.</summary>
    public static unsafe partial class Cpu
    {
        /// <summary>The version of the native library.</summary>
        public static string Version => Call.Text(Native.crater_version()) ?? "";

        /// <summary>
        /// Frees what the engine keeps for the next Boolean with the same
        /// meshes. That goes by itself when it gets too much.
        /// </summary>
        public static void ClearCache() => Call.Check(Native.crater_clear_cache());
    }
}

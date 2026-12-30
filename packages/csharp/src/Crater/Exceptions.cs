using System;

namespace Crater
{
    /// <summary>Something that Crater could not do. The message says why.</summary>
    public class CraterException : Exception
    {
        /// <summary>Makes one with a message.</summary>
        public CraterException(string message) : base(message) { }
    }

    /// <summary>An argument or a setting makes no sense.</summary>
    public sealed class InvalidInputException : CraterException
    {
        /// <summary>Makes one with a message.</summary>
        public InvalidInputException(string message) : base(message) { }
    }

    /// <summary>A mesh has to be closed for this. <see cref="Cpu.Repair"/> can close it.</summary>
    public sealed class OpenMeshException : CraterException
    {
        /// <summary>Makes one with a message.</summary>
        public OpenMeshException(string message) : base(message) { }
    }

    /// <summary>There is no GPU that Crater can use. The methods of <see cref="Cpu"/> work without one.</summary>
    public sealed class GpuUnavailableException : CraterException
    {
        /// <summary>Makes one with a message.</summary>
        public GpuUnavailableException(string message) : base(message) { }
    }

    /// <summary>
    /// Crater has no GPU version of this operation. Call the one of
    /// <see cref="Cpu"/>, or pass a <see cref="GpuPlugin"/> to <see cref="Gpu.Use"/>.
    /// </summary>
    public sealed class NoGpuVersionException : CraterException
    {
        /// <summary>Makes one with a message.</summary>
        public NoGpuVersionException(string message) : base(message) { }
    }

    /// <summary>The GPU stopped, and everything on it is gone. Start a new <see cref="Gpu"/>.</summary>
    public sealed class GpuLostException : CraterException
    {
        /// <summary>Makes one with a message.</summary>
        public GpuLostException(string message) : base(message) { }
    }

    /// <summary>It did not fit into the memory of the GPU.</summary>
    public sealed class GpuMemoryException : CraterException
    {
        /// <summary>Makes one with a message.</summary>
        public GpuMemoryException(string message) : base(message) { }
    }

    /// <summary>
    /// The engine cannot do this with a mesh that is only on the GPU. Call
    /// <see cref="GpuMesh.ToMesh"/> first.
    /// </summary>
    public sealed class GpuChainException : CraterException
    {
        /// <summary>Makes one with a message.</summary>
        public GpuChainException(string message) : base(message) { }
    }
}

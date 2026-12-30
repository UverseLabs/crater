using System;
using System.Runtime.InteropServices;

namespace Crater
{
    /// <summary>An object of the native library, which goes when nobody needs it any more.</summary>
    internal abstract class Handle : SafeHandle
    {
        private long pressure;

        protected Handle(IntPtr own) : base(IntPtr.Zero, true) => SetHandle(own);

        public override bool IsInvalid => handle == IntPtr.Zero;

        /// <summary>The garbage collector does not see native memory by itself.</summary>
        protected void Weigh(long bytes)
        {
            // Small ones are not worth the time.
            if (bytes < 1 << 16) return;
            pressure = bytes;
            GC.AddMemoryPressure(bytes);
        }

        protected sealed override bool ReleaseHandle()
        {
            Free();
            if (pressure > 0) GC.RemoveMemoryPressure(pressure);
            return true;
        }

        protected abstract void Free();
    }

    /// <summary>An array of the caller that must not move.</summary>
    internal sealed class PinnedHandle : SafeHandle
    {
        private GCHandle own;

        public PinnedHandle(Array array) : base(IntPtr.Zero, true)
        {
            own = GCHandle.Alloc(array, GCHandleType.Pinned);
            SetHandle(GCHandle.ToIntPtr(own));
        }

        public IntPtr Start => own.AddrOfPinnedObject();

        public override bool IsInvalid => handle == IntPtr.Zero;

        protected override bool ReleaseHandle()
        {
            own.Free();
            return true;
        }
    }

    internal sealed unsafe class MeshHandle : Handle
    {
        public readonly CraterMeshArrays Arrays;

        public MeshHandle(CraterMesh* own) : base((IntPtr)own)
        {
            CraterMeshArrays arrays;
            Call.Check(Native.crater_mesh_arrays(own, &arrays));
            Arrays = arrays;
            Weigh((long)arrays.vertex_count * 12 + (long)arrays.triangle_count * 12);
        }

        protected override void Free() => Native.crater_mesh_free((CraterMesh*)handle);
    }

    internal sealed unsafe class ResultHandle : Handle
    {
        /// <summary>Something still shows memory of it.</summary>
        public bool IsNeeded;

        public ResultHandle(CraterResult* own) : base((IntPtr)own) { }

        public CraterValue* Value => Native.crater_result_value((CraterResult*)handle);

        public void Needs(long bytes)
        {
            IsNeeded = true;
            Weigh(bytes);
        }

        protected override void Free() => Native.crater_result_free((CraterResult*)handle);
    }

    internal sealed unsafe class GpuHandle : Handle
    {
        public GpuHandle(CraterGpu* own) : base((IntPtr)own) { }
        protected override void Free() => Native.crater_gpu_free((CraterGpu*)handle);
    }

    internal sealed unsafe class GpuMeshHandle : Handle
    {
        public GpuMeshHandle(CraterGpuMesh* own) : base((IntPtr)own) { }
        protected override void Free() => Native.crater_gpu_mesh_free((CraterGpuMesh*)handle);
    }

    internal sealed unsafe class GpuResultHandle : Handle
    {
        public GpuResultHandle(CraterGpuResult* own) : base((IntPtr)own) { }
        protected override void Free() => Native.crater_gpu_result_free((CraterGpuResult*)handle);
    }

    internal sealed unsafe class PreviewHandle : Handle
    {
        public PreviewHandle(CraterGpuPreview* own) : base((IntPtr)own) { }
        protected override void Free() => Native.crater_gpu_preview_free((CraterGpuPreview*)handle);
    }

    internal sealed unsafe class BatchHandle : Handle
    {
        public BatchHandle(CraterGpuBatch* own) : base((IntPtr)own) { }
        protected override void Free() => Native.crater_gpu_batch_free((CraterGpuBatch*)handle);
    }
}

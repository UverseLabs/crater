using System;
using System.Runtime.InteropServices;
using Xunit;

namespace Crater.Tests
{
    /// <summary>
    /// Another program on the same GPU, with a device, buffers and events of its
    /// own. <c>CRATER_NEIGHBOUR</c> is its graphics system: <c>metal</c>,
    /// <c>dx12</c> or <c>vulkan</c>.
    /// </summary>
    internal abstract unsafe class Neighbour
    {
        public static readonly Lazy<Neighbour?> Own = new(() =>
        {
            string? kind = Environment.GetEnvironmentVariable("CRATER_NEIGHBOUR");
            if (string.IsNullOrEmpty(kind)) kind = OperatingSystem.IsMacOS() ? "metal" : OperatingSystem.IsWindows() ? "dx12" : "";
            return !Graphics.CanStart ? null : kind switch { "metal" => new Metal(), "dx12" => new Direct(), "vulkan" => new Vulkan(), _ => null };
        });
        public static readonly Lazy<Gpu> Gpu = new(() => new Gpu(Own.Value!.Device));

        /// <summary>Which graphics card, when there are several: <c>CRATER_TEST_GPU</c>.</summary>
        protected static int Number => int.TryParse(Environment.GetEnvironmentVariable("CRATER_TEST_GPU"), out int own) ? own : 0;

        public abstract GpuDevice Device { get; }
        /// <summary>A buffer that the CPU can see, too.</summary>
        public abstract IntPtr Buffer(int bytes);
        /// <summary>A buffer that only the GPU can see, as game engines have them.</summary>
        public abstract IntPtr Hidden(int bytes);
        protected abstract byte* Start(IntPtr buffer);
        public Span<T> Look<T>(IntPtr buffer, int count, int offset = 0) where T : unmanaged => new(Start(buffer) + offset, count);
        public abstract IntPtr Event();
        public abstract void Signal(IntPtr e, ulong value);
        public abstract ulong Value(IntPtr e);
        public abstract void Free(IntPtr own);
    }

    public sealed class ShareFactAttribute : FactAttribute
    {
        public ShareFactAttribute()
        {
            if (Neighbour.Own.Value is null) Skip = "needs a GPU, and Metal, DirectX 12 or Vulkan";
        }
    }

    internal sealed unsafe class Metal : Neighbour
    {
        private const string ObjC = "/usr/lib/libobjc.dylib";
        [DllImport("/System/Library/Frameworks/Metal.framework/Metal")] private static extern IntPtr MTLCreateSystemDefaultDevice();
        [DllImport(ObjC)] private static extern IntPtr sel_registerName(string name);
        [DllImport(ObjC, EntryPoint = "objc_msgSend")] private static extern IntPtr Send(IntPtr to, IntPtr what);
        [DllImport(ObjC, EntryPoint = "objc_msgSend")] private static extern IntPtr Send(IntPtr to, IntPtr what, nuint a, nuint b);
        [DllImport(ObjC, EntryPoint = "objc_msgSend")] private static extern void Set(IntPtr to, IntPtr what, ulong a);
        [DllImport(ObjC, EntryPoint = "objc_msgSend")] private static extern ulong Get(IntPtr to, IntPtr what);

        private readonly IntPtr device = MTLCreateSystemDefaultDevice();

        public override GpuDevice Device => new(GpuSystem.Metal, device);
        public override IntPtr Buffer(int bytes) => Send(device, sel_registerName("newBufferWithLength:options:"), (nuint)bytes, 0);
        public override IntPtr Hidden(int bytes) => Send(device, sel_registerName("newBufferWithLength:options:"), (nuint)bytes, 32);
        protected override byte* Start(IntPtr buffer) => (byte*)Send(buffer, sel_registerName("contents"));
        public override IntPtr Event() => Send(device, sel_registerName("newSharedEvent"));
        public override void Signal(IntPtr e, ulong value) => Set(e, sel_registerName("setSignaledValue:"), value);
        public override ulong Value(IntPtr e) => Get(e, sel_registerName("signaledValue"));
        public override void Free(IntPtr own) => Send(own, sel_registerName("release"));
    }

    /// <summary>DirectX 12, through the tables of its objects.</summary>
    internal sealed unsafe class Direct : Neighbour
    {
        [DllImport("d3d12")] private static extern int D3D12CreateDevice(IntPtr adapter, int level, Guid* kind, IntPtr* own);
        [DllImport("dxgi")] private static extern int CreateDXGIFactory1(Guid* kind, IntPtr* own);

        private static readonly Guid DeviceKind = new("189819f1-1db6-4b57-be54-1821339b85f7"), ResourceKind = new("696442be-a72e-4059-bc79-5b5c98040fad"), FenceKind = new("0a753dcf-c4d8-4b91-adf6-be5a60d95a76");
        private readonly IntPtr device;

        [StructLayout(LayoutKind.Sequential)] private struct Heap { public int Type, Page, Pool; public uint Creation, Visible; }
        [StructLayout(LayoutKind.Sequential)] private struct Shape { public int Dimension; public ulong Alignment, Width; public uint Height; public ushort Depth, Mips; public int Format; public uint Count, Quality; public int Layout, Flags; }

        private static void* At(IntPtr own, int place) => (*(void***)own)[place];
        private static IntPtr Made(int error, IntPtr own) => error >= 0 ? own : throw new InvalidOperationException($"DirectX 12: 0x{error:x}");

        public Direct()
        {
            Guid kind = new("770aae78-f26f-4dba-a829-253c83d1b387");
            IntPtr factory, adapter, own;
            Made(CreateDXGIFactory1(&kind, &factory), factory);
            Made(((delegate* unmanaged[Stdcall]<IntPtr, int, IntPtr*, int>)At(factory, 12))(factory, Number, &adapter), adapter);
            kind = DeviceKind;
            int error = D3D12CreateDevice(adapter, 0xb000, &kind, &own);
            device = Made(error, own);
        }

        public override GpuDevice Device => new(GpuSystem.DirectX12, device);
        // Cached memory of the CPU that the GPU can write, and memory of the GPU.
        public override IntPtr Buffer(int bytes) => Made(bytes, new Heap { Type = 4, Page = 3, Pool = 1 });
        public override IntPtr Hidden(int bytes) => Made(bytes, new Heap { Type = 1 });
        private IntPtr Made(int bytes, Heap heap)
        {
            Guid kind = ResourceKind;
            var shape = new Shape { Dimension = 1, Width = (ulong)bytes, Height = 1, Depth = 1, Mips = 1, Count = 1, Layout = 1 };
            IntPtr own;
            int error = ((delegate* unmanaged[Stdcall]<IntPtr, Heap*, int, Shape*, int, void*, Guid*, IntPtr*, int>)At(device, 27))(device, &heap, 0, &shape, 0, null, &kind, &own);
            return Made(error, own);
        }
        protected override byte* Start(IntPtr buffer)
        {
            byte* start;
            Made(((delegate* unmanaged[Stdcall]<IntPtr, uint, void*, byte**, int>)At(buffer, 8))(buffer, 0, null, &start), buffer);
            return start;
        }
        public override IntPtr Event()
        {
            Guid kind = FenceKind;
            IntPtr own;
            int error = ((delegate* unmanaged[Stdcall]<IntPtr, ulong, int, Guid*, IntPtr*, int>)At(device, 36))(device, 0, 0, &kind, &own);
            return Made(error, own);
        }
        public override void Signal(IntPtr e, ulong value) => Made(((delegate* unmanaged[Stdcall]<IntPtr, ulong, int>)At(e, 10))(e, value), e);
        public override ulong Value(IntPtr e) => ((delegate* unmanaged[Stdcall]<IntPtr, ulong>)At(e, 8))(e);
        public override void Free(IntPtr own) => ((delegate* unmanaged[Stdcall]<IntPtr, uint>)At(own, 2))(own);
    }

    /// <summary>Vulkan, on a device that Crater creates for the program.</summary>
    internal sealed unsafe class Vulkan : Neighbour
    {
        [StructLayout(LayoutKind.Sequential)] private struct App { public int Kind; public void* Next, Name; public uint Version; public void* Engine; public uint EngineVersion, Api; }
        [StructLayout(LayoutKind.Sequential)] private struct InstanceInfo { public int Kind; public void* Next; public uint Flags; public App* App; public uint Layers; public void* LayerNames; public uint Extensions; public void* ExtensionNames; }
        [StructLayout(LayoutKind.Sequential)] private struct QueueInfo { public int Kind; public void* Next; public uint Flags, Family, Count; public float* Priorities; }
        [StructLayout(LayoutKind.Sequential)] private struct DeviceInfo { public int Kind; public void* Next; public uint Flags, Queues; public QueueInfo* QueueInfos; public uint Layers; public void* LayerNames; public uint Extensions; public void* ExtensionNames, Features; }
        [StructLayout(LayoutKind.Sequential)] private struct BufferInfo { public int Kind; public void* Next; public uint Flags; public ulong Size; public uint Usage; public int Sharing; public uint Families; public uint* FamilyList; }
        [StructLayout(LayoutKind.Sequential)] private struct Needs { public ulong Size, Alignment; public uint Kinds; }
        [StructLayout(LayoutKind.Sequential)] private struct MemoryInfo { public int Kind; public void* Next; public ulong Size; public uint Index; }
        [StructLayout(LayoutKind.Sequential)] private struct SemaphoreKind { public int Kind; public void* Next; public int Type; public ulong Start; }
        [StructLayout(LayoutKind.Sequential)] private struct SemaphoreInfo { public int Kind; public void* Next; public uint Flags; }
        [StructLayout(LayoutKind.Sequential)] private struct SignalInfo { public int Kind; public void* Next; public ulong Semaphore, Value; }

        private readonly IntPtr start, instance, physical, device;
        private readonly System.Collections.Concurrent.ConcurrentDictionary<IntPtr, (IntPtr Start, ulong Memory)> buffers = new();

        private static void Check(int error)
        {
            if (error != 0) throw new InvalidOperationException($"Vulkan: {error}");
        }
        private void* Find(string name)
        {
            byte[] text = System.Text.Encoding.ASCII.GetBytes(name + "\0");
            fixed (byte* own = text) return ((delegate* unmanaged[Stdcall]<IntPtr, byte*, void*>)start)(instance, own);
        }

        public Vulkan()
        {
            start = NativeLibrary.GetExport(NativeLibrary.Load(OperatingSystem.IsWindows() ? "vulkan-1" : "libvulkan.so.1"), "vkGetInstanceProcAddr");
            var app = new App { Api = (1 << 22) | (3 << 12) };
            var info = new InstanceInfo { Kind = 1, App = &app };
            IntPtr own;
            Check(((delegate* unmanaged[Stdcall]<InstanceInfo*, void*, IntPtr*, int>)Find("vkCreateInstance"))(&info, null, &own));
            instance = own;
            uint count = 8;
            IntPtr* all = stackalloc IntPtr[8];
            ((delegate* unmanaged[Stdcall]<IntPtr, uint*, IntPtr*, int>)Find("vkEnumeratePhysicalDevices"))(instance, &count, all);
            physical = all[Number];
            float priority = 1;
            var queue = new QueueInfo { Kind = 2, Count = 1, Priorities = &priority };
            var made = new DeviceInfo { Kind = 3, Queues = 1, QueueInfos = &queue };
            Device = GpuDevice.CreateVulkan(new VulkanRequest { GetInstanceProcAddr = start, Instance = instance, PhysicalDevice = physical, CreateInfo = (IntPtr)(&made), ApiVersion = app.Api }, out uint family);
            Assert.Equal(0u, family);
            device = Device.Handle;
        }

        public override GpuDevice Device { get; }
        // Visible, coherent and cached, or on the GPU.
        public override IntPtr Buffer(int bytes) => Made(bytes, 14);
        public override IntPtr Hidden(int bytes) => Made(bytes, 1);
        private IntPtr Made(int bytes, uint flags)
        {
            // For copies in both directions.
            var info = new BufferInfo { Kind = 12, Size = (ulong)bytes, Usage = 3 };
            ulong own, memory;
            Check(((delegate* unmanaged[Stdcall]<IntPtr, BufferInfo*, void*, ulong*, int>)Find("vkCreateBuffer"))(device, &info, null, &own));
            Needs needs;
            ((delegate* unmanaged[Stdcall]<IntPtr, ulong, Needs*, void>)Find("vkGetBufferMemoryRequirements"))(device, own, &needs);
            // The number of kinds, then the flags and the heap of each.
            uint* kinds = stackalloc uint[256];
            ((delegate* unmanaged[Stdcall]<IntPtr, uint*, void>)Find("vkGetPhysicalDeviceMemoryProperties"))(physical, kinds);
            uint index = 0;
            while ((needs.Kinds >> (int)index & 1) == 0 || (kinds[1 + index * 2] & flags) != flags) index++;
            var want = new MemoryInfo { Kind = 5, Size = needs.Size, Index = index };
            Check(((delegate* unmanaged[Stdcall]<IntPtr, MemoryInfo*, void*, ulong*, int>)Find("vkAllocateMemory"))(device, &want, null, &memory));
            Check(((delegate* unmanaged[Stdcall]<IntPtr, ulong, ulong, ulong, int>)Find("vkBindBufferMemory"))(device, own, memory, 0));
            IntPtr place = IntPtr.Zero;
            if (flags != 1) Check(((delegate* unmanaged[Stdcall]<IntPtr, ulong, ulong, ulong, uint, IntPtr*, int>)Find("vkMapMemory"))(device, memory, 0, ulong.MaxValue, 0, &place));
            buffers[(IntPtr)own] = (place, memory);
            return (IntPtr)own;
        }
        protected override byte* Start(IntPtr buffer) => (byte*)buffers[buffer].Start;
        public override IntPtr Event()
        {
            var kind = new SemaphoreKind { Kind = 1000207002, Type = 1 };
            var info = new SemaphoreInfo { Kind = 9, Next = &kind };
            ulong own;
            Check(((delegate* unmanaged[Stdcall]<IntPtr, SemaphoreInfo*, void*, ulong*, int>)Find("vkCreateSemaphore"))(device, &info, null, &own));
            return (IntPtr)own;
        }
        public override void Signal(IntPtr e, ulong value)
        {
            var info = new SignalInfo { Kind = 1000207005, Semaphore = (ulong)e, Value = value };
            Check(((delegate* unmanaged[Stdcall]<IntPtr, SignalInfo*, int>)Find("vkSignalSemaphore"))(device, &info));
        }
        public override ulong Value(IntPtr e)
        {
            ulong value;
            Check(((delegate* unmanaged[Stdcall]<IntPtr, ulong, ulong*, int>)Find("vkGetSemaphoreCounterValue"))(device, (ulong)e, &value));
            return value;
        }
        public override void Free(IntPtr own)
        {
            // Semaphores stay until the end: a queue may still hold them.
            if (!buffers.TryRemove(own, out var gone)) return;
            ((delegate* unmanaged[Stdcall]<IntPtr, ulong, void*, void>)Find("vkDestroyBuffer"))(device, (ulong)own, null);
            ((delegate* unmanaged[Stdcall]<IntPtr, ulong, void*, void>)Find("vkFreeMemory"))(device, gone.Memory, null);
        }
    }
}

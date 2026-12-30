using System;

namespace Crater
{
    /// <summary>The graphics system of another program.</summary>
    public enum GpuSystem
    {
        /// <summary>The device is an <c>id&lt;MTLDevice&gt;</c>.</summary>
        Metal = 0,
        /// <summary>The device is an <c>ID3D12Device*</c>.</summary>
        DirectX12 = 1,
        /// <summary>The device is a <c>VkDevice</c> from <see cref="GpuDevice.CreateVulkan"/>.</summary>
        Vulkan = 2,
    }

    /// <summary>
    /// The graphics device of another program in this process. Pass it to
    /// <see cref="Gpu(GpuDevice)"/>. DirectX 11 and OpenGL cannot share buffers.
    /// </summary>
    public readonly struct GpuDevice
    {
        /// <param name="system">The graphics system.</param>
        /// <param name="handle">The device, as <see cref="GpuSystem"/> says.</param>
        public GpuDevice(GpuSystem system, IntPtr handle)
        {
            System = system;
            Handle = handle;
        }

        /// <summary>The graphics system.</summary>
        public GpuSystem System { get; }
        /// <summary>The device itself.</summary>
        public IntPtr Handle { get; }

        /// <summary>
        /// Creates a <c>VkDevice</c> in the place of <c>vkCreateDevice</c>, so that
        /// Crater can share buffers with it. It has all that the program asks for.
        /// Crater adds a queue for itself, and the extensions and features that it
        /// needs. The device is yours: destroy it after the <see cref="Gpu"/>, which
        /// only one can use at a time.
        /// </summary>
        /// <param name="request">What <c>vkCreateDevice</c> would get.</param>
        /// <param name="queueFamily">The family of Crater's queue. When you draw in another one, shared buffers need <c>VK_SHARING_MODE_CONCURRENT</c> for both.</param>
        public static unsafe GpuDevice CreateVulkan(in VulkanRequest request, out uint queueFamily)
        {
            var own = new CraterVulkanRequest
            {
                get_instance_proc_addr = (void*)request.GetInstanceProcAddr,
                instance = (void*)request.Instance,
                physical_device = (void*)request.PhysicalDevice,
                create_info = (void*)request.CreateInfo,
                allocator = (void*)request.Allocator,
                api_version = request.ApiVersion,
            };
            void* found;
            uint family;
            Call.Check(Native.crater_vulkan_create_device(&own, &found, &family));
            queueFamily = family;
            return new GpuDevice(GpuSystem.Vulkan, (IntPtr)found);
        }
    }

    /// <summary>What a program is about to give to <c>vkCreateDevice</c>.</summary>
    public struct VulkanRequest
    {
        /// <summary><c>vkGetInstanceProcAddr</c>.</summary>
        public IntPtr GetInstanceProcAddr;
        /// <summary>The <c>VkInstance</c>.</summary>
        public IntPtr Instance;
        /// <summary>The <c>VkPhysicalDevice</c>.</summary>
        public IntPtr PhysicalDevice;
        /// <summary>The <c>const VkDeviceCreateInfo*</c>. Its memory changes during the call, and is then as before.</summary>
        public IntPtr CreateInfo;
        /// <summary>The <c>const VkAllocationCallbacks*</c>, or zero.</summary>
        public IntPtr Allocator;
        /// <summary>The <c>apiVersion</c> of the instance. Crater needs 1.2 or later.</summary>
        public uint ApiVersion;
    }

    /// <summary>How the numbers of an array look in a buffer of another program.</summary>
    public enum GpuFormat
    {
        /// <summary>32 bits for each number.</summary>
        Default = 0,
        /// <summary>Only for indices: 16 bits for each.</summary>
        UInt16 = 1,
        /// <summary>Only for colours: 8 bits for each part, from 0 to 1.</summary>
        UNorm8 = 2,
    }

    /// <summary>Where another program in this process has an array on the GPU.</summary>
    public readonly struct GpuRows
    {
        /// <param name="buffer">An <c>id&lt;MTLBuffer&gt;</c>, an <c>ID3D12Resource*</c> or a <c>VkBuffer</c>. Vulkan needs the usage <c>TRANSFER_SRC</c> for reading and also <c>TRANSFER_DST</c> for writing.</param>
        /// <param name="offset">Where the first number is, in bytes. A multiple of 4.</param>
        /// <param name="stride">Bytes from one vertex to the next, or 0 when there is nothing between them. What is between them stays as it is.</param>
        /// <param name="format">How the numbers look.</param>
        public GpuRows(IntPtr buffer, long offset = 0, int stride = 0, GpuFormat format = GpuFormat.Default)
        {
            if (offset < 0) throw new ArgumentOutOfRangeException(nameof(offset));
            if (stride < 0) throw new ArgumentOutOfRangeException(nameof(stride));
            Buffer = buffer;
            Offset = offset;
            Stride = stride;
            Format = format;
        }

        /// <summary>The buffer of the graphics system, or zero when there is no such array.</summary>
        public IntPtr Buffer { get; }
        /// <summary>Where the first number is, in bytes.</summary>
        public long Offset { get; }
        /// <summary>Bytes from one vertex to the next, or 0 when there is nothing between them.</summary>
        public int Stride { get; }
        /// <summary>How the numbers look.</summary>
        public GpuFormat Format { get; }

        internal unsafe CraterGpuRows Native => new CraterGpuRows
        {
            buffer = (void*)Buffer,
            offset = (ulong)Offset,
            stride = (uint)Stride,
            format = (int)Format,
        };
    }

    /// <summary>
    /// Where another program has the arrays of a mesh on the GPU, such as the
    /// vertex and index buffers of a game engine. Several can be in one buffer.
    /// </summary>
    public struct GpuBuffers
    {
        /// <summary>Three numbers for each vertex.</summary>
        public GpuRows Positions;
        /// <summary>Three vertices for each triangle, without gaps.</summary>
        public GpuRows Indices;
        /// <summary>Three numbers for each vertex.</summary>
        public GpuRows Normals;
        /// <summary>Two numbers for each vertex.</summary>
        public GpuRows UVs;
        /// <summary>Four numbers for each vertex.</summary>
        public GpuRows Colors;
        /// <summary>Four numbers for each vertex.</summary>
        public GpuRows Tangents;
        /// <summary>A number for each triangle.</summary>
        public GpuRows Materials;

        internal readonly CraterGpuMeshBuffers Native => new CraterGpuMeshBuffers
        {
            positions = Positions.Native,
            indices = Indices.Native,
            normals = Normals.Native,
            uvs = UVs.Native,
            colors = Colors.Native,
            tangents = Tangents.Native,
            materials = Materials.Native,
        };
    }

    /// <summary>
    /// A moment in the work of the GPU: when an event reaches a value. Crater
    /// and the other program each have a queue, and this puts them in order.
    /// </summary>
    public readonly struct GpuEvent
    {
        /// <param name="handle">An <c>id&lt;MTLSharedEvent&gt;</c>, an <c>ID3D12Fence*</c> or a timeline <c>VkSemaphore</c>.</param>
        /// <param name="value">The value that it reaches.</param>
        public GpuEvent(IntPtr handle, ulong value)
        {
            Handle = handle;
            Value = value;
        }

        /// <summary>The event of the graphics system.</summary>
        public IntPtr Handle { get; }
        /// <summary>The value that it reaches.</summary>
        public ulong Value { get; }

        internal static unsafe CraterGpuEvent From(GpuEvent? own) => new CraterGpuEvent
        {
            @event = (void*)(own?.Handle ?? IntPtr.Zero),
            value = own?.Value ?? 0,
        };
    }
}

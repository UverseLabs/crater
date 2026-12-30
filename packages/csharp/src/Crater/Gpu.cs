using System;
using System.Numerics;
using System.Threading;
using System.Threading.Tasks;

namespace Crater
{
    /// <summary>
    /// A connection to the GPU. Its methods compute there and return ordinary
    /// results. Those of <see cref="Kept"/> leave the results on the GPU.
    /// Starting it takes a moment, so keep it. Several threads can use it.
    /// </summary>
    public sealed unsafe partial class Gpu : IDisposable
    {
        internal readonly GpuHandle Handle;

        /// <summary>
        /// Connects to the fastest GPU, and throws a <see cref="GpuUnavailableException"/>
        /// when there is none that Crater can use.
        /// </summary>
        public Gpu() : this(Start()) { }

        private Gpu(IntPtr own)
        {
            Handle = new GpuHandle((CraterGpu*)own);
            string About(int which) => Call.Text(Native.crater_gpu_text((CraterGpu*)own, which)) ?? "";
            Name = About(0);
            Backend = About(1);
            Kind = About(2);
            Driver = About(3);
            Kept = new GpuKept(this);
        }

        private static IntPtr Start()
        {
            CraterGpu* found;
            Call.Check(Native.crater_gpu_new(&found));
            return (IntPtr)found;
        }

        /// <summary>
        /// Opens the graphics device of another program in this process, such as a
        /// game engine, so that both can share buffers. Throws a
        /// <see cref="GpuUnavailableException"/> when that is not possible.
        /// </summary>
        public Gpu(GpuDevice device) : this(Start(device)) { }

        private static IntPtr Start(GpuDevice device)
        {
            CraterGpu* found;
            Call.Check(Native.crater_gpu_new_shared((int)device.System, (void*)device.Handle, &found));
            return (IntPtr)found;
        }

        /// <summary>Connects in the background.</summary>
        public static Task<Gpu> StartAsync() => Task.Run(() => new Gpu());

        /// <summary>Opens the graphics device of another program in the background.</summary>
        public static Task<Gpu> StartAsync(GpuDevice device) => Task.Run(() => new Gpu(device));

        /// <summary>The name of the GPU.</summary>
        public string Name { get; }
        /// <summary><c>metal</c>, <c>vulkan</c>, <c>dx12</c> or <c>gl</c>.</summary>
        public string Backend { get; }
        /// <summary>
        /// <c>discrete</c>, <c>integrated</c>, <c>virtual</c>, <c>software</c> or <c>other</c>.
        /// <c>software</c> means that the processor plays the GPU, which is slow.
        /// </summary>
        public string Kind { get; }
        /// <summary>The driver and its version, for a bug report. Empty where the system does not tell.</summary>
        public string Driver { get; }

        /// <summary>The same operations with results that stay on the GPU.</summary>
        public GpuKept Kept { get; }

        private readonly object change = new object();
        private volatile GpuPlugin? top;

        /// <summary>The newest plugin. The engine says that a closed GPU is closed.</summary>
        internal GpuPlugin? Plugin => Handle.IsClosed ? null : top;

        /// <summary>
        /// Lets a plugin do the operations that it overrides. The others go on
        /// to the plugin before it, and then to Crater. <see cref="Many"/> and
        /// <see cref="Preview"/> always use Crater.
        /// </summary>
        public void Use(GpuPlugin plugin)
        {
            if (plugin is null) throw new ArgumentNullException(nameof(plugin));
            if (Handle.IsClosed) throw new ObjectDisposedException(nameof(Gpu));
            lock (change)
            {
                plugin.Start(this, top);
                top = plugin;
            }
        }

        internal Exception Missing(string name, bool chain)
        {
            if (Handle.IsClosed) return new ObjectDisposedException(nameof(Gpu));
            string other = name == "Read" || name == "Write" ? $"Mesh.{name}" : $"Cpu.{name}";
            return chain
                ? new GpuChainException($"{name} does not take a mesh that is only on the GPU. Copy it with ToMesh() first, or pass a plugin that can do it to Gpu.Use")
                : (Exception)new NoGpuVersionException($"Crater has no GPU version of {name}. Call {other}, or pass a plugin that has one to Gpu.Use");
        }

        /// <summary>
        /// Collects calls that the GPU works on at the same time. That is much
        /// faster for many small meshes.
        /// </summary>
        public GpuMany Many() => new GpuMany(this);

        /// <summary>
        /// A Boolean that runs again whenever the second mesh moves. Both
        /// meshes stay on the GPU, so a move uploads neither of them again.
        /// </summary>
        public GpuPreview Preview(BooleanOperation operation, Placed first, Mesh second, PreviewSettings? settings = null)
        {
            using var call = new Call();
            CraterGpuPreview* found;
            CraterPreviewSettings* with = PreviewSettings.Write(settings, call, first);
            Call.Check(Native.crater_gpu_preview_new(call.Use(this), (int)operation, call.Use(first, nameof(first)), call.Use(second, nameof(second)), with, &found));
            return new GpuPreview(found);
        }

        /// <summary>The same in the background.</summary>
        public Task<GpuPreview> PreviewAsync(BooleanOperation operation, Placed first, Mesh second, PreviewSettings? settings = null, CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                CraterGpu* gpu = call.Use(this);
                CraterMesh* ownFirst = call.Use(first, nameof(first)), ownSecond = call.Use(second, nameof(second));
                CraterPreviewSettings* with = PreviewSettings.Write(settings, call, first);
                return call.Run(() =>
                {
                    CraterGpuPreview* found;
                    Call.Check(Native.crater_gpu_preview_new(gpu, (int)operation, ownFirst, ownSecond, with, &found));
                    return new GpuPreview(found);
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<GpuPreview>(error);
            }
        }

        internal Mesh EngineMoveVertices(Mesh mesh, Points positions)
        {
            using var call = new Call();
            CraterMesh* found;
            fixed (float* own = positions.Use(call))
            {
                Call.Check(Native.crater_gpu_move_vertices(call.Use(this), call.Use(mesh, nameof(mesh)), own, (nuint)positions.Count, &found));
            }
            return new Mesh(found);
        }

        internal Task<Mesh> EngineMoveVerticesAsync(Mesh mesh, Points positions, CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                CraterGpu* gpu = call.Use(this);
                CraterMesh* ownMesh = call.Use(mesh, nameof(mesh));
                float* own = call.Copy(positions.Use(call));
                var count = (nuint)positions.Count;
                return call.Run(() =>
                {
                    CraterMesh* found;
                    Call.Check(Native.crater_gpu_move_vertices(gpu, ownMesh, own, count, &found));
                    return new Mesh(found);
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<Mesh>(error);
            }
        }

        internal Values<byte> EngineToPly(Mesh mesh)
        {
            using var call = new Call();
            CraterResult* found;
            Call.Check(Native.crater_gpu_to_ply(call.Use(this), call.Use(mesh, nameof(mesh)), &found));
            return Reader.Read(found, from => from.Values<byte>());
        }

        internal Task<Values<byte>> EngineToPlyAsync(Mesh mesh, CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                CraterGpu* gpu = call.Use(this);
                CraterMesh* own = call.Use(mesh, nameof(mesh));
                return call.Run(() =>
                {
                    CraterResult* found;
                    Call.Check(Native.crater_gpu_to_ply(gpu, own, &found));
                    return Reader.Read(found, from => from.Values<byte>());
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<Values<byte>>(error);
            }
        }

        /// <summary>Frees what the GPU holds for a mesh. It goes with the mesh anyway.</summary>
        public void Release(Mesh mesh)
        {
            using var call = new Call();
            Call.Check(Native.crater_gpu_release(call.Use(this), call.Use(mesh, nameof(mesh))));
        }

        /// <summary>
        /// Ends the connection and frees everything on the GPU, also what other
        /// objects still show. They throw an exception from then on.
        /// </summary>
        public void Dispose()
        {
            if (Handle.IsClosed) return;
            using (var call = new Call())
            {
                Call.Check(Native.crater_gpu_close(call.Use(this)));
            }
            Handle.Dispose();
        }

        /// <inheritdoc/>
        public override string ToString() => $"{Name} ({Backend})";
    }

    /// <summary>
    /// The operations of a <see cref="Gpu"/> with results that stay there until
    /// you ask for them.
    /// </summary>
    public sealed unsafe partial class GpuKept
    {
        /// <summary>
        /// A mesh from buffers of another program on the same GPU, such as a game
        /// engine. It is a copy on the GPU, and nothing goes through ordinary memory.
        /// The operations that take a <see cref="GpuMesh"/> can go on with it.
        /// </summary>
        /// <param name="buffers">Where the arrays are. Positions and indices are needed.</param>
        /// <param name="vertexCount">How many vertices there are. Every index has to be smaller, and Crater does not check that.</param>
        /// <param name="triangleCount">How many triangles there are.</param>
        /// <param name="wait">When the other program has written the buffers. Null when that is already so. They have to live until then.</param>
        public GpuMesh FromBuffers(in GpuBuffers buffers, int vertexCount, int triangleCount, GpuEvent? wait = null)
        {
            if (vertexCount < 0) throw new ArgumentOutOfRangeException(nameof(vertexCount));
            if (triangleCount < 0) throw new ArgumentOutOfRangeException(nameof(triangleCount));
            using var call = new Call();
            CraterGpuMeshBuffers from = buffers.Native;
            CraterGpuEvent before = GpuEvent.From(wait);
            CraterGpuMesh* found;
            Call.Check(Native.crater_gpu_mesh_from_buffers(call.Use(gpu), &from, (nuint)vertexCount, (nuint)triangleCount, wait is null ? null : &before, &found));
            return new GpuMesh(found);
        }

        private readonly Gpu gpu;

        internal GpuKept(Gpu gpu) => this.gpu = gpu;

        internal GpuMesh EngineMoveVertices(Mesh mesh, NewPositions positions)
        {
            using var call = new Call();
            CraterGpuMesh* found;
            fixed (float* own = positions.Points.Use(call))
            {
                CraterNewPositions from = positions.Use(call, own);
                Call.Check(Native.crater_gpu_keep_move_vertices(call.Use(gpu), call.Use(mesh, nameof(mesh)), &from, &found));
            }
            return new GpuMesh(found);
        }

        internal GpuMesh EngineMoveVertices(GpuMesh mesh, NewPositions positions)
        {
            using var call = new Call();
            CraterGpuMesh* found;
            fixed (float* own = positions.Points.Use(call))
            {
                CraterNewPositions from = positions.Use(call, own);
                Call.Check(Native.crater_gpu_chain_keep_move_vertices(call.Use(gpu), call.Use(mesh, nameof(mesh)), &from, &found));
            }
            return new GpuMesh(found);
        }

        internal Task<GpuMesh> EngineMoveVerticesAsync(Mesh mesh, NewPositions positions, CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                CraterGpu* own = call.Use(gpu);
                CraterMesh* ownMesh = call.Use(mesh, nameof(mesh));
                CraterNewPositions* from = call.Put(positions.Use(call, call.Copy(positions.Points.Use(call))));
                return call.Run(() =>
                {
                    CraterGpuMesh* found;
                    Call.Check(Native.crater_gpu_keep_move_vertices(own, ownMesh, from, &found));
                    return new GpuMesh(found);
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<GpuMesh>(error);
            }
        }

        internal Task<GpuMesh> EngineMoveVerticesAsync(GpuMesh mesh, NewPositions positions, CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                CraterGpu* own = call.Use(gpu);
                CraterGpuMesh* ownMesh = call.Use(mesh, nameof(mesh));
                CraterNewPositions* from = call.Put(positions.Use(call, call.Copy(positions.Points.Use(call))));
                return call.Run(() =>
                {
                    CraterGpuMesh* found;
                    Call.Check(Native.crater_gpu_chain_keep_move_vertices(own, ownMesh, from, &found));
                    return new GpuMesh(found);
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<GpuMesh>(error);
            }
        }

        internal GpuResult<Values<byte>> EngineToPly(Mesh mesh)
        {
            using var call = new Call();
            CraterGpuResult* found;
            Call.Check(Native.crater_gpu_keep_to_ply(call.Use(gpu), call.Use(mesh, nameof(mesh)), &found));
            return new GpuResult<Values<byte>>(found, from => from.Values<byte>());
        }

        internal Task<GpuResult<Values<byte>>> EngineToPlyAsync(Mesh mesh, CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                CraterGpu* own = call.Use(gpu);
                CraterMesh* ownMesh = call.Use(mesh, nameof(mesh));
                return call.Run(() =>
                {
                    CraterGpuResult* found;
                    Call.Check(Native.crater_gpu_keep_to_ply(own, ownMesh, &found));
                    return new GpuResult<Values<byte>>(found, from => from.Values<byte>());
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<GpuResult<Values<byte>>>(error);
            }
        }
    }

    /// <summary>
    /// Where new positions of a mesh come from: ordinary memory, the vertices
    /// of a mesh on the GPU, or an array on the GPU with three numbers each.
    /// </summary>
    public readonly ref struct NewPositions
    {
        /// <summary>The positions in ordinary memory. Empty when they are on the GPU.</summary>
        public Points Points { get; }
        /// <summary>The mesh on the GPU that has them.</summary>
        public GpuMesh? Mesh => mesh;
        /// <summary>The result on the GPU that has them, in the array <see cref="Index"/>.</summary>
        public GpuResult? Result => result;
        /// <summary>The number of the array in <see cref="Result"/>.</summary>
        public int Index => index;

        private readonly GpuMesh? mesh;
        private readonly GpuResult? result;
        private readonly int index;

        private NewPositions(Points points, GpuMesh? mesh, GpuResult? result, int index)
        {
            Points = points;
            this.mesh = mesh;
            this.result = result;
            this.index = index;
        }

        /// <summary>One of the arrays of a result on the GPU.</summary>
        public static NewPositions From(GpuResult result, string array) => new NewPositions(default, null, result, result.IndexOf(array));

        /// <summary>From ordinary memory.</summary>
        public static implicit operator NewPositions(Points points) => new NewPositions(points, null, null, 0);
        /// <summary>From vectors.</summary>
        public static implicit operator NewPositions(Vector3[] points) => new NewPositions(points, null, null, 0);
        /// <summary>Three numbers each.</summary>
        public static implicit operator NewPositions(float[] points) => new NewPositions(points, null, null, 0);
        /// <summary>From what Crater returned.</summary>
        public static implicit operator NewPositions(Values<Vector3> points) => new NewPositions(points, null, null, 0);
        /// <summary>The vertices of a mesh on the GPU.</summary>
        public static implicit operator NewPositions(GpuMesh mesh) => new NewPositions(default, mesh, null, 0);

        internal unsafe CraterNewPositions Use(Call call, float* points) => new CraterNewPositions
        {
            positions = mesh is null && result is null ? points : null,
            count = (nuint)Points.Count,
            mesh = mesh is null ? null : call.Use(mesh, "positions"),
            result = result is null ? null : result.Use(call),
            index = (nuint)index,
        };
    }
}

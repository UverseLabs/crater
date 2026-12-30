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

        /// <summary>Connects in the background.</summary>
        public static Task<Gpu> StartAsync() => Task.Run(() => new Gpu());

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

        /// <summary>
        /// A copy of a mesh with other positions, for animated meshes. What the
        /// GPU holds for rays and nearest points moves over to the copy, so they
        /// go on without preparing it again. Pass the copy the next time.
        /// </summary>
        public Mesh MoveVertices(Mesh mesh, Points positions)
        {
            using var call = new Call();
            CraterMesh* found;
            fixed (float* own = positions.Use(call))
            {
                Call.Check(Native.crater_gpu_move_vertices(call.Use(this), call.Use(mesh, nameof(mesh)), own, (nuint)positions.Count, &found));
            }
            return new Mesh(found);
        }

        /// <summary>The same in the background.</summary>
        public Task<Mesh> MoveVerticesAsync(Mesh mesh, Points positions, CancellationToken cancel = default)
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

        /// <summary>
        /// The bytes of a binary PLY file, written by the GPU.
        /// <see cref="Mesh.Write(MeshFormat)"/> has the other formats.
        /// </summary>
        public Values<byte> ToPly(Mesh mesh)
        {
            using var call = new Call();
            CraterResult* found;
            Call.Check(Native.crater_gpu_to_ply(call.Use(this), call.Use(mesh, nameof(mesh)), &found));
            return Reader.Read(found, from => from.Values<byte>());
        }

        /// <summary>The same in the background.</summary>
        public Task<Values<byte>> ToPlyAsync(Mesh mesh, CancellationToken cancel = default)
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
        private readonly Gpu gpu;

        internal GpuKept(Gpu gpu) => this.gpu = gpu;

        /// <summary>
        /// A copy of a mesh with other positions, which stays on the GPU.
        /// <c>Raycast</c> and <c>ClosestPoints</c> take it from there.
        /// </summary>
        public GpuMesh MoveVertices(Mesh mesh, NewPositions positions)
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

        /// <summary>
        /// The same for a mesh that is only on the GPU. It has to come from
        /// <c>MoveVertices</c>, and it goes in only once.
        /// </summary>
        public GpuMesh MoveVertices(GpuMesh mesh, NewPositions positions)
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

        /// <summary>The same in the background.</summary>
        public Task<GpuMesh> MoveVerticesAsync(Mesh mesh, NewPositions positions, CancellationToken cancel = default)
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

        /// <summary>The same in the background.</summary>
        public Task<GpuMesh> MoveVerticesAsync(GpuMesh mesh, NewPositions positions, CancellationToken cancel = default)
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

        /// <summary>
        /// The bytes of a binary PLY file, which stay on the GPU. The CPU writes
        /// a mesh with more than positions, and then <c>Uploaded</c> is true.
        /// </summary>
        public GpuResult<Values<byte>> ToPly(Mesh mesh)
        {
            using var call = new Call();
            CraterGpuResult* found;
            Call.Check(Native.crater_gpu_keep_to_ply(call.Use(gpu), call.Use(mesh, nameof(mesh)), &found));
            return new GpuResult<Values<byte>>(found, from => from.Values<byte>());
        }

        /// <summary>The same in the background.</summary>
        public Task<GpuResult<Values<byte>>> ToPlyAsync(Mesh mesh, CancellationToken cancel = default)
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
        internal readonly Points Points;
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

using System;
using System.Numerics;
using System.Threading;
using System.Threading.Tasks;

namespace Crater
{
    /// <summary>
    /// A Boolean of two meshes that runs again whenever the second one moves.
    /// Call <see cref="Move"/> for the first result.
    /// </summary>
    public sealed unsafe class GpuPreview : IDisposable
    {
        private readonly PreviewHandle handle;

        internal GpuPreview(CraterGpuPreview* own) => handle = new PreviewHandle(own);

        private CraterGpuPreview* Use(Call call) => (CraterGpuPreview*)call.Hold(handle, nameof(GpuPreview));

        private CraterGpuMeshInfo Info()
        {
            using var call = new Call();
            CraterGpuMeshInfo info;
            Call.Check(Native.crater_gpu_preview_info(Use(call), &info));
            return info;
        }

        /// <summary>Puts the second mesh into this place, and cuts.</summary>
        public void Move(Matrix4x4 place)
        {
            using var call = new Call();
            Call.Check(Native.crater_gpu_preview_move(Use(call), (float*)&place));
        }

        /// <summary>The same in the background.</summary>
        public Task MoveAsync(Matrix4x4 place, CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                CraterGpuPreview* own = Use(call);
                Matrix4x4* matrix = call.Put(place);
                return call.Run(() =>
                {
                    Call.Check(Native.crater_gpu_preview_move(own, (float*)matrix));
                    return true;
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<bool>(error);
            }
        }

        /// <summary>How many vertices the result has. Some of them belong to no triangle.</summary>
        public int VertexCount => checked((int)Info().vertex_count);
        /// <summary>How many triangles the result has.</summary>
        public int TriangleCount => checked((int)Info().triangle_count);
        /// <summary>The result has a direction for each vertex.</summary>
        public bool HasNormals => Info().has_normals != 0;
        /// <summary>The result has UVs.</summary>
        public bool HasUVs => Info().has_uvs != 0;
        /// <summary>The result has colours.</summary>
        public bool HasColors => Info().has_colors != 0;
        /// <summary>The result has tangents.</summary>
        public bool HasTangents => Info().has_tangents != 0;
        /// <summary>The result has a number for each triangle.</summary>
        public bool HasMaterials => Info().has_materials != 0;

        /// <summary>
        /// Copies arrays of the result straight into your memory. What lies
        /// behind the result there stays as it was.
        /// </summary>
        public void CopyTo(MeshMemory memory)
        {
            CraterGpuMeshInfo info = Info();
            using var call = new Call();
            IntPtr own = (IntPtr)Use(call);
            memory.Fill(checked((int)info.vertex_count), checked((int)info.triangle_count),
                to => Native.crater_gpu_preview_read_into((CraterGpuPreview*)own, to));
        }

        /// <summary>
        /// Copies the result of the last move into buffers of another program on
        /// the same GPU, as <see cref="GpuMesh.CopyTo(in GpuBuffers, GpuEvent?, GpuEvent?)"/> does.
        /// </summary>
        public void CopyTo(in GpuBuffers buffers, GpuEvent? wait = null, GpuEvent? signal = null)
        {
            using var call = new Call();
            CraterGpuPreview* own = Use(call);
            CraterGpuMeshBuffers to = buffers.Native;
            CraterGpuEvent before = GpuEvent.From(wait), after = GpuEvent.From(signal);
            Call.Check(Native.crater_gpu_preview_copy_to_buffers(own, &to, wait is null ? null : &before, signal is null ? null : &after));
        }

        /// <summary>The result as a mesh of its own, without vertices that no triangle uses.</summary>
        public Mesh ToMesh()
        {
            using var call = new Call();
            CraterMesh* found;
            Call.Check(Native.crater_gpu_preview_read(Use(call), &found));
            return new Mesh(found);
        }

        /// <summary>The same in the background.</summary>
        public Task<Mesh> ToMeshAsync(CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                CraterGpuPreview* own = Use(call);
                return call.Run(() =>
                {
                    CraterMesh* found;
                    Call.Check(Native.crater_gpu_preview_read(own, &found));
                    return new Mesh(found);
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<Mesh>(error);
            }
        }

        /// <summary>The result in the memory of the GPU. Later moves do not change it.</summary>
        public GpuMesh Keep()
        {
            using var call = new Call();
            CraterGpuMesh* found;
            Call.Check(Native.crater_gpu_preview_keep(Use(call), &found));
            return new GpuMesh(found);
        }

        /// <summary>Frees its memory on the GPU.</summary>
        public void Dispose() => handle.Dispose();
    }
}

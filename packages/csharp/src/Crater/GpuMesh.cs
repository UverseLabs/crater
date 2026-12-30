using System;
using System.Numerics;
using System.Threading;
using System.Threading.Tasks;

namespace Crater
{
    /// <summary>
    /// Your own memory for the arrays of a mesh. What stays empty is not copied.
    /// </summary>
    public ref struct MeshMemory
    {
        /// <summary>Where each vertex is.</summary>
        public Span<Vector3> Positions;
        /// <summary>Three vertices for each triangle.</summary>
        public Span<uint> Indices;
        /// <summary>A direction for each vertex.</summary>
        public Span<Vector3> Normals;
        /// <summary>Two numbers for each vertex.</summary>
        public Span<Vector2> UVs;
        /// <summary>Four numbers for each vertex.</summary>
        public Span<Vector4> Colors;
        /// <summary>Four numbers for each vertex.</summary>
        public Span<Vector4> Tangents;
        /// <summary>A number for each triangle.</summary>
        public Span<uint> Materials;

        internal unsafe delegate CraterStatus Work(CraterMeshMemory* memory);

        internal unsafe void Fill(int vertices, int triangles, Work work)
        {
            static void Room(string name, int length, int needed)
            {
                if (length != 0 && length < needed)
                {
                    throw new InvalidInputException($"{name} has room for {length}, but the mesh needs {needed}");
                }
            }
            Room(nameof(Positions), Positions.Length, vertices);
            Room(nameof(Indices), Indices.Length, checked(triangles * 3));
            Room(nameof(Normals), Normals.Length, vertices);
            Room(nameof(UVs), UVs.Length, vertices);
            Room(nameof(Colors), Colors.Length, vertices);
            Room(nameof(Tangents), Tangents.Length, vertices);
            Room(nameof(Materials), Materials.Length, triangles);
            fixed (Vector3* positions = Positions, normals = Normals)
            fixed (uint* indices = Indices, materials = Materials)
            fixed (Vector2* uvs = UVs)
            fixed (Vector4* colors = Colors, tangents = Tangents)
            {
                var memory = new CraterMeshMemory
                {
                    positions = (float*)positions,
                    indices = indices,
                    normals = (float*)normals,
                    uvs = (float*)uvs,
                    colors = (float*)colors,
                    tangents = (float*)tangents,
                    materials = materials,
                    vertex_count = (nuint)vertices,
                    triangle_count = (nuint)triangles,
                };
                Call.Check(work(&memory));
            }
        }
    }

    /// <summary>A mesh in the memory of the GPU.</summary>
    public sealed unsafe class GpuMesh : IDisposable
    {
        internal const string NoChain =
            "This operation does not take a mesh that is only on the GPU. Copy it with ToMesh() first.";

        /// <summary>Null when it belongs to a plugin.</summary>
        internal readonly GpuMeshHandle? Handle;
        private readonly CraterGpuMeshInfo info;
        private readonly PluginMesh? plugin;
        private int isGone;

        /// <summary>A mesh in the memory of a <see cref="GpuPlugin"/>.</summary>
        public GpuMesh(PluginMesh own)
        {
            plugin = own ?? throw new ArgumentNullException(nameof(own));
            static byte Bit(bool value) => value ? (byte)1 : (byte)0;
            info = new CraterGpuMeshInfo
            {
                vertex_count = (nuint)own.VertexCount,
                triangle_count = (nuint)own.TriangleCount,
                uploaded = Bit(own.Uploaded),
                has_normals = Bit(own.HasNormals),
                has_uvs = Bit(own.HasUVs),
                has_colors = Bit(own.HasColors),
                has_tangents = Bit(own.HasTangents),
                has_materials = Bit(own.HasMaterials),
            };
        }

        /// <summary>What a plugin passed in, so that it finds its own meshes again. Null for one of Crater.</summary>
        public PluginMesh? Plugin => isGone == 0 ? plugin : throw new ObjectDisposedException(nameof(GpuMesh));

        internal GpuMesh(CraterGpuMesh* own)
        {
            Handle = new GpuMeshHandle(own);
            CraterGpuMeshInfo found;
            Call.Check(Native.crater_gpu_mesh_info(own, &found));
            info = found;
        }

        /// <summary>How many vertices it has. After a Boolean some of them belong to no triangle.</summary>
        public int VertexCount => checked((int)info.vertex_count);
        /// <summary>How many triangles it has.</summary>
        public int TriangleCount => checked((int)info.triangle_count);
        /// <summary>The CPU finished this mesh, and it was copied to the GPU.</summary>
        public bool Uploaded => info.uploaded != 0;
        /// <summary>It has a direction for each vertex.</summary>
        public bool HasNormals => info.has_normals != 0;
        /// <summary>It has UVs.</summary>
        public bool HasUVs => info.has_uvs != 0;
        /// <summary>It has colours.</summary>
        public bool HasColors => info.has_colors != 0;
        /// <summary>It has tangents.</summary>
        public bool HasTangents => info.has_tangents != 0;
        /// <summary>It has a number for each triangle.</summary>
        public bool HasMaterials => info.has_materials != 0;

        /// <summary>Copies it into ordinary memory, without vertices that no triangle uses.</summary>
        public Mesh ToMesh()
        {
            if (Plugin is PluginMesh other) return other.ToMesh();
            using var call = new Call();
            CraterMesh* found;
            Call.Check(Native.crater_gpu_mesh_read(call.Use(this, "mesh"), &found));
            return new Mesh(found);
        }

        /// <summary>The same in the background.</summary>
        public Task<Mesh> ToMeshAsync(CancellationToken cancel = default)
        {
            if (isGone == 0 && plugin != null) return plugin.ToMeshAsync(cancel);
            var call = new Call(true);
            try
            {
                CraterGpuMesh* own = call.Use(this, "mesh");
                return call.Run(() =>
                {
                    CraterMesh* found;
                    Call.Check(Native.crater_gpu_mesh_read(own, &found));
                    return new Mesh(found);
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<Mesh>(error);
            }
        }

        /// <summary>Copies arrays from the GPU straight into your memory.</summary>
        public void CopyTo(MeshMemory memory)
        {
            if (Plugin is PluginMesh other)
            {
                other.CopyTo(memory);
                return;
            }
            using var call = new Call();
            IntPtr own = (IntPtr)call.Use(this, "mesh");
            memory.Fill(VertexCount, TriangleCount, to => Native.crater_gpu_mesh_read_into((CraterGpuMesh*)own, to));
        }

        /// <summary>
        /// Copies the arrays into buffers of another program on the same GPU,
        /// such as the vertex buffer of a game engine. Nothing goes through
        /// ordinary memory.
        /// </summary>
        /// <param name="buffers">Where they go. Arrays without a buffer are not copied.</param>
        /// <param name="wait">When the other program no longer needs what is in the buffers. Null when that is already so.</param>
        /// <param name="signal">Happens when the copy is there, and this method returns before. Null to wait for the copy.</param>
        public void CopyTo(in GpuBuffers buffers, GpuEvent? wait = null, GpuEvent? signal = null)
        {
            if (Plugin is PluginMesh other)
            {
                other.CopyTo(buffers, wait, signal);
                return;
            }
            using var call = new Call();
            CraterGpuMesh* own = call.Use(this, "mesh");
            CraterGpuMeshBuffers to = buffers.Native;
            CraterGpuEvent before = GpuEvent.From(wait), after = GpuEvent.From(signal);
            Call.Check(Native.crater_gpu_mesh_copy_to_buffers(own, &to, wait is null ? null : &before, signal is null ? null : &after));
        }

        /// <summary>Frees its memory on the GPU.</summary>
        public void Dispose()
        {
            if (Interlocked.Exchange(ref isGone, 1) != 0) return;
            Handle?.Dispose();
            plugin?.Dispose();
        }

        /// <inheritdoc/>
        public override string ToString() => $"GpuMesh with {VertexCount} vertices and {TriangleCount} triangles";

        /// <summary>Not possible.</summary>
        [Obsolete(NoChain, true)]
        public static implicit operator Mesh(GpuMesh mesh) => throw new GpuChainException(NoChain);
    }
}

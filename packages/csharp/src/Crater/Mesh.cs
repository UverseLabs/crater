using System;
using System.IO;
using System.Numerics;
using System.Threading;
using System.Threading.Tasks;

namespace Crater
{
    /// <summary>
    /// A triangle mesh. It never changes: every operation returns a new one.
    /// Several threads can use it at once.
    /// </summary>
    public sealed unsafe class Mesh : IDisposable
    {
        internal readonly MeshHandle Handle;

        internal Mesh(CraterMesh* own)
        {
            Handle = new MeshHandle(own);
            CraterMeshArrays arrays = Handle.Arrays;
            Values<T>? Some<T>(void* from, nuint count) where T : unmanaged =>
                from == null ? null : new Values<T>(Handle, from, (long)count);
            VertexCount = checked((int)arrays.vertex_count);
            TriangleCount = checked((int)arrays.triangle_count);
            Positions = new Values<Vector3>(Handle, arrays.positions, VertexCount);
            Indices = new Values<uint>(Handle, arrays.indices, (long)arrays.triangle_count * 3);
            Normals = Some<Vector3>(arrays.normals, arrays.vertex_count);
            UVs = Some<Vector2>(arrays.uvs, arrays.vertex_count);
            Colors = Some<Vector4>(arrays.colors, arrays.vertex_count);
            Tangents = Some<Vector4>(arrays.tangents, arrays.vertex_count);
            Materials = Some<uint>(arrays.materials, arrays.triangle_count);
            Operands = Some<uint>(Native.crater_mesh_operands(own), arrays.triangle_count);
        }

        /// <summary>Makes a mesh. Crater copies the arrays once and keeps nothing of yours.</summary>
        /// <param name="positions">Where each vertex is.</param>
        /// <param name="indices">Three vertices for each triangle, counterclockwise from outside.</param>
        /// <param name="normals">A direction for each vertex.</param>
        /// <param name="uvs">Two numbers for each vertex.</param>
        /// <param name="colors">Four numbers for each vertex.</param>
        /// <param name="tangents">Four numbers for each vertex. The last one is the side of the bitangent.</param>
        /// <param name="materials">A number for each triangle.</param>
        public Mesh(Points positions, Indices indices, Points normals = default,
            ReadOnlySpan<Vector2> uvs = default, ReadOnlySpan<Vector4> colors = default,
            ReadOnlySpan<Vector4> tangents = default, Indices materials = default)
            : this(Make(positions, indices, normals, uvs, colors, tangents, materials)) { }

        private static CraterMesh* Make(Points positions, Indices indices, Points normals,
            ReadOnlySpan<Vector2> uvs, ReadOnlySpan<Vector4> colors, ReadOnlySpan<Vector4> tangents, Indices materials)
        {
            using var call = new Call();
            int vertices = positions.Count, triangles = indices.Count / 3;
            if (indices.Count % 3 != 0)
            {
                throw new InvalidInputException($"indices need three numbers for each triangle, and {indices.Count} do not divide by 3");
            }
            static void Fits(string name, int count, int needed)
            {
                if (count != 0 && count != needed)
                {
                    throw new InvalidInputException($"{name} has {count} entries, but the mesh needs {needed}");
                }
            }
            Fits(nameof(normals), normals.Count, vertices);
            Fits(nameof(uvs), uvs.Length, vertices);
            Fits(nameof(colors), colors.Length, vertices);
            Fits(nameof(tangents), tangents.Length, vertices);
            Fits(nameof(materials), materials.Count, triangles);
            CraterMesh* found;
            fixed (float* ownPositions = positions.Use(call), ownNormals = normals.Use(call))
            fixed (uint* ownIndices = indices.Use(call), ownMaterials = materials.Use(call))
            fixed (Vector2* ownUVs = uvs)
            fixed (Vector4* ownColors = colors, ownTangents = tangents)
            {
                var arrays = new CraterMeshArrays
                {
                    positions = ownPositions,
                    indices = ownIndices,
                    normals = ownNormals,
                    uvs = (float*)ownUVs,
                    colors = (float*)ownColors,
                    tangents = (float*)ownTangents,
                    materials = ownMaterials,
                    vertex_count = (nuint)vertices,
                    triangle_count = (nuint)triangles,
                };
                Call.Check(Native.crater_mesh_new(&arrays, &found));
            }
            return found;
        }

        /// <summary>How many vertices it has.</summary>
        public int VertexCount { get; }
        /// <summary>How many triangles it has.</summary>
        public int TriangleCount { get; }
        /// <summary>Where each vertex is. All arrays belong to the mesh and go with it.</summary>
        public Values<Vector3> Positions { get; }
        /// <summary>Three vertices for each triangle, counterclockwise from outside.</summary>
        public Values<uint> Indices { get; }
        /// <summary>A direction for each vertex, or null.</summary>
        public Values<Vector3>? Normals { get; }
        /// <summary>Two numbers for each vertex, or null.</summary>
        public Values<Vector2>? UVs { get; }
        /// <summary>Four numbers for each vertex, or null.</summary>
        public Values<Vector4>? Colors { get; }
        /// <summary>Four numbers for each vertex, or null.</summary>
        public Values<Vector4>? Tangents { get; }
        /// <summary>A number for each triangle, or null.</summary>
        public Values<uint>? Materials { get; }
        /// <summary>After a Boolean the mesh that each triangle comes from: 0 is the first one. Otherwise null.</summary>
        public Values<uint>? Operands { get; }

        /// <summary>A moved copy.</summary>
        public Mesh Transform(Matrix4x4 matrix)
        {
            using var call = new Call();
            CraterMesh* found;
            Call.Check(Native.crater_mesh_transform(call.Use(this, "mesh"), (float*)&matrix, &found));
            return new Mesh(found);
        }

        /// <summary>Reads an STL, OBJ, PLY or Crater file. The content says which one it is.</summary>
        public static Mesh Read(string path, ReadSettings? settings = null)
        {
            using var call = new Call();
            CraterMesh* found;
            Call.Check(Native.crater_read_file(call.Text(path, nameof(path)), ReadSettings.Write(settings, call), &found));
            return new Mesh(found);
        }

        /// <summary>Reads the bytes of a file.</summary>
        public static Mesh Read(ReadOnlySpan<byte> bytes, ReadSettings? settings = null)
        {
            using var call = new Call();
            CraterMesh* found;
            fixed (byte* own = bytes)
            {
                Call.Check(Native.crater_read_bytes(own, (nuint)bytes.Length, ReadSettings.Write(settings, call), &found));
            }
            return new Mesh(found);
        }

        /// <summary>The same in the background.</summary>
        public static Task<Mesh> ReadAsync(string path, ReadSettings? settings = null, CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                byte* own = call.Text(path, nameof(path));
                CraterReadSettings* with = ReadSettings.Write(settings, call);
                return call.Run(() =>
                {
                    CraterMesh* found;
                    Call.Check(Native.crater_read_file(own, with, &found));
                    return new Mesh(found);
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<Mesh>(error);
            }
        }

        /// <summary>The same in the background.</summary>
        public static Task<Mesh> ReadAsync(ReadOnlyMemory<byte> bytes, ReadSettings? settings = null, CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                byte* own = call.Take(bytes);
                var count = (nuint)bytes.Length;
                CraterReadSettings* with = ReadSettings.Write(settings, call);
                return call.Run(() =>
                {
                    CraterMesh* found;
                    Call.Check(Native.crater_read_bytes(own, count, with, &found));
                    return new Mesh(found);
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<Mesh>(error);
            }
        }

        /// <summary>Writes a file. Without a format its ending decides.</summary>
        public void Write(string path, MeshFormat? format = null)
        {
            using var call = new Call();
            Call.Check(Native.crater_write_file(call.Use(this, "mesh"), call.Text(path, nameof(path)), (int)(format ?? FormatOf(path))));
        }

        /// <summary>The bytes of a file.</summary>
        public Values<byte> Write(MeshFormat format)
        {
            using var call = new Call();
            CraterResult* found;
            Call.Check(Native.crater_write_bytes(call.Use(this, "mesh"), (int)format, &found));
            return Reader.Read(found, from => from.Values<byte>());
        }

        /// <summary>The same in the background.</summary>
        public Task WriteAsync(string path, MeshFormat? format = null, CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                CraterMesh* mesh = call.Use(this, "mesh");
                byte* own = call.Text(path, nameof(path));
                int number = (int)(format ?? FormatOf(path));
                return call.Run(() =>
                {
                    Call.Check(Native.crater_write_file(mesh, own, number));
                    return true;
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<bool>(error);
            }
        }

        /// <summary>The same in the background.</summary>
        public Task<Values<byte>> WriteAsync(MeshFormat format, CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                CraterMesh* mesh = call.Use(this, "mesh");
                return call.Run(() =>
                {
                    CraterResult* found;
                    Call.Check(Native.crater_write_bytes(mesh, (int)format, &found));
                    return Reader.Read(found, from => from.Values<byte>());
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<Values<byte>>(error);
            }
        }

        private static MeshFormat FormatOf(string path)
        {
            switch (Path.GetExtension(path).ToLowerInvariant())
            {
                case ".stl": return MeshFormat.Stl;
                case ".obj": return MeshFormat.Obj;
                case ".ply": return MeshFormat.Ply;
                case ".crater": return MeshFormat.Crater;
                default: throw new InvalidInputException($"the ending of {path} is none of .stl, .obj, .ply and .crater: pass a format");
            }
        }

        /// <summary>Frees the memory. Other meshes that were made from this one stay.</summary>
        public void Dispose() => Handle.Dispose();

        /// <inheritdoc/>
        public override string ToString() => $"Mesh with {VertexCount} vertices and {TriangleCount} triangles";
    }
}

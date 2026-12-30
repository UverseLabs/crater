using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;

namespace Crater
{
    /// <summary>
    /// Your own GPU code for operations of Crater, such as compute shaders of a
    /// game engine. Override what you have, and pass the plugin to
    /// <see cref="Crater.Gpu.Use"/>.
    /// </summary>
    /// <remarks>
    /// <para>There is a method for each one of <see cref="Crater.Gpu"/>, and with <c>Keep</c>
    /// before the name for each one of <see cref="GpuKept"/>: <c>KeepRemesh</c> is
    /// <c>gpu.Kept.Remesh</c>. The normal and the <c>Async</c> methods are apart,
    /// and so are those for a <see cref="Mesh"/> and for a <see cref="GpuMesh"/>.
    /// What you do not override goes on to the plugin before this one, and then to
    /// Crater, also when you call it with <c>base</c>.</para>
    /// <para>Settings that are null have their default. Throw an exception for a
    /// setting that you do not support. Everything passed in belongs to the
    /// caller, and an <c>Async</c> method has to copy arrays before it returns.
    /// When several threads use the <see cref="Crater.Gpu"/>, they call the plugin
    /// at the same time.</para>
    /// </remarks>
    public abstract partial class GpuPlugin
    {
        private Gpu? gpu;
        private GpuPlugin? next;

        /// <summary>The GPU that uses this plugin. Calling an operation of it runs your own one if you have it.</summary>
        protected Gpu Gpu => gpu ?? throw new InvalidOperationException("Pass the plugin to Gpu.Use first");

        internal void Start(Gpu own, GpuPlugin? before)
        {
            if (gpu != null) throw new InvalidOperationException("This plugin is in use already. Make another one");
            next = before;
            gpu = own;
        }
    }

    /// <summary>
    /// A mesh in the GPU memory of a <see cref="GpuPlugin"/>. Pass it to
    /// <c>new GpuMesh(…)</c>. The operations of Crater cannot read it, so they
    /// throw a <see cref="GpuChainException"/> for it.
    /// </summary>
    public abstract class PluginMesh : IDisposable
    {
        /// <summary>How many vertices it has.</summary>
        public abstract int VertexCount { get; }
        /// <summary>How many triangles it has.</summary>
        public abstract int TriangleCount { get; }
        /// <summary>The CPU finished this mesh, and it was copied to the GPU.</summary>
        public virtual bool Uploaded => false;
        /// <summary>It has a direction for each vertex.</summary>
        public virtual bool HasNormals => false;
        /// <summary>It has UVs.</summary>
        public virtual bool HasUVs => false;
        /// <summary>It has colours.</summary>
        public virtual bool HasColors => false;
        /// <summary>It has tangents.</summary>
        public virtual bool HasTangents => false;
        /// <summary>It has a number for each triangle.</summary>
        public virtual bool HasMaterials => false;

        /// <summary>Copies it into ordinary memory.</summary>
        public abstract Mesh ToMesh();
        /// <summary>The same without blocking the caller.</summary>
        public abstract Task<Mesh> ToMeshAsync(CancellationToken cancel);
        /// <summary>Copies the arrays that are not empty into the memory of the caller.</summary>
        public abstract void CopyTo(MeshMemory memory);
        /// <summary>Copies the arrays that have a buffer into buffers on the GPU, as <see cref="GpuMesh.CopyTo(in GpuBuffers, GpuEvent?, GpuEvent?)"/> says.</summary>
        public virtual void CopyTo(in GpuBuffers buffers, GpuEvent? wait, GpuEvent? signal) =>
            throw new NotSupportedException("This plugin cannot copy its meshes to other buffers");
        /// <summary>Frees its memory on the GPU. The <see cref="GpuMesh"/> calls it once.</summary>
        public abstract void Dispose();
    }

    /// <summary>
    /// A result in the GPU memory of a <see cref="GpuPlugin"/>. Pass it to
    /// <c>new GpuResult&lt;T&gt;(…)</c>.
    /// </summary>
    public abstract class PluginResult<T> : IDisposable
    {
        /// <summary>The CPU finished this result, and it was copied to the GPU.</summary>
        public virtual bool Uploaded => false;
        /// <summary>The arrays that <see cref="CopyTo"/> knows.</summary>
        public virtual IReadOnlyList<GpuArray> Arrays => Array.Empty<GpuArray>();

        /// <summary>Copies it into ordinary memory.</summary>
        public abstract T Read();
        /// <summary>The same without blocking the caller.</summary>
        public abstract Task<T> ReadAsync(CancellationToken cancel);
        /// <summary>Copies one of <see cref="Arrays"/> into the memory of the caller, which has the right size.</summary>
        /// <param name="index">Its number in <see cref="Arrays"/>.</param>
        /// <param name="memory">As many bytes as the array has.</param>
        public virtual void CopyTo(int index, Span<byte> memory) => throw new NotSupportedException();
        /// <summary>Frees its memory on the GPU. The <see cref="GpuResult{T}"/> calls it once.</summary>
        public abstract void Dispose();
    }

    /// <summary>
    /// Keeps the arguments of a call for as long as a plugin works. Otherwise
    /// the garbage collector could free a mesh while the plugin reads its arrays.
    /// </summary>
    internal static class Alive
    {
        public static void Keep(Mesh mesh) => GC.KeepAlive(mesh);
        public static void Keep(GpuMesh mesh) => GC.KeepAlive(mesh);
        public static void Keep(in Placed mesh) => GC.KeepAlive(mesh);
        public static void Keep(in Meshes meshes) => GC.KeepAlive(meshes);
        public static void Keep(in Points points) => GC.KeepAlive(points.Owner);
        public static void Keep(in Indices indices) => GC.KeepAlive(indices.Owner);

        public static void Keep(in NewPositions positions)
        {
            GC.KeepAlive(positions.Points.Owner);
            GC.KeepAlive(positions.Mesh);
            GC.KeepAlive(positions.Result);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        public static void Keep(ReadOnlySpan<BooleanStep> steps) { }
    }
}

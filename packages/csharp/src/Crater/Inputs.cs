using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Crater
{
    /// <summary>
    /// Points in space, or directions: a <c>Vector3[]</c>, a <c>float[]</c> with
    /// three numbers each, a span of one of them, or the vertices of a mesh.
    /// For another type with three floats there is <see cref="From{T}"/>.
    /// </summary>
    public readonly ref struct Points
    {
        internal readonly ReadOnlySpan<float> Data;
        internal readonly SafeHandle? Owner;

        private Points(ReadOnlySpan<float> data, SafeHandle? owner = null)
        {
            if (data.Length % 3 != 0)
            {
                throw new InvalidInputException($"points need three numbers each, and {data.Length} do not divide by 3");
            }
            Data = data;
            Owner = owner;
        }

        /// <summary>How many points there are.</summary>
        public int Count => Data.Length / 3;

        /// <summary>All of them, without a copy.</summary>
        public ReadOnlySpan<Vector3> Span => MemoryMarshal.Cast<float, Vector3>(Data);

        internal ReadOnlySpan<float> Use(Call call)
        {
            if (Owner != null) call.Hold(Owner, nameof(Mesh));
            return Data;
        }

        /// <summary>From a type of your own that is three floats.</summary>
        public static unsafe Points From<T>(ReadOnlySpan<T> points) where T : unmanaged => sizeof(T) == 12
            ? new Points(MemoryMarshal.Cast<T, float>(points))
            : throw new InvalidInputException($"{typeof(T).Name} has {sizeof(T)} bytes, and a point has 12");

        /// <summary>From memory that somebody else owns.</summary>
        public static unsafe Points From(float* points, int count) => new Points(new ReadOnlySpan<float>(points, checked(count * 3)));

        /// <summary>Three numbers each.</summary>
        public static implicit operator Points(float[] points) => new Points(points);
        /// <summary>Three numbers each.</summary>
        public static implicit operator Points(ReadOnlySpan<float> points) => new Points(points);
        /// <summary>Three numbers each.</summary>
        public static implicit operator Points(Span<float> points) => new Points(points);
        /// <summary>From vectors.</summary>
        public static implicit operator Points(Vector3[] points) => From<Vector3>(points);
        /// <summary>From vectors.</summary>
        public static implicit operator Points(ReadOnlySpan<Vector3> points) => From(points);
        /// <summary>From vectors.</summary>
        public static implicit operator Points(Span<Vector3> points) => From<Vector3>(points);
        /// <summary>From what Crater returned.</summary>
        public static implicit operator Points(Values<Vector3> points) =>
            new Points(MemoryMarshal.Cast<Vector3, float>(points.Span), points.Owner);
        /// <summary>The vertices of a mesh.</summary>
        public static implicit operator Points(Mesh mesh) =>
            new Points(MemoryMarshal.Cast<Vector3, float>(mesh.Positions.Span), mesh.Handle);
    }

    /// <summary>Numbers of vertices or triangles, as <c>int</c> or <c>uint</c>.</summary>
    public readonly ref struct Indices
    {
        internal readonly ReadOnlySpan<uint> Data;
        internal readonly SafeHandle? Owner;

        private Indices(ReadOnlySpan<uint> data, SafeHandle? owner = null)
        {
            Data = data;
            Owner = owner;
        }

        /// <summary>All of them, without a copy.</summary>
        public ReadOnlySpan<uint> Span => Data;

        internal ReadOnlySpan<uint> Use(Call call)
        {
            if (Owner != null) call.Hold(Owner, nameof(Mesh));
            return Data;
        }

        /// <summary>How many numbers there are.</summary>
        public int Count => Data.Length;

        /// <summary>From memory that somebody else owns.</summary>
        public static unsafe Indices From(uint* numbers, int count) => new Indices(new ReadOnlySpan<uint>(numbers, count));

        /// <summary>From an array.</summary>
        public static implicit operator Indices(uint[] numbers) => new Indices(numbers);
        /// <summary>From an array. A negative number is refused like one that is too large.</summary>
        public static implicit operator Indices(int[] numbers) => new Indices(MemoryMarshal.Cast<int, uint>(numbers));
        /// <summary>From a span.</summary>
        public static implicit operator Indices(ReadOnlySpan<uint> numbers) => new Indices(numbers);
        /// <summary>From a span.</summary>
        public static implicit operator Indices(ReadOnlySpan<int> numbers) => new Indices(MemoryMarshal.Cast<int, uint>(numbers));
        /// <summary>From a span.</summary>
        public static implicit operator Indices(Span<uint> numbers) => new Indices(numbers);
        /// <summary>From a span.</summary>
        public static implicit operator Indices(Span<int> numbers) => new Indices(MemoryMarshal.Cast<int, uint>(numbers));
        /// <summary>From what Crater returned.</summary>
        public static implicit operator Indices(Values<uint> numbers) => new Indices(numbers.Span, numbers.Owner);
    }

    /// <summary>A mesh and the matrix that places it. A mesh alone stays where it is.</summary>
    public readonly struct Placed
    {
        private readonly Matrix4x4 place;
        private readonly Mesh mesh;

        /// <summary>A mesh in another place.</summary>
        public Placed(Mesh mesh, Matrix4x4 place)
        {
            this.mesh = mesh;
            this.place = place;
            GpuMesh = null;
            Moves = true;
        }

        /// <summary>
        /// A mesh that is only on the GPU, in another place. Only a
        /// <see cref="GpuPlugin"/> takes one.
        /// </summary>
        public Placed(GpuMesh mesh, Matrix4x4 place)
        {
            this.mesh = null!;
            this.place = place;
            GpuMesh = mesh ?? throw new ArgumentNullException(nameof(mesh));
            Moves = true;
        }

        /// <summary>
        /// The mesh itself, which does not change. Throws a
        /// <see cref="GpuChainException"/> when it is only on the GPU.
        /// </summary>
        public Mesh Mesh => GpuMesh is null ? mesh : throw new GpuChainException(GpuMesh.NoChain);

        /// <summary>The mesh when it is only on the GPU, or null.</summary>
        public GpuMesh? GpuMesh { get; }

        /// <summary>Where it is.</summary>
        public Matrix4x4 Place => Moves ? place : Matrix4x4.Identity;

        internal bool Moves { get; }

        /// <summary>A mesh where it is.</summary>
        public static implicit operator Placed(Mesh mesh) => new Placed(mesh);

        /// <summary>A mesh in another place.</summary>
        public static implicit operator Placed((Mesh Mesh, Matrix4x4 Place) from) => new Placed(from.Mesh, from.Place);

        /// <summary>A mesh that is only on the GPU. Only a <see cref="GpuPlugin"/> takes one.</summary>
        public static implicit operator Placed(GpuMesh mesh) => new Placed(mesh);

        /// <summary>The same in another place.</summary>
        public static implicit operator Placed((GpuMesh Mesh, Matrix4x4 Place) from) => new Placed(from.Mesh, from.Place);

        private Placed(Mesh mesh) : this() => this.mesh = mesh;

        private Placed(GpuMesh mesh) : this()
        {
            this.mesh = null!;
            GpuMesh = mesh ?? throw new ArgumentNullException(nameof(mesh));
        }
    }

    /// <summary>One or more meshes, each with or without a matrix that places it.</summary>
    public readonly struct Meshes
    {
        private readonly Placed one;
        private readonly IReadOnlyList<Placed>? placed;
        private readonly IReadOnlyList<Mesh>? all;
        private readonly bool isOne;

        private Meshes(Placed one)
        {
            this = default;
            this.one = one;
            isOne = true;
        }

        /// <summary>From any list.</summary>
        public Meshes(IReadOnlyList<Mesh> meshes)
        {
            this = default;
            all = meshes ?? throw new ArgumentNullException(nameof(meshes));
        }

        /// <summary>From any list.</summary>
        public Meshes(IReadOnlyList<Placed> meshes)
        {
            this = default;
            placed = meshes ?? throw new ArgumentNullException(nameof(meshes));
        }

        /// <summary>How many there are.</summary>
        public int Count => isOne ? 1 : placed?.Count ?? all?.Count ?? 0;

        /// <summary>One of them.</summary>
        public Placed this[int index] => isOne ? one : placed != null ? placed[index] : all![index];

        /// <summary>One mesh.</summary>
        public static implicit operator Meshes(Mesh mesh) => new Meshes((Placed)mesh);
        /// <summary>One mesh in another place.</summary>
        public static implicit operator Meshes(Placed mesh) => new Meshes(mesh);
        /// <summary>One mesh in another place.</summary>
        public static implicit operator Meshes((Mesh Mesh, Matrix4x4 Place) from) => new Meshes((Placed)from);
        /// <summary>From an array.</summary>
        public static implicit operator Meshes(Mesh[] meshes) => new Meshes(meshes);
        /// <summary>From a list.</summary>
        public static implicit operator Meshes(List<Mesh> meshes) => new Meshes(meshes);
        /// <summary>From an array.</summary>
        public static implicit operator Meshes(Placed[] meshes) => new Meshes(meshes);
        /// <summary>From a list.</summary>
        public static implicit operator Meshes(List<Placed> meshes) => new Meshes(meshes);

        /// <summary>One that is only on the GPU. Only a <see cref="GpuPlugin"/> takes it.</summary>
        public static implicit operator Meshes(GpuMesh mesh) => new Meshes((Placed)mesh);
        /// <summary>The same in another place.</summary>
        public static implicit operator Meshes((GpuMesh Mesh, Matrix4x4 Place) from) => new Meshes((Placed)from);
        /// <summary>From an array.</summary>
        public static implicit operator Meshes(GpuMesh[] meshes) => new Meshes(Array.ConvertAll(meshes, own => (Placed)own));
    }

    /// <summary>One step of a <c>BooleanChain</c>.</summary>
    public readonly struct BooleanStep
    {
        /// <summary>What to do with the next mesh.</summary>
        /// <param name="operation">What to do.</param>
        /// <param name="mesh">The next mesh.</param>
        /// <param name="isSheet">The mesh is an open surface, and the space behind it counts as its inside.</param>
        public BooleanStep(BooleanOperation operation, Placed mesh, bool isSheet = false)
        {
            Operation = operation;
            Mesh = mesh;
            IsSheet = isSheet;
        }

        /// <summary>What to do.</summary>
        public BooleanOperation Operation { get; }
        /// <summary>The next mesh.</summary>
        public Placed Mesh { get; }
        /// <summary>The mesh is an open surface, and the space behind it counts as its inside.</summary>
        public bool IsSheet { get; }
    }

    /// <summary>How many numbers a grid has along each axis. One number is for all three.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct GridSize : IEquatable<GridSize>
    {
        private readonly uint x, y, z;

        /// <summary>A number for each axis.</summary>
        public GridSize(int x, int y, int z)
        {
            this.x = Call.Count(x, nameof(x));
            this.y = Call.Count(y, nameof(y));
            this.z = Call.Count(z, nameof(z));
        }

        /// <summary>Along x.</summary>
        public int X => (int)x;
        /// <summary>Along y.</summary>
        public int Y => (int)y;
        /// <summary>Along z.</summary>
        public int Z => (int)z;

        /// <summary>The same for all axes.</summary>
        public static implicit operator GridSize(int size) => new GridSize(size, size, size);
        /// <summary>A number for each axis.</summary>
        public static implicit operator GridSize((int X, int Y, int Z) size) => new GridSize(size.X, size.Y, size.Z);

        /// <inheritdoc/>
        public bool Equals(GridSize other) => x == other.x && y == other.y && z == other.z;
        /// <inheritdoc/>
        public override bool Equals(object? other) => other is GridSize size && Equals(size);
        /// <inheritdoc/>
        public override int GetHashCode() => HashCode.Combine(x, y, z);
        /// <inheritdoc/>
        public override string ToString() => $"{x} x {y} x {z}";
    }
}

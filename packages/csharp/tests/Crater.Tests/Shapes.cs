using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Xunit;

namespace Crater.Tests
{
    /// <summary>Shapes for the tests, and ways to compare them.</summary>
    internal static class Shapes
    {
        public static Mesh Ball(int rings = 16, double radius = 1) => Cpu.Sphere(radius, 2 * rings, rings);
        public static Mesh Box(double size = 1) => Cpu.Box(size, size, size);
        public static Matrix4x4 At(float x, float y = 0, float z = 0) => Matrix4x4.CreateTranslation(x, y, z);
        public static Mesh OneTriangle => new Mesh(new[] { 0f, 0, 0, 1, 0, 0, 0, 1, 0 }, new uint[] { 0, 1, 2 });

        /// <summary>With everything that a mesh can carry.</summary>
        public static Mesh Dressed(int material = 0)
        {
            using Mesh bare = Cpu.Torus(1, 0.4, 24, 12);
            int n = bare.VertexCount;
            return new Mesh(bare.Positions, bare.Indices, bare.Normals!,
                bare.UVs!.Span,
                Enumerable.Range(0, n).Select(i => new Vector4((float)i / n, 0.5f, 0, 1)).ToArray(),
                bare.Normals!.Select(own => new Vector4(Vector3.Normalize(new Vector3(-own.Z, 0, own.X) + new Vector3(0, 1e-3f, 0)), 1)).ToArray(),
                Enumerable.Range(0, bare.TriangleCount).Select(i => (uint)(i % 3 + material)).ToArray());
        }

        /// <summary>The same solid: closed, with the same volume and size.</summary>
        public static void SameSolid(Mesh a, Mesh b, double tolerance = 1e-5)
        {
            MeshReport one = Cpu.Inspect(a), two = Cpu.Inspect(b);
            Assert.Equal(one.Closed, two.Closed);
            Assert.InRange(two.Volume, one.Volume - tolerance, one.Volume + tolerance);
            Assert.InRange(two.Area, one.Area - 10 * tolerance, one.Area + 10 * tolerance);
            Assert.True(((Vector3)one.Min - (Vector3)two.Min).Length() < tolerance && ((Vector3)one.Max - (Vector3)two.Max).Length() < tolerance);
        }

        public static void Near(IReadOnlyList<Vector3> a, IReadOnlyList<Vector3> b, float tolerance)
        {
            Assert.Equal(a.Count, b.Count);
            for (int i = 0; i < a.Count; i++) Assert.True((a[i] - b[i]).Length() <= tolerance, $"{i}: {a[i]} and {b[i]}");
        }
    }

    /// <summary>Only runs where there is a GPU.</summary>
    public sealed class GpuFactAttribute : FactAttribute
    {
        public GpuFactAttribute()
        {
            if (!Graphics.IsThere) Skip = "needs a GPU";
        }
    }
}

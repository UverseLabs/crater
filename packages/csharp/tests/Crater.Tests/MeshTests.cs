using System;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Xunit;
using static Crater.Tests.Shapes;

namespace Crater.Tests
{
    public class MeshTests
    {
        private static readonly Vector3[] Corners = { new(0, 0, 0), new(1, 0, 0), new(0, 1, 0) };

        private struct Own { public float A, B; public float C { get; set; } }

        [Fact]
        public unsafe void EveryKindOfInput()
        {
            float[] numbers = { 0, 0, 0, 1, 0, 0, 0, 1, 0 };
            int[] signed = { 0, 1, 2 };
            uint[] unsigned = { 0, 1, 2 };
            using var one = new Mesh(Corners, signed);
            using var two = new Mesh(numbers.AsSpan(), unsigned.AsSpan());
            using var three = new Mesh(one.Positions, one.Indices);
            IntPtr place = Marshal.AllocHGlobal(36);
            Mesh four, five;
            try
            {
                numbers.CopyTo(new Span<float>((void*)place, 9));
                fixed (uint* own = unsigned)
                {
                    four = new Mesh(Points.From((float*)place, 3), Indices.From(own, 3));
                }
            }
            finally
            {
                Marshal.FreeHGlobal(place);
            }
            five = new Mesh(Points.From<Own>(new Own[] { new() { A = 0 }, new() { A = 1 }, new() { B = 1 } }), signed.AsSpan());
            foreach (Mesh mesh in new[] { one, two, three, four, five })
            {
                Assert.Equal(Corners, mesh.Positions);
                Assert.Equal(unsigned, mesh.Indices);
                Assert.Null(mesh.Normals);
                Assert.Null(mesh.Operands);
            }
        }

        [Fact]
        public void NothingOfTheCallerIsKept()
        {
            Vector3[] own = (Vector3[])Corners.Clone();
            using var mesh = new Mesh(own, new[] { 0, 1, 2 });
            own[0] = new Vector3(9);
            Assert.Equal(Corners[0], mesh.Positions[0]);
        }

        [Fact]
        public void AsyncTakesACopyAtOnce()
        {
            // The array changes right after the call, before the work begins.
            using Mesh mesh = Ball(48);
            Vector3[] points = Enumerable.Repeat(new Vector3(2, 0, 0), 200000).ToArray();
            Task<Values<float>> later = Cpu.SignedDistancesAsync(mesh, points);
            Array.Clear(points, 0, points.Length);
            Assert.All(later.Result.ToArray(), distance => Assert.InRange(distance, 0.99f, 1.01f));
        }

        [Fact]
        public void Channels()
        {
            using Mesh mesh = Dressed(5);
            Assert.Equal(mesh.VertexCount, mesh.Normals!.Length);
            Assert.Equal(mesh.VertexCount, mesh.UVs!.Length);
            Assert.Equal(mesh.VertexCount, mesh.Colors!.Length);
            Assert.Equal(mesh.VertexCount, mesh.Tangents!.Length);
            Assert.Equal(new uint[] { 5, 6, 7 }, mesh.Materials!.Take(3));
            var target = new Vector3[mesh.VertexCount];
            mesh.Positions.CopyTo(target);
            Assert.Equal(mesh.Positions, target);
            Assert.Equal(mesh.Positions[1].Y, mesh.Positions.As<float>()[4]);
            Assert.Throws<ArgumentException>(() => mesh.Positions.CopyTo(new Vector3[3]));
            Assert.Throws<IndexOutOfRangeException>(() => mesh.Positions[mesh.VertexCount]);
            Assert.Throws<InvalidInputException>(() => new Mesh(Corners, new[] { 0, 1, 2 }).Positions.As<Vector2>());
        }

        [Fact]
        public void WrongMeshes()
        {
            void Wrong(string text, Func<Mesh> make) => Assert.Contains(text, Assert.Throws<InvalidInputException>(make).Message);
            Wrong("divide by 3", () => new Mesh(Corners, new[] { 0, 1 }));
            Wrong("three numbers", () => new Mesh(new float[4], new[] { 0, 1, 2 }));
            Wrong("3", () => new Mesh(Corners, new[] { 0, 1, 3 }));
            Wrong("", () => new Mesh(Corners, new[] { 0, 1, -1 }));
            Wrong("normals", () => new Mesh(Corners, new[] { 0, 1, 2 }, new Vector3[2]));
            Wrong("uvs", () => new Mesh(Corners, new[] { 0, 1, 2 }, uvs: new Vector2[4]));
            Wrong("colors", () => new Mesh(Corners, new[] { 0, 1, 2 }, colors: new Vector4[4]));
            Wrong("tangents", () => new Mesh(Corners, new[] { 0, 1, 2 }, tangents: new Vector4[4]));
            Wrong("materials", () => new Mesh(Corners, new[] { 0, 1, 2 }, materials: new[] { 1, 2 }));
            Wrong("finite", () => new Mesh(new[] { float.NaN, 0, 0, 1, 0, 0, 0, 1, 0 }, new[] { 0, 1, 2 }));
        }

        [Fact]
        public void WrongCalls()
        {
            using Mesh ball = Ball(), box = Box();
            Assert.Throws<ArgumentNullException>(() => Cpu.Subtract((Mesh)null!, box));
            Assert.Throws<ArgumentNullException>(() => Cpu.Subtract(ball, (Meshes)(Mesh)null!));
            Assert.Throws<ArgumentNullException>(() => Mesh.Read((string)null!));
            Assert.Contains("ratio", Assert.Throws<InvalidInputException>(() => Cpu.Simplify(ball, new SimplifySettings { Ratio = 7 })).Message);
            Assert.Throws<InvalidInputException>(() => Cpu.Subdivide(ball, new SubdivideSettings { Levels = -1 }));
            Assert.Throws<InvalidInputException>(() => Cpu.Subtract(ball, box, new SubtractSettings { Sheets = (Sheets)77 }));
            OpenMeshException open = Assert.Throws<OpenMeshException>(() => Cpu.Subtract(ball, OneTriangle));
            Assert.IsAssignableFrom<CraterException>(open);
            Assert.Throws<IOException>(() => Mesh.Read("/there/is/no such file.stl"));
            Assert.Throws<IOException>(() => ball.Write("/there/is/no such folder/a.stl"));
            Assert.Contains("ending", Assert.Throws<InvalidInputException>(() => ball.Write("a.doc")).Message);
            Assert.Contains("format", Assert.Throws<CraterException>(() => Mesh.Read(new byte[] { 1, 2, 3 })).Message);
            Assert.ThrowsAsync<OpenMeshException>(() => Cpu.SubtractAsync(ball, OneTriangle)).Wait();
            Assert.Contains("sharp edges", Assert.Throws<CraterException>(() => Cpu.Union(box, ball, new UnionSettings { Reject = Defects.Creases, CreaseAngle = 1 })).Message);
        }

        [Theory]
        [InlineData("wall_material must be 3", "WallMaterial must be 3")]
        [InlineData("from move_vertices. Copy", "from MoveVertices. Copy")]
        [InlineData("max_scale min_scale", "MaxScale MinScale")]
        [InlineData("my_file.stl and a/b_c.x and My_own_file and crater_free", "my_file.stl and a/b_c.x and My_own_file and crater_free")]
        [InlineData("ratio", "ratio")]
        public void ErrorsUseTheNamesOfCSharp(string text, string want) => Assert.Equal(want, Call.Names(text));

        [Fact]
        public void APanicBecomesAnException()
        {
            CraterException error = Assert.Throws<CraterException>(() => Call.Check(Native.crater_test_panic()));
            Assert.Contains("only a test", error.Message);
            using Mesh box = Box();
            Assert.True(Cpu.Inspect(box).Closed);
        }

        [Fact]
        public void Disposed()
        {
            Mesh box = Box();
            Values<Vector3> positions = box.Positions;
            using Mesh later = Cpu.Offset(box, 0.1).Mesh;
            box.Dispose();
            box.Dispose();
            Assert.Throws<ObjectDisposedException>(() => positions[0]);
            Assert.Throws<ObjectDisposedException>(() => positions.ToArray());
            Assert.Throws<ObjectDisposedException>(() => Cpu.Inspect(box));
            Assert.ThrowsAsync<ObjectDisposedException>(() => Cpu.InspectAsync(box)).Wait();
            Assert.True(Cpu.Inspect(later).Closed);
        }

        [Fact]
        public void DisposedWhileItWorks()
        {
            for (int i = 0; i < 20; i++)
            {
                Mesh ball = Ball(40);
                Task<Mesh> later = Cpu.SmoothAsync(ball, new SmoothSettings { Iterations = 5 });
                ball.Dispose();
                using Mesh smooth = later.Result;
                Assert.True(Cpu.Inspect(smooth).Closed);
            }
        }

        [Fact]
        public async Task AsyncDoesNotBlock()
        {
            using Mesh ball = Ball(150);
            int caller = Environment.CurrentManagedThreadId;
            var watch = System.Diagnostics.Stopwatch.StartNew();
            Task<Mesh> later = Cpu.SmoothAsync(ball, new SmoothSettings { Iterations = 300 });
            double started = watch.Elapsed.TotalMilliseconds;
            Assert.False(later.IsCompleted, "that was too little work");
            using Mesh smooth = await later;
            Assert.True(started < watch.Elapsed.TotalMilliseconds / 3, $"{started} of {watch.Elapsed.TotalMilliseconds} ms");
            Assert.Equal(caller, caller);
        }

        [Fact]
        public async Task Cancelled()
        {
            using Mesh ball = Ball();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Cpu.SmoothAsync(ball, null, new CancellationToken(true)));
        }

        [Fact]
        public void Threads()
        {
            using Mesh ball = Ball(24), small = Ball(12, 0.5);
            Matrix4x4[] places = Enumerable.Range(0, 8).Select(i => At(0.3f + i / 20f, 0.1f)).ToArray();
            uint[][] want = places.Select(place => { using Mesh cut = Cpu.Subtract(ball, (small, place)); return cut.Indices.ToArray(); }).ToArray();
            Parallel.For(0, 200, i =>
            {
                using Mesh cut = Cpu.Subtract(ball, (small, places[i % 8]));
                Assert.Equal(want[i % 8], cut.Indices.ToArray());
                // The message of an error belongs to its thread.
                string text = $"{i}.none";
                Assert.Contains(text, Assert.Throws<InvalidInputException>(() => ball.Write(text)).Message);
                Assert.Contains(text, Assert.Throws<IOException>(() => Mesh.Read(text)).Message);
            });
        }

        private static long Memory()
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
            using var own = System.Diagnostics.Process.GetCurrentProcess();
            return own.WorkingSet64;
        }

        /// <summary>Both with and without Dispose. A leak would take gigabytes.</summary>
        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void LongLoopsDoNotLeak(bool disposes)
        {
            using Mesh ball = Ball(40), small = Ball(8, 0.4);
            void Step(int i)
            {
                Mesh moved = ball.Transform(At(i % 100 * 1e-3f)), cut = Cpu.Subtract(moved, (small, At(1)));
                Mesh smooth = Cpu.Smooth(cut);
                TriangleLabels parts = Cpu.Components(smooth);
                Values<Vector3> normals = Cpu.VertexNormals(smooth);
                Assert.Throws<OpenMeshException>(() => Cpu.Subtract(ball, OneTriangle));
                Assert.Equal(1, parts.Count);
                if (!disposes) return;
                foreach (IDisposable one in new IDisposable[] { moved, cut, smooth, parts, normals }) one.Dispose();
            }
            for (int i = 0; i < 100; i++) Step(i);
            Cpu.ClearCache();
            long before = Memory();
            for (int i = 0; i < 500; i++) Step(i);
            Cpu.ClearCache();
            long more = Memory() - before;
            Assert.True(more < 100_000_000, $"{more / 1e6} MB more");
        }

        [Fact]
        public void DetailsCollect()
        {
            using Mesh ball = Ball();
            Mesh? small = null;
            var calls = Details.Collect(() => small = Cpu.Simplify(ball, new SimplifySettings { Ratio = 0.5 }));
            Details own = Assert.Single(calls);
            Assert.Equal("simplify", own.Operation);
            Assert.Equal(small!.TriangleCount, own.Source.Triangles.Length);
            Assert.Equal(small.TriangleCount, own.Report<Reports.MeshSimplifyReport>().AchievedTriangleCount);
            Assert.Contains("MeshSimplifyReport", Assert.Throws<InvalidOperationException>(() => own.Report<Reports.BooleanResult>()).Message);
            Assert.Contains("Async", Assert.Throws<InvalidOperationException>(() => Details.Collect(() => Cpu.InspectAsync(ball))).Message);
            Assert.Throws<InvalidOperationException>(() => Details.Collect(() => Details.Collect(() => { })));
            Assert.Throws<DivideByZeroException>(() => Details.Collect(() => throw new DivideByZeroException()));
            Assert.Empty(Details.Collect(() => { }));
            Assert.Empty(Details.Collect(() => Assert.Throws<OpenMeshException>(() => Cpu.Subtract(ball, OneTriangle))));
        }

        [Fact]
        public void EveryDefaultIsTheOneOfTheEngine()
        {
            // Empty settings and none are the same.
            using Mesh ball = Ball(), box = Box();
            Assert.Equal(Cpu.Remesh(ball, 0.2).Positions, Cpu.Remesh(ball, 0.2, new RemeshSettings()).Positions);
            SameSolid(Cpu.Subtract(ball, box), Cpu.Subtract(ball, box, new SubtractSettings()));
            Assert.Equal(Cpu.Smooth(ball).Positions, Cpu.Smooth(ball, new SmoothSettings()).Positions);
        }
    }
}

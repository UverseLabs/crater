using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Xunit;
using static Crater.Tests.Shapes;

namespace Crater.Tests
{
    /// <summary>A mesh in the memory of a plugin. A real one would have buffers.</summary>
    internal sealed class HeldMesh : PluginMesh
    {
        public readonly Mesh Own;
        public int Gone;
        public HeldMesh(Mesh own) => Own = own;
        public override int VertexCount => Own.VertexCount;
        public override int TriangleCount => Own.TriangleCount;
        public override bool HasNormals => Own.Normals != null;
        public override Mesh ToMesh() => Own;
        public override Task<Mesh> ToMeshAsync(CancellationToken cancel) => Task.FromResult(Own);
        public override void CopyTo(MeshMemory memory) => Own.Positions.CopyTo(memory.Positions);
        public override void Dispose() => Gone++;
    }

    internal sealed class HeldResult<T> : PluginResult<T>
    {
        private readonly T own;
        public int Gone;
        public HeldResult(T own) => this.own = own;
        public override bool Uploaded => true;
        public override IReadOnlyList<GpuArray> Arrays => new[] { new GpuArray("numbers", typeof(byte), 3, 1, 3) };
        public override T Read() => own;
        public override Task<T> ReadAsync(CancellationToken cancel) => Task.FromResult(own);
        public override void CopyTo(int index, Span<byte> memory)
        {
            Assert.Equal((0, 3), (index, memory.Length));
            memory.Fill(7);
        }
        public override void Dispose() => Gone++;
    }

    internal static partial class Copies
    {
        public static Mesh Here(GpuMesh mesh) => mesh.ToMesh();
        public static Placed Here(Placed mesh) => mesh.GpuMesh is GpuMesh own ? (own.ToMesh(), mesh.Place) : mesh;
        public static Meshes Here(Meshes meshes) => Enumerable.Range(0, meshes.Count).Select(i => Here(meshes[i])).ToArray();
        public static BooleanStep[] Here(ReadOnlySpan<BooleanStep> steps) =>
            steps.ToArray().Select(own => new BooleanStep(own.Operation, Here(own.Mesh), own.IsSheet)).ToArray();

        public static GpuMesh Keep(Mesh? mesh) => mesh is null ? null! : new GpuMesh(new HeldMesh(mesh));
        public static GpuMesh[] Keep(Mesh?[] meshes) => meshes.Select(Keep).ToArray();
        public static GpuResult<T> Keep<T>(T? result) where T : class => result is null ? null! : new GpuResult<T>(new HeldResult<T>(result));
        public static (ImprintResult<GpuMesh>, ImprintResult<GpuMesh>) Keep((ImprintResult<Mesh> First, ImprintResult<Mesh> Second) own) => (Keep(own.First), Keep(own.Second));
    }

    internal sealed partial class WholePlugin
    {
        public override Mesh Read(ReadOnlySpan<byte> file, ReadSettings? settings = null) => Mesh.Read(file, settings);
        public override GpuMesh KeepRead(ReadOnlySpan<byte> file, ReadSettings? settings = null) => Copies.Keep(Mesh.Read(file, settings));
        public override Values<byte> Write(Mesh mesh, MeshFormat format) => mesh.Write(format);
        public override Values<byte> Write(GpuMesh mesh, MeshFormat format) => mesh.ToMesh().Write(format);
        public override GpuResult<Values<byte>> KeepWrite(Mesh mesh, MeshFormat format) => Copies.Keep(mesh.Write(format));
        public override GpuResult<Values<byte>> KeepWrite(GpuMesh mesh, MeshFormat format) => Copies.Keep(mesh.ToMesh().Write(format));
        public override Values<byte> ToPly(GpuMesh mesh) => mesh.ToMesh().Write(MeshFormat.Ply);
        public override Mesh MoveVertices(GpuMesh mesh, Points positions) => Cpu.MoveVertices(mesh.ToMesh(), positions);
        public override GpuMesh KeepMoveVertices(GpuMesh mesh, NewPositions positions) =>
            Copies.Keep(Cpu.MoveVertices(mesh.ToMesh(), positions.Mesh is GpuMesh from ? from.ToMesh().Positions : positions.Points));
    }

    public class PluginTests
    {
        private static readonly Lazy<(Gpu Gpu, PassingPlugin Plugin)> passing = new(() =>
        {
            var gpu = new Gpu();
            var plugin = new PassingPlugin();
            gpu.Use(plugin);
            return (gpu, plugin);
        });

        private static readonly Lazy<Gpu> whole = new(() =>
        {
            var gpu = new Gpu();
            gpu.Use(new WholePlugin());
            return gpu;
        });

        private static readonly string[] places = { "Gpu", "GpuAsync", "Kept", "KeptAsync" };

        /// <summary>Everything arrives as it was: Crater still gives the same results behind a plugin.</summary>
        [CaseTheory(true)]
        [MemberData(nameof(EveryCase.OnGpu), MemberType = typeof(EveryCase))]
        public void PassesOn(string name)
        {
            JsonElement one = Cases.ByName.Value[name];
            string operation = one.GetProperty("name").GetString()!;
            if (operation == "move_vertices") return;
            foreach (string place in places)
            {
                bool keeps = place.StartsWith("Kept");
                var arguments = new Arguments(one.GetProperty("arguments"), passing.Value.Gpu);
                EveryCase.Compare(one.GetProperty(keeps ? "kept" : "gpu"),
                    () => EveryCase.ReadInside(EveryCase.Result(Calls.All[$"{place} {operation}"](arguments))), 1e-6, keeps && operation == "field_boolean");
                string own = (keeps ? "Keep" : "") + operation.Replace("_", "") + (place.EndsWith("Async") ? "Async" : "");
                Assert.Contains(own, passing.Value.Plugin.Calls, StringComparer.OrdinalIgnoreCase);
            }
        }

        /// <summary>A plugin can do every operation, with meshes here and with meshes on the GPU.</summary>
        [CaseTheory(true)]
        [MemberData(nameof(EveryCase.Names), MemberType = typeof(EveryCase))]
        public void DoesEverything(string name)
        {
            JsonElement one = Cases.ByName.Value[name];
            string operation = one.GetProperty("name").GetString()!;
            if (operation == "move_vertices") return;
            foreach (bool onGpu in new[] { false, true })
            {
                foreach (string place in places)
                {
                    string chain = place.Replace("Async", "") + "Chain" + (place.EndsWith("Async") ? "Async" : "");
                    string key = $"{(onGpu ? chain : place)} {operation}";
                    // Operations without a mesh, or with several, have only one form.
                    if (!Calls.All.ContainsKey(key)) key = $"{place} {operation}";
                    var arguments = new Arguments(one.GetProperty("arguments"), whole.Value) { Hold = onGpu ? own => Copies.Keep(own) : null };
                    EveryCase.Compare(one.GetProperty("cpu"), () => EveryCase.ReadInside(EveryCase.Result(Calls.All[key](arguments))), 0);
                }
            }
        }

        public static IEnumerable<object[]> OnlyOnCpu() => Calls.OnlyOnCpu.Select(name => new object[] { name });

        /// <summary>Without a plugin the error is clear, and nothing else happens.</summary>
        [CaseTheory(true)]
        [MemberData(nameof(OnlyOnCpu))]
        public void WithoutAPlugin(string name)
        {
            JsonElement one = Cases.All.GetProperty("cases").EnumerateArray().First(own => own.GetProperty("name").GetString() == name);
            foreach (Gpu gpu in new[] { Graphics.Gpu, passing.Value.Gpu })
            {
                foreach (string place in places)
                {
                    var arguments = new Arguments(one.GetProperty("arguments"), gpu);
                    var error = Assert.Throws<NoGpuVersionException>(() => EveryCase.Result(Calls.All[$"{place} {name}"](arguments)));
                    Assert.Contains($"Cpu.{name.Replace("_", "")}", error.Message, StringComparison.OrdinalIgnoreCase);
                }
            }
        }

        [GpuFact]
        public void MeshesOnTheGpuWithoutAPlugin()
        {
            Gpu gpu = Graphics.Gpu;
            using Mesh ball = Ball(), small = Ball(8, 0.5);
            using GpuMesh kept = gpu.Kept.Smooth(ball);
            string Text(Action work) => Assert.Throws<GpuChainException>(work).Message;
            Assert.Contains("ToMesh", Text(() => gpu.Repair(kept)));
            Assert.Contains("ToMesh", Text(() => gpu.Kept.Repair(kept)));
            Assert.Contains("ToMesh", Text(() => gpu.Subtract(kept, small)));
            Assert.Contains("ToMesh", Text(() => gpu.Subtract(ball, kept)));
            Assert.Contains("ToMesh", Text(() => gpu.Kept.Subtract((kept, At(1)), small)));
            Assert.Contains("ToMesh", Text(() => gpu.Kept.BooleanChain(ball, new[] { new BooleanStep(BooleanOperation.Union, kept) })));
            Assert.Contains("ToMesh", Text(() => Cpu.Subtract(ball, (kept, At(1)))));
            Assert.Contains("ToMesh", Text(() => gpu.Preview(BooleanOperation.Union, kept, ball)));
            Assert.Contains("ToMesh", Text(() => gpu.ToPly(kept)));
            Assert.Contains("ToMesh", Text(() => gpu.MoveVertices(kept, ball.Positions)));
            Assert.Throws<NoGpuVersionException>(() => gpu.Remesh(kept, 0.1));
            Assert.Throws<NoGpuVersionException>(() => gpu.Read(new byte[3]));
            Assert.Throws<NoGpuVersionException>(() => gpu.Kept.Write(kept, MeshFormat.Stl));
        }

        [GpuFact]
        public async Task FilesAndMoves()
        {
            Gpu gpu = whole.Value;
            using Mesh ball = Ball();
            byte[] file = gpu.Write(ball, MeshFormat.Stl).ToArray();
            Assert.Equal(ball.Write(MeshFormat.Stl), file);
            using GpuMesh kept = gpu.Kept.Read(file);
            Assert.Equal(ball.TriangleCount, kept.TriangleCount);
            Assert.Equal(ball.TriangleCount, gpu.Read(file).TriangleCount);
            Assert.Equal(file, gpu.Write(kept, MeshFormat.Stl));
            Assert.Equal(file, gpu.Kept.Write(kept, MeshFormat.Stl).Read());
            Assert.Equal(file, gpu.Kept.Write(ball, MeshFormat.Stl).Read());
            Assert.Equal(kept.ToMesh().Write(MeshFormat.Ply), gpu.ToPly(kept));
            using GpuMesh held = Copies.Keep(ball);
            Vector3[] moved = ball.Positions.Select(p => p * 2).ToArray();
            Assert.Equal(moved, gpu.MoveVertices(held, moved).Positions);
            using GpuMesh twice = Copies.Keep(gpu.MoveVertices(ball, moved));
            Assert.Equal(moved, gpu.Kept.MoveVertices(held, twice).ToMesh().Positions);
            // Crater has these, and the plugin does not.
            Assert.Equal(moved, gpu.MoveVertices(ball, moved).Positions);
            Assert.NotEmpty(await gpu.ToPlyAsync(ball));
            // The normal method alone is not the one in the background.
            await Assert.ThrowsAsync<NoGpuVersionException>(() => gpu.ReadAsync(file));
        }

        private sealed class Named : GpuPlugin
        {
            private readonly int count;
            private readonly bool goesOn;
            public Named(int count, bool goesOn) => (this.count, this.goesOn) = (count, goesOn);
            public override Mesh Flip(Mesh mesh, FlipSettings? settings = null) => goesOn ? base.Flip(mesh, settings) : Gpu.Kept.Smooth(mesh).ToMesh();
            public override Values<uint> TriangulatePoints(ReadOnlySpan<Double2> points, TriangulatePointsSettings? settings = null) => new(new uint[count]);
        }

        [GpuFact]
        public void Several()
        {
            using var gpu = new Gpu();
            using Mesh ball = Ball();
            var first = new Named(1, false);
            Assert.Throws<InvalidOperationException>(() => first.Flip(ball));
            gpu.Use(first);
            Assert.Throws<InvalidOperationException>(() => gpu.Use(first));
            Assert.Throws<ArgumentNullException>(() => gpu.Use(null!));
            Assert.Single(gpu.TriangulatePoints(new Double2[3]));
            gpu.Use(new Named(2, true));
            Assert.Equal(2, gpu.TriangulatePoints(new Double2[3]).Length);
            // It goes on to the first one, which uses the GPU.
            Assert.Equal(gpu.Smooth(ball).Positions, gpu.Flip(ball).Positions);
            Assert.Throws<NoGpuVersionException>(() => gpu.Kept.Flip(ball));
            gpu.Dispose();
            Assert.Throws<ObjectDisposedException>(() => gpu.Flip(ball));
            Assert.Throws<ObjectDisposedException>(() => gpu.Remesh(ball, 1));
            Assert.Throws<ObjectDisposedException>(() => gpu.Use(new Named(3, true)));
        }

        [GpuFact]
        public async Task OwnMemory()
        {
            Mesh ball = Ball();
            var held = new HeldMesh(ball);
            var mesh = new GpuMesh(held);
            Assert.Same(held, mesh.Plugin);
            Assert.Equal((ball.VertexCount, ball.TriangleCount, false), (mesh.VertexCount, mesh.TriangleCount, mesh.Uploaded));
            Assert.Same(ball, mesh.ToMesh());
            Assert.Same(ball, await mesh.ToMeshAsync());
            var positions = new Vector3[ball.VertexCount];
            mesh.CopyTo(new MeshMemory { Positions = positions });
            Assert.Equal(ball.Positions, positions);
            // Crater cannot look into it, and says so.
            Assert.Contains("plugin", Assert.Throws<GpuChainException>(() => Graphics.Gpu.Smooth(mesh)).Message);
            Assert.Contains("plugin", (await Assert.ThrowsAsync<GpuChainException>(() => Graphics.Gpu.SmoothAsync(mesh))).Message);
            mesh.Dispose();
            mesh.Dispose();
            Assert.Equal(1, held.Gone);
            Assert.Throws<ObjectDisposedException>(() => mesh.ToMesh());
            await Assert.ThrowsAsync<ObjectDisposedException>(() => mesh.ToMeshAsync());
            Assert.Throws<ObjectDisposedException>(() => Graphics.Gpu.Smooth(mesh));

            var inside = new HeldResult<string>("text");
            var result = new GpuResult<string>(inside);
            Assert.Same(inside, result.Plugin);
            Assert.True(result.Uploaded);
            Assert.Equal("text", result.Read());
            Assert.Equal("text", await result.ReadAsync());
            var numbers = new byte[4];
            result.CopyTo("numbers", numbers.AsSpan());
            Assert.Equal(new byte[] { 7, 7, 7, 0 }, numbers);
            Assert.Throws<InvalidInputException>(() => result.CopyTo("numbers", new byte[2].AsSpan()));
            Assert.Throws<GpuChainException>(() => Graphics.Gpu.Kept.MoveVertices(ball, NewPositions.From(result, "numbers")));
            result.Dispose();
            result.Dispose();
            Assert.Equal(1, inside.Gone);
            Assert.Throws<ObjectDisposedException>(() => result.Read());
            await Assert.ThrowsAsync<ObjectDisposedException>(() => result.ReadAsync());

            using GpuMesh own = Graphics.Gpu.Kept.Smooth(ball);
            Assert.Null(own.Plugin);
        }

        [Fact]
        public void OwnValues()
        {
            static void Same<T>(params T[] all) where T : unmanaged
            {
                var values = new Values<T>(all);
                GC.Collect(2, GCCollectionMode.Forced, true, true);
                Assert.Equal(all, values);
                values.Dispose();
                if (all.Length > 0) Assert.Throws<ObjectDisposedException>(() => values[0]);
            }
            Same(true, false, true);
            Same<byte>(1, 2);
            Same(1, -2);
            Same(1u, 2u);
            Same(1.5f);
            Same(1.5, 2.5);
            Same(new Vector2(1, 2));
            Same(new Vector3(1, 2, 3), new Vector3(4, 5, 6));
            Same<Double2>((1, 2));
            Same<Double3>((1, 2, 3));
            Same<int>();
            Points points = new Values<Vector3>(new[] { new Vector3(1, 2, 3) });
            Assert.Equal(1, points.Count);
            Assert.Equal(new Vector3(1, 2, 3), points.Span[0]);
        }

        /// <summary>The garbage collector must not free a mesh that a plugin still reads.</summary>
        private sealed class Slow : GpuPlugin
        {
            public override Mesh Flip(Mesh mesh, FlipSettings? settings = null)
            {
                ReadOnlySpan<Vector3> positions = mesh.Positions.Span;
                mesh = null!;
                GC.Collect();
                GC.WaitForPendingFinalizers();
                var sum = Vector3.Zero;
                foreach (Vector3 one in positions) sum += one;
                return new Mesh(new[] { sum, sum + Vector3.UnitX, sum + Vector3.UnitY }, new uint[] { 0, 1, 2 });
            }
        }

        [GpuFact]
        public void SeveralThreads()
        {
            using var gpu = new Gpu();
            gpu.Use(new Slow());
            using Mesh ball = Ball();
            var want = Vector3.Zero;
            foreach (Vector3 one in ball.Positions) want += one;
            Parallel.For(0, 40, i => Assert.Equal(want, gpu.Flip(Ball()).Positions[0]));
        }
    }
}

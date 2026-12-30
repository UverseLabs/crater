using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Threading;
using System.Threading.Tasks;
using Xunit;
using static Crater.Tests.Shapes;

namespace Crater.Tests
{
    public class GpuTests
    {
        private static Gpu gpu => Graphics.Gpu;

        [GpuFact]
        public void About()
        {
            Assert.NotEmpty(gpu.Name);
            Assert.Contains(gpu.Backend, new[] { "metal", "vulkan", "dx12", "gl" });
            Assert.Contains(gpu.Kind, new[] { "discrete", "integrated", "virtual", "software", "other" });
            Assert.NotNull(gpu.Driver);
        }

        [Fact]
        public void WithoutAGpuTheErrorIsClear()
        {
            if (Graphics.IsThere) return;
            Assert.Contains("GPU", Assert.Throws<GpuUnavailableException>(() => new Gpu()).Message);
            using Mesh box = Box();
            Assert.True(Cpu.Inspect(box).Closed);
        }

        [GpuFact]
        public void IntoOwnMemory()
        {
            using Mesh mesh = Dressed();
            using GpuMesh kept = gpu.Kept.Smooth(mesh);
            using Mesh want = kept.ToMesh();
            Assert.True(kept.HasNormals && kept.HasUVs && kept.HasColors && kept.HasMaterials);
            var positions = new Vector3[kept.VertexCount + 5];
            var indices = new uint[kept.TriangleCount * 3 + 5];
            var materials = new uint[kept.TriangleCount];
            var uvs = new Vector2[kept.VertexCount];
            positions[^1] = new Vector3(-7);
            indices[^1] = 77;
            kept.CopyTo(new MeshMemory { Positions = positions, Indices = indices, Materials = materials, UVs = uvs });
            Assert.Equal(want.Positions, positions.Take(want.VertexCount));
            Assert.Equal(want.Indices, indices.Take(want.TriangleCount * 3));
            Assert.Equal(want.Materials, materials);
            Assert.Equal(want.UVs, uvs);
            Assert.Equal(new Vector3(-7), positions[^1]);
            Assert.Equal(77u, indices[^1]);
            Assert.Contains("room", Assert.Throws<InvalidInputException>(() => kept.CopyTo(new MeshMemory { Positions = new Vector3[3] })).Message);
            using Mesh ball = Ball();
            using GpuMesh bare = gpu.Kept.Smooth(ball);
            if (!bare.HasTangents) Assert.Throws<InvalidInputException>(() => bare.CopyTo(new MeshMemory { Tangents = new Vector4[bare.VertexCount] }));
            using GpuResult<Values<Vector3>> normals = gpu.Kept.VertexNormals(ball);
            var into = new Vector3[ball.VertexCount];
            normals.CopyTo(normals.Arrays[0].Name, into.AsSpan());
            Assert.Equal(normals.Read(), into);
            Assert.Throws<InvalidInputException>(() => normals.CopyTo("colour", into.AsSpan()));
            Assert.Throws<InvalidInputException>(() => normals.CopyTo(normals.Arrays[0].Name, new Vector3[2].AsSpan()));
        }

        /// <summary>Kept meshes of every kind.</summary>
        private static IEnumerable<(string Name, GpuMesh Mesh)> Everything()
        {
            Mesh ball = Ball(), small = Ball(8, 0.6), dressed = Dressed();
            using (GpuPreview preview = gpu.Preview(BooleanOperation.Subtract, ball, small))
            {
                preview.Move(At(0.8f, 0.1f, 0.2f));
                yield return ("preview", preview.Keep());
            }
            yield return ("cut", gpu.Kept.Subtract(ball, (small, At(0.7f, 0.2f, 0.1f))));
            yield return ("several", gpu.Kept.Subtract(ball, new Placed[] { (small, At(0.8f)), (small, At(-0.8f)) }));
            yield return ("dressed", gpu.Kept.Subtract(dressed, (dressed, At(0.5f, 0.1f, 0.3f))));
            yield return ("smooth", gpu.Kept.Smooth(ball));
            yield return ("uploaded", gpu.Kept.Repair(dressed).Mesh);
            yield return ("merged", gpu.Kept.Merge(new Placed[] { ball, (small, At(4)) }).Mesh);
        }

        private static uint[] Used(GpuMesh kept)
        {
            var indices = new uint[kept.TriangleCount * 3];
            kept.CopyTo(new MeshMemory { Indices = indices });
            return indices.Distinct().OrderBy(i => i).ToArray();
        }

        /// <summary>Every operation that takes a mesh from the GPU, against the same one with the copied mesh.</summary>
        [GpuFact]
        public void Chains()
        {
            var points = new Vector3[] { new(2, 0, 0), new(0, 2, 0.1f), new(0.1f, 0, 3) };
            foreach (var (name, kept) in Everything())
            {
                using Mesh whole = kept.ToMesh();
                uint[] used = Used(kept);
                Assert.Equal(whole.VertexCount, used.Length);
                T[] Own<T>(Values<T> all) where T : unmanaged => used.Select(i => all[(int)i]).ToArray();

                Near(Cpu.VertexNormals(whole), Own(gpu.VertexNormals(kept)), 2e-6f);
                Near(Cpu.VertexNormals(whole), Own(gpu.Kept.VertexNormals(kept).Read()), 2e-6f);
                Assert.Equal(Cpu.FaceNormals(whole), gpu.FaceNormals(kept));
                Assert.Equal(Cpu.FaceNormals(whole), gpu.Kept.FaceNormals(kept).Read());
                Assert.Equal(Cpu.Components(whole).Labels, gpu.Components(kept).Labels);
                Assert.Equal(Cpu.Components(whole).Labels, gpu.Kept.Components(kept).Read().Labels);
                Assert.Equal(Cpu.TriangleNeighbors(whole), gpu.TriangleNeighbors(kept));
                Assert.Equal(Cpu.TriangleNeighbors(whole), gpu.Kept.TriangleNeighbors(kept).Read());
                Assert.Equal(Cpu.Edges(whole).Length, gpu.Edges(kept).Length);
                Assert.Equal(Cpu.Edges(whole).Length, gpu.Kept.Edges(kept).Read().Length);
                Assert.Equal(Cpu.SharpEdges(whole).Length, gpu.SharpEdges(kept).Length);
                Assert.Equal(Cpu.SharpEdges(whole).Length, gpu.Kept.SharpEdges(kept).Read().Length);
                Near(gpu.Smooth(whole).Positions, gpu.Smooth(kept).Positions, 1e-5f);
                using GpuMesh next = gpu.Kept.Smooth(kept);
                Assert.False(next.Uploaded, name);
                Near(gpu.Smooth(whole).Positions, next.ToMesh().Positions, 1e-5f);
                float[] mean = gpu.Curvature(whole).Mean.ToArray(), other = Own(gpu.Curvature(kept).Mean), third = Own(gpu.Kept.Curvature(kept).Read().Mean);
                for (int i = 0; i < mean.Length; i++)
                {
                    Assert.True(mean[i].Equals(other[i]) || Math.Abs(mean[i] - other[i]) <= 1e-2 + 1e-3 * Math.Abs(mean[i]), $"{name} {i}: {mean[i]} and {other[i]}");
                    Assert.Equal(other[i], third[i]);
                }
                if (name is not ("dressed" or "uploaded" or "merged") && !kept.HasNormals)
                {
                    using var halves = gpu.Split(kept, (0.05, 0.02, 0.03), (0.3, 0.5, 1), new SplitSettings { Cap = false });
                    using var want = Cpu.Split(whole, (0.05, 0.02, 0.03), (0.3, 0.5, 1), new SplitSettings { Cap = false });
                    Assert.Equal(want.Front!.TriangleCount, halves.Front!.TriangleCount);
                    using var stay = gpu.Kept.Split(kept, (0.05, 0.02, 0.03), (0.3, 0.5, 1), new SplitSettings { Cap = false });
                    Assert.Equal(want.Back!.TriangleCount, stay.Back!.TriangleCount);
                }
                kept.Dispose();
            }
            // These two take a mesh that MoveVertices left there.
            using Mesh ball = Ball();
            using GpuMesh moved = gpu.Kept.MoveVertices(ball, ball.Positions.Select(p => p * 1.5f).ToArray());
            Vector3[] towards = points.Select(p => -p).ToArray();
            using Mesh big = moved.ToMesh();
            Near(Cpu.ClosestPoints(big, points).Points, gpu.ClosestPoints(moved, points).Points, 1e-5f);
            Near(Cpu.ClosestPoints(big, points).Points, gpu.Kept.ClosestPoints(moved, points).Read().Points, 1e-5f);
            Near(Cpu.Raycast(big, points, towards).Points, gpu.Raycast(moved, points, towards).Points, 1e-5f);
            Near(Cpu.Raycast(big, points, towards).Points, gpu.Kept.Raycast(moved, points, towards).Read().Points, 1e-5f);
        }

        [GpuFact]
        public void WhatCannotGoOnSaysSo()
        {
            using Mesh ball = Ball();
            using GpuMesh kept = gpu.Kept.Smooth(ball);
            string Text(Action work) => Assert.Throws<GpuChainException>(work).Message;
            Assert.Contains("ToMesh", Text(() => gpu.Split(kept, (0, 0, 0.1), (0, 0, 1))));
            Assert.Contains("ToMesh", Text(() => gpu.Curvature(kept, new CurvatureSettings { Details = true })));
            Assert.Contains("ToMesh", Text(() => gpu.Smooth(kept, new SmoothSettings { Reject = Defects.Open })));
            Assert.Contains("MoveVertices", Text(() => gpu.ClosestPoints(kept, new Vector3[1])));
            Assert.Contains("ToMesh", Text(() => Details.Collect(() => gpu.Smooth(kept))));
            using var other = new Gpu();
            Assert.Contains("another", Assert.ThrowsAny<CraterException>(() => other.Smooth(kept)).Message);
            using GpuMesh first = gpu.Kept.MoveVertices(ball, kept), second = gpu.Kept.MoveVertices(first, kept);
            Assert.Contains("newest", Assert.ThrowsAny<CraterException>(() => gpu.ClosestPoints(first, new Vector3[1])).Message);
            Assert.Equal(1, gpu.ClosestPoints(second, new Vector3[1]).Points.Length);
        }

        [GpuFact]
        public async Task MovesOnTheGpu()
        {
            using Mesh ball = Ball();
            using GpuMesh smooth = gpu.Kept.Smooth(ball);
            using GpuResult<Values<Vector3>> normals = gpu.Kept.VertexNormals(ball);
            GpuMesh current = gpu.Kept.MoveVertices(ball, smooth);
            Near(smooth.ToMesh().Positions, current.ToMesh().Positions, 0);
            current = gpu.Kept.MoveVertices(current, NewPositions.From(normals, normals.Arrays[0].Name));
            Near(normals.Read(), current.ToMesh().Positions, 0);
            current = await gpu.Kept.MoveVerticesAsync(current, ball.Positions);
            Near(ball.Positions, current.ToMesh().Positions, 0);
            using Mesh back = gpu.MoveVertices(ball, normals.Read());
            using Mesh later = await gpu.MoveVerticesAsync(ball, normals.Read());
            Near(normals.Read(), back.Positions, 0);
            Near(normals.Read(), later.Positions, 0);
        }

        [GpuFact]
        public async Task Previews()
        {
            foreach (var operation in new[] { BooleanOperation.Subtract, BooleanOperation.Union, BooleanOperation.Intersect })
            {
                foreach (bool dressed in new[] { false, true })
                {
                    using Mesh a = dressed ? Dressed() : Ball(), b = dressed ? Dressed(5) : Ball(8, 0.6);
                    using GpuPreview preview = gpu.Preview(operation, a, b);
                    Assert.Contains("Move", Assert.ThrowsAny<CraterException>(() => preview.ToMesh()).Message, StringComparison.OrdinalIgnoreCase);
                    foreach (Matrix4x4 place in new[] { At(0.6f), Matrix4x4.CreateRotationY(1) * At(0.7f, 0.1f), Matrix4x4.CreateScale(-1, 1, 1) * At(0.5f) })
                    {
                        preview.Move(place);
                        Assert.Equal(dressed, preview.HasMaterials);
                        using Mesh want = operation switch
                        {
                            BooleanOperation.Subtract => Cpu.Subtract(a, (b, place)),
                            BooleanOperation.Union => Cpu.Union(a, (b, place)),
                            _ => Cpu.Intersect(a, (b, place)),
                        };
                        using Mesh got = preview.ToMesh(), kept = preview.Keep().ToMesh(), later = await preview.ToMeshAsync();
                        foreach (Mesh one in new[] { got, kept, later })
                        {
                            Assert.Equal(want.TriangleCount, one.TriangleCount);
                            SameSolid(want, one, 1e-4);
                        }
                        Assert.Equal(want.Operands!.Count(i => i == 1), got.Operands!.Count(i => i == 1));
                        var positions = new Vector3[preview.VertexCount];
                        var indices = new uint[preview.TriangleCount * 3];
                        preview.CopyTo(new MeshMemory { Positions = positions, Indices = indices });
                        using var own = new Mesh(positions, indices);
                        SameSolid(want, own, 1e-4);
                        await preview.MoveAsync(place);
                        Assert.Equal(want.TriangleCount, preview.TriangleCount);
                    }
                    preview.Move(At(9));
                    if (operation == BooleanOperation.Intersect) Assert.Equal(0, preview.TriangleCount);
                }
            }
            using Mesh open = OneTriangle, box = Box();
            Assert.Throws<OpenMeshException>(() => gpu.Preview(BooleanOperation.Union, box, open));
            using GpuPreview made = await gpu.PreviewAsync(BooleanOperation.Union, box, box);
            made.Dispose();
            Assert.Throws<ObjectDisposedException>(() => made.Move(Matrix4x4.Identity));
        }

        [GpuFact]
        public async Task Together()
        {
            Mesh[] meshes = { Ball(), Box(), Dressed(), Ball(5), Cpu.Torus() };
            Vector3[] points = { new(2, 0, 0), new(0.1f, 0.2f, 0) }, towards = { new(-1, 0, 0), new(1, 1, 1) };
            var seeds = new[] { 0 };
            using GpuMany many = gpu.Many();
            var checks = new List<Action>();
            void Add<T>(Pending<T> pending, T want, Action<T, T> same) => checks.Add(() => same(want, pending.Result));
            void Same<T>(Values<T> a, Values<T> b) where T : unmanaged => Assert.Equal(a.ToArray(), b.ToArray());
            void Fill()
            {
                foreach (Mesh mesh in meshes)
                {
                    Add(many.Smooth(mesh), gpu.Smooth(mesh), (a, b) => Near(a.Positions, b.Positions, 1e-6f));
                    Add(many.VertexNormals(mesh), gpu.VertexNormals(mesh), Same);
                    Add(many.FaceNormals(mesh), gpu.FaceNormals(mesh), Same);
                    Add(many.Components(mesh), gpu.Components(mesh), (a, b) => Same(a.Labels, b.Labels));
                    Add(many.Curvature(mesh), gpu.Curvature(mesh), (a, b) => Same(a.Mean, b.Mean));
                    Add(many.Segment(mesh), gpu.Segment(mesh), (a, b) => Same(a.Labels, b.Labels));
                    Add(many.SharpEdges(mesh), gpu.SharpEdges(mesh), Same);
                    Add(many.GeodesicDistances(mesh, seeds), gpu.GeodesicDistances(mesh, seeds), Same);
                    Add(many.SampleSurface(mesh, 50), gpu.SampleSurface(mesh, 50), (a, b) => Same(a.Points, b.Points));
                    Add(many.SignedDistances(mesh, points), gpu.SignedDistances(mesh, points), Same);
                    Add(many.Raycast(mesh, points, towards), gpu.Raycast(mesh, points, towards), (a, b) => Same(a.Triangles, b.Triangles));
                    Add(many.ClosestPoints(mesh, points), gpu.ClosestPoints(mesh, points), (a, b) => Same(a.Points, b.Points));
                    Add(many.Contains(mesh, points), gpu.Contains(mesh, points), Same);
                    checks.Add(Kept(many.Kept.Smooth(mesh), own => Near(gpu.Smooth(mesh).Positions, own.ToMesh().Positions, 1e-6f)));
                    checks.Add(Kept(many.Kept.FaceNormals(mesh), own => Same(gpu.FaceNormals(mesh), own.Read())));
                    checks.Add(Kept(many.Kept.Components(mesh), own => Same(gpu.Components(mesh).Labels, own.Read().Labels)));
                }
            }
            static Action Kept<T>(Pending<T> pending, Action<T> check) => () => check(pending.Result);
            Fill();
            Assert.Throws<InvalidOperationException>(checks[0]);
            many.Run();
            Assert.Equal(16 * meshes.Length, checks.Count);
            checks.ForEach(check => check());
            // The same object goes on.
            checks.Clear();
            Fill();
            await many.RunAsync();
            checks.ForEach(check => check());
            many.Run();
            using Mesh open = OneTriangle;
            many.VertexNormals(open, new VertexNormalsSettings { Reject = Defects.Open });
            Assert.Contains("open edges", Assert.Throws<CraterException>(many.Run).Message);
            var many300 = Enumerable.Range(0, 300).Select(i => many.FaceNormals(Cpu.Box(1 + i, 1, 1))).ToArray();
            many.Run();
            Assert.All(many300, one => Assert.Equal(12, one.Result.Length));
        }

        [GpuFact]
        public void DetailsOfMany()
        {
            Mesh[] meshes = { Ball(), Box(), Dressed() };
            var parts = new List<Pending<TriangleLabels>>();
            var kept = new List<Pending<GpuMesh>>();
            var calls = Details.Collect(() =>
            {
                using GpuMany many = gpu.Many();
                foreach (Mesh mesh in meshes)
                {
                    parts.Add(many.Components(mesh));
                    kept.Add(many.Kept.Smooth(mesh));
                }
                Action later = () => many.RunAsync();
                Assert.Throws<InvalidOperationException>(later);
                many.Run();
            });
            Assert.Equal(new[] { "components", "components", "components", "smooth", "smooth", "smooth" }, calls.Select(own => own.Operation));
            Assert.All(parts, own => Assert.Equal(1, own.Result.Count));
            for (int i = 0; i < meshes.Length; i++)
            {
                var alone = Assert.Single(Details.Collect(() => gpu.Smooth(meshes[i])));
                Assert.Equal(alone.Source.Triangles, calls[3 + i].Source.Triangles);
                Assert.Equal(alone.Reports.Select(own => own.Report.Type), calls[3 + i].Reports.Select(own => own.Report.Type));
                Near(gpu.Smooth(meshes[i]).Positions, kept[i].Result.ToMesh().Positions, 1e-6f);
            }
        }

        [GpuFact]
        public void Disposed()
        {
            using Mesh box = Box();
            GpuMesh kept = gpu.Kept.Smooth(box);
            kept.Dispose();
            kept.Dispose();
            Assert.Throws<ObjectDisposedException>(() => kept.ToMesh());
            Assert.Throws<ObjectDisposedException>(() => gpu.Smooth(kept));
            var own = new Gpu();
            GpuMesh still = own.Kept.Smooth(box);
            GpuPreview preview = own.Preview(BooleanOperation.Union, box, box);
            GpuResult<Values<Vector3>> normals = own.Kept.VertexNormals(box);
            own.Dispose();
            own.Dispose();
            foreach (Action use in new Action[] { () => own.Smooth(box), () => still.ToMesh(), () => preview.Move(Matrix4x4.Identity), () => normals.Read() })
            {
                Assert.Throws<ObjectDisposedException>(use);
            }
            still.Dispose();
        }

        private static unsafe void Lose(Gpu own)
        {
            using var call = new Call();
            Call.Check(Native.crater_test_lose(call.Use(own)));
        }

        [GpuFact]
        public async Task Lost()
        {
            using Mesh ball = Ball(), box = Box();
            using var own = new Gpu();
            using GpuMesh kept = own.Kept.Smooth(ball);
            using GpuPreview preview = own.Preview(BooleanOperation.Union, ball, box);
            preview.Move(At(0.5f));
            using GpuResult<Values<Vector3>> normals = own.Kept.VertexNormals(ball);
            Lose(own);
            foreach (Action use in new Action[]
            {
                () => own.Smooth(box), () => own.Simplify(ball, new SimplifySettings { Ratio = 0.5 }), () => own.Subtract(ball, box),
                () => own.Repair(ball), () => own.Inspect(ball), () => own.Kept.Subtract(ball, box), () => own.Smooth(kept),
                () => kept.ToMesh(), () => preview.Move(At(0.1f)), () => preview.Keep(), () => normals.Read(),
                () => { using GpuMany many = own.Many(); many.Smooth(ball); many.Run(); },
            })
            {
                Assert.Contains("new Gpu", Assert.Throws<GpuLostException>(use).Message);
            }
            await Assert.ThrowsAsync<GpuLostException>(() => own.SmoothAsync(ball));
            using var other = new Gpu();
            other.Smooth(ball).Dispose();
        }

        [GpuFact]
        public unsafe void TooLarge()
        {
            using (var call = new Call())
            {
                Assert.Contains("memory", Assert.Throws<GpuMemoryException>(() => Call.Check(Native.crater_test_allocate(call.Use(gpu), 1UL << 50))).Message);
            }
            using Mesh ball = Ball();
            Near(Cpu.Smooth(ball).Positions, gpu.Smooth(ball).Positions, 1e-5f);
        }

        internal static unsafe long Buffers(Gpu own)
        {
            for (int i = 0; i < 2; i++)
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
            }
            long count;
            using var call = new Call();
            Call.Check(Native.crater_test_buffers(call.Use(own), &count));
            return count;
        }

        [GpuFact]
        public void LongLoopsDoNotLeak()
        {
            using var own = new Gpu();
            using Mesh ball = Ball();
            using GpuPreview preview = own.Preview(BooleanOperation.Subtract, ball, Ball(8, 0.7));
            var positions = new Vector3[9000];
            void Step(int i)
            {
                using Mesh small = Ball(6, 0.5 + i % 7 / 20.0);
                own.Subtract(ball, (small, At(0.6f))).Dispose();
                // Some of these wait for the garbage collector.
                GpuMesh kept = own.Kept.Subtract(ball, (small, At(0.6f)));
                own.Kept.VertexNormals(kept);
                own.Kept.Smooth(kept).Dispose();
                own.Kept.Simplify(small, new SimplifySettings { Ratio = 0.5 });
                own.Kept.Repair(small).Dispose();
                own.Inspect(small);
                Assert.Throws<OpenMeshException>(() => own.Kept.Subtract(ball, OneTriangle));
                preview.Move(At(0.5f + i % 9 / 30f));
                preview.CopyTo(new MeshMemory { Positions = positions });
                preview.Keep();
            }
            for (int i = 0; i < 60; i++) Step(i);
            // The engine remembers a number of recent meshes, so this is full now.
            long before = Buffers(own);
            for (int i = 60; i < 160; i++) Step(i);
            long after = Buffers(own);
            Assert.True(after <= before + 5, $"{before} buffers became {after}");
            own.Smooth(ball).Dispose();
            after = Buffers(own);
            own.Release(ball);
            Assert.True(Buffers(own) < after, "Release did nothing");
        }

        [GpuFact]
        public void Threads()
        {
            using Mesh ball = Ball(), small = Ball(8, 0.6), smooth = Cpu.Smooth(ball);
            Matrix4x4[] places = Enumerable.Range(0, 8).Select(i => At(0.5f + i / 20f, 0.05f)).ToArray();
            Mesh[] want = places.Select(place => Cpu.Subtract(ball, (small, place))).ToArray();
            using GpuPreview preview = gpu.Preview(BooleanOperation.Subtract, ball, small);
            var threads = new List<Thread>();
            Exception? wrong = null;
            for (int t = 0; t < 8; t++)
            {
                int i = t;
                threads.Add(new Thread(() =>
                {
                    try
                    {
                        for (int n = 0; n < 6; n++)
                        {
                            using Mesh cut = gpu.Subtract(ball, (small, places[i]));
                            SameSolid(want[i], cut);
                            using GpuMesh kept = gpu.Kept.Smooth(ball);
                            Near(smooth.Positions, kept.ToMesh().Positions, 1e-5f);
                            preview.Move(places[i]);
                            preview.ToMesh().Dispose();
                            using GpuMany many = gpu.Many();
                            Pending<TriangleLabels> parts = many.Components(ball);
                            many.Run();
                            Assert.Equal(1, parts.Result.Count);
                        }
                    }
                    catch (Exception error)
                    {
                        wrong = error;
                    }
                }));
            }
            threads.ForEach(thread => thread.Start());
            Assert.All(threads, thread => Assert.True(thread.Join(60000), "stuck"));
            Assert.Null(wrong);
        }
    }
}

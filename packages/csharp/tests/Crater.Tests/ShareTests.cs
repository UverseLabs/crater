using System;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Xunit;
using static Crater.Tests.Shapes;

namespace Crater.Tests
{
    public class ShareTests
    {
        private static Gpu gpu => Neighbour.Gpu.Value;

        /// <summary>The mesh somewhere else, and only on the GPU.</summary>
        private static GpuMesh Shifted(Mesh mesh, float x) =>
            gpu.Kept.MoveVertices(mesh, mesh.Positions.ToArray().Select(p => p + new Vector3(x, 0, 0)).ToArray());

        /// <summary>A usual vertex of a game engine.</summary>
        [StructLayout(LayoutKind.Sequential)]
        private struct Vertex
        {
            public Vector3 Position, Normal;
            public uint Color;
            public Vector2 UV;
            public float Own;
        }

        private static GpuBuffers Layout(IntPtr vertices, IntPtr indices, GpuFormat format, int first = 0) => new()
        {
            Positions = new(vertices, first * 40, 40),
            Normals = new(vertices, first * 40 + 12, 40),
            Colors = new(vertices, first * 40 + 24, 40, GpuFormat.UNorm8),
            UVs = new(vertices, first * 40 + 28, 40),
            Indices = new(indices, 8, 0, format),
        };

        [ShareFact]
        public void IntoVerticesOfAnEngine()
        {
            Neighbour other = Neighbour.Own.Value!;
            using Mesh dressed = Dressed();
            using GpuMesh kept = gpu.Kept.Smooth(dressed);
            using Mesh want = kept.ToMesh();
            IntPtr vertices = other.Buffer(40 * (want.VertexCount + 2));
            foreach (GpuFormat format in new[] { GpuFormat.Default, GpuFormat.UInt16 })
            {
                Span<Vertex> all = other.Look<Vertex>(vertices, want.VertexCount + 2);
                all.Fill(new Vertex { Own = 5, UV = new(9) });
                int size = format == GpuFormat.UInt16 ? 2 : 4, corners = want.TriangleCount * 3;
                IntPtr indices = other.Buffer(8 + corners * 4 + 8);
                other.Look<byte>(indices, corners * 4 + 16).Fill(0xee);
                kept.CopyTo(Layout(vertices, indices, format, 1));
                Assert.Equal((new Vector3(0), 9f), (all[0].Position, all[0].UV.X));
                Assert.Equal((new Vector3(0), 9f), (all[^1].Position, all[^1].UV.X));
                for (int i = 0; i < want.VertexCount; i++)
                {
                    Vertex own = all[i + 1];
                    Assert.Equal((want.Positions[i], want.Normals![i], want.UVs![i], 5f), (own.Position, own.Normal, own.UV, own.Own));
                    Vector4 color = want.Colors![i];
                    Assert.InRange(Math.Abs((own.Color & 255) / 255f - Math.Clamp(color.X, 0, 1)), 0, 0.003f);
                    Assert.InRange(Math.Abs((own.Color >> 24) / 255f - Math.Clamp(color.W, 0, 1)), 0, 0.003f);
                }
                uint[] found = size == 4 ? other.Look<uint>(indices, corners, 8).ToArray() : other.Look<ushort>(indices, corners, 8).ToArray().Select(i => (uint)i).ToArray();
                Assert.Equal(want.Indices, found);
                Assert.Equal(0xee, other.Look<byte>(indices, 8 + corners * size + 1)[^1]);
                Assert.Equal(0xee, other.Look<byte>(indices, 8)[7]);

                // And back again, to go on with it.
                using GpuMesh back = gpu.Kept.FromBuffers(Layout(vertices, indices, format, 1), want.VertexCount, want.TriangleCount);
                using Mesh again = back.ToMesh();
                Assert.Equal(want.Positions, again.Positions);
                Assert.Equal(want.Normals, again.Normals);
                Assert.Equal(want.UVs, again.UVs);
                Assert.Equal(want.Indices, again.Indices);
                Assert.False(back.Uploaded);
                using Mesh one = gpu.Smooth(kept), two = gpu.Smooth(back);
                Assert.Equal(one.Positions, two.Positions);
                other.Free(indices);
            }
            other.Free(vertices);
        }

        [ShareFact]
        public void OddNumbersOfShorts()
        {
            Neighbour other = Neighbour.Own.Value!;
            using var one = new Mesh(new[] { Vector3.Zero, Vector3.UnitX, Vector3.UnitY }, new uint[] { 0, 1, 2 });
            using GpuMesh kept = Shifted(one, 1);
            IntPtr indices = other.Buffer(8);
            other.Look<ushort>(indices, 4).Fill(77);
            kept.CopyTo(new GpuBuffers { Indices = new(indices, 0, 0, GpuFormat.UInt16) });
            Assert.Equal(new ushort[] { 0, 1, 2, 77 }, other.Look<ushort>(indices, 4).ToArray());
            other.Free(indices);
        }

        [ShareFact]
        public void Previews()
        {
            Neighbour other = Neighbour.Own.Value!;
            using Mesh ball = Ball(), small = Ball(8, 0.6);
            using GpuPreview preview = gpu.Preview(BooleanOperation.Subtract, ball, small);
            IntPtr positions = other.Buffer(1 << 20), indices = other.Buffer(1 << 20);
            for (int i = 0; i < 5; i++)
            {
                preview.Move(At(0.6f + i * 0.1f));
                preview.CopyTo(new GpuBuffers { Positions = new(positions), Indices = new(indices) });
                var want = new Vector3[preview.VertexCount];
                var corners = new uint[preview.TriangleCount * 3];
                preview.CopyTo(new MeshMemory { Positions = want, Indices = corners });
                Assert.Equal(want, other.Look<Vector3>(positions, want.Length).ToArray());
                Assert.Equal(corners, other.Look<uint>(indices, corners.Length).ToArray());
            }
            other.Free(positions);
            other.Free(indices);
        }

        [ShareFact]
        public void EventsPutBothInOrder()
        {
            Neighbour other = Neighbour.Own.Value!;
            using Mesh ball = Ball();
            IntPtr e = other.Event(), done = other.Event(), positions = other.Buffer(ball.VertexCount * 12), indices = other.Buffer(ball.TriangleCount * 12), result = other.Buffer(ball.VertexCount * 12);
            ball.Indices.CopyTo(other.Look<uint>(indices, ball.TriangleCount * 3));
            // The engine has not written the positions yet, and nobody waits for it.
            using GpuMesh later = gpu.Kept.FromBuffers(new GpuBuffers { Positions = new(positions), Indices = new(indices) }, ball.VertexCount, ball.TriangleCount, new GpuEvent(e, 1));
            later.CopyTo(new GpuBuffers { Positions = new(result) }, null, new GpuEvent(done, 1));
            Thread.Sleep(50);
            Assert.Equal(0ul, other.Value(done));
            ball.Positions.CopyTo(other.Look<Vector3>(positions, ball.VertexCount));
            other.Signal(e, 1);
            Assert.True(SpinWait.SpinUntil(() => other.Value(done) == 1, 5000));
            Assert.Equal(ball.Positions, other.Look<Vector3>(result, ball.VertexCount).ToArray());
            // Crater waits until the engine no longer reads the buffer.
            using GpuMesh moved = Shifted(ball, 3);
            moved.CopyTo(new GpuBuffers { Positions = new(result) }, new GpuEvent(e, 2), new GpuEvent(done, 2));
            Thread.Sleep(50);
            Assert.Equal(ball.Positions, other.Look<Vector3>(result, ball.VertexCount).ToArray());
            other.Signal(e, 2);
            Assert.True(SpinWait.SpinUntil(() => other.Value(done) == 2, 5000));
            using Mesh want = moved.ToMesh();
            Assert.Equal(want.Positions, other.Look<Vector3>(result, ball.VertexCount).ToArray());
            foreach (IntPtr own in new[] { e, done, positions, indices, result }) other.Free(own);
        }

        [ShareFact]
        public void ArraysOfResults()
        {
            Neighbour other = Neighbour.Own.Value!;
            using Mesh ball = Ball();
            using GpuResult<Values<Vector3>> normals = gpu.Kept.VertexNormals(ball);
            IntPtr buffer = other.Buffer(ball.VertexCount * 12 + 4);
            normals.CopyTo(normals.Arrays[0].Name, buffer, 4);
            Assert.Equal(normals.Read(), other.Look<Vector3>(buffer, ball.VertexCount, 4).ToArray());
            Assert.Throws<InvalidInputException>(() => normals.CopyTo("colour", buffer));
            Assert.Contains("too small", Assert.Throws<InvalidInputException>(() => normals.CopyTo(normals.Arrays[0].Name, buffer, 1024)).Message);
            other.Free(buffer);
        }

        [ShareFact]
        public void WrongLayouts()
        {
            Neighbour other = Neighbour.Own.Value!;
            using Mesh ball = Ball();
            using GpuMesh kept = Shifted(ball, 1);
            IntPtr b = other.Buffer(ball.VertexCount * 40), tiny = other.Buffer(16);
            string Text(GpuBuffers to) => Assert.Throws<InvalidInputException>(() => kept.CopyTo(to)).Message;
            Assert.Contains("too small", Text(new() { Positions = new(tiny) }));
            Assert.Contains("offset", Text(new() { Positions = new(b, 2) }));
            Assert.Contains("stride", Text(new() { Positions = new(b, 0, 8) }));
            Assert.Contains("stride", Text(new() { Positions = new(b, 0, 14) }));
            Assert.Contains("stride", Text(new() { Indices = new(b, 0, 4, GpuFormat.UInt16) }));
            Assert.Contains("16 bits", Text(new() { Positions = new(b, 0, 0, GpuFormat.UInt16) }));
            Assert.Contains("8 bits", Text(new() { Normals = new(b, 0, 0, GpuFormat.UNorm8) }));
            Assert.Contains("no uvs", Text(new() { UVs = new(b) }));
            Assert.Contains("format", Text(new() { Positions = new(b, 0, 0, (GpuFormat)9) }));
            Assert.Throws<ArgumentOutOfRangeException>(() => new GpuRows(b, -4));
            Assert.Throws<InvalidInputException>(() => gpu.Kept.FromBuffers(new GpuBuffers { Positions = new(b) }, 3, 1));
            Assert.Throws<InvalidInputException>(() => gpu.Kept.FromBuffers(new GpuBuffers { Positions = new(tiny), Indices = new(b) }, 300, 1));
            Assert.Throws<InvalidInputException>(() => kept.CopyTo(new GpuBuffers { Positions = new(b) }, new GpuEvent(IntPtr.Zero, 1)));
            using Mesh large = Cpu.Sphere(1, 400, 200);
            using GpuMesh many = Shifted(large, 1);
            IntPtr space = other.Buffer(large.TriangleCount * 12);
            Assert.Contains("65536", (large.VertexCount > 65536 ? Assert.Throws<InvalidInputException>(() => many.CopyTo(new GpuBuffers { Indices = new(space, 0, 0, GpuFormat.UInt16) })).Message + " 65536" : ""));
            // Nothing is broken after that.
            kept.CopyTo(new GpuBuffers { Positions = new(b) });
            Assert.Equal(kept.ToMesh().Positions, other.Look<Vector3>(b, ball.VertexCount).ToArray());
            foreach (IntPtr own in new[] { b, tiny, space }) other.Free(own);
        }

        [ShareFact]
        public void SeveralThreads()
        {
            Neighbour other = Neighbour.Own.Value!;
            using Mesh ball = Ball();
            Parallel.For(0, 64, i =>
            {
                using GpuMesh kept = Shifted(ball, i);
                IntPtr to = other.Buffer(ball.VertexCount * 12), e = other.Event();
                kept.CopyTo(new GpuBuffers { Positions = new(to) }, null, new GpuEvent(e, 3));
                kept.Dispose();
                Assert.True(SpinWait.SpinUntil(() => other.Value(e) == 3, 10000));
                Vector3[] found = other.Look<Vector3>(to, ball.VertexCount).ToArray();
                for (int v = 0; v < found.Length; v++) Assert.InRange(Vector3.Distance(found[v], ball.Positions[v] + new Vector3(i, 0, 0)), 0, 1e-4f);
                other.Free(to);
                other.Free(e);
            });
        }

        [ShareFact]
        public void MemoryOfTheGpu()
        {
            Neighbour other = Neighbour.Own.Value!;
            using Mesh ball = Ball();
            using GpuMesh kept = Shifted(ball, 1);
            IntPtr vertices = other.Hidden(ball.VertexCount * 32), indices = other.Hidden(ball.TriangleCount * 12), e = other.Event();
            var buffers = new GpuBuffers { Positions = new(vertices, 8, 32), Indices = new(indices) };
            kept.CopyTo(buffers, null, new GpuEvent(e, 1));
            using GpuMesh back = gpu.Kept.FromBuffers(buffers, ball.VertexCount, ball.TriangleCount, new GpuEvent(e, 1));
            using Mesh want = kept.ToMesh(), got = back.ToMesh();
            Assert.Equal(want.Positions, got.Positions);
            Assert.Equal(want.Indices, got.Indices);
            other.Free(vertices);
            other.Free(indices);
        }

        [ShareFact]
        public void LongLoopsDoNotLeak()
        {
            Neighbour other = Neighbour.Own.Value!;
            using Mesh ball = Ball();
            using GpuMesh kept = Shifted(ball, 1);
            IntPtr to = other.Buffer(1 << 20), indices = other.Buffer(1 << 20), e = other.Event();
            ulong now = 0;
            void Step()
            {
                now++;
                kept.CopyTo(new GpuBuffers { Positions = new(to, 0, 16), Indices = new(indices) }, null, new GpuEvent(e, now));
                using GpuMesh back = gpu.Kept.FromBuffers(new GpuBuffers { Positions = new(to, 0, 16), Indices = new(indices) }, ball.VertexCount, ball.TriangleCount, new GpuEvent(e, now));
                Assert.Throws<InvalidInputException>(() => kept.CopyTo(new GpuBuffers { Positions = new(to, 1 << 20) }));
            }
            for (int i = 0; i < 30; i++) Step();
            kept.ToMesh().Dispose();
            long before = GpuTests.Buffers(gpu);
            for (int i = 0; i < 200; i++) Step();
            kept.ToMesh().Dispose();
            long after = GpuTests.Buffers(gpu);
            // Other tests can use the same GPU now. A leak would be 200 or more.
            Assert.True(after <= before + 100, $"{before} buffers became {after}");
            other.Free(to);
            other.Free(indices);
        }

        [ShareFact]
        public void WrongDevices()
        {
            GpuDevice own = Neighbour.Own.Value!.Device;
            Assert.Contains("null", Assert.Throws<GpuUnavailableException>(() => new Gpu(new GpuDevice(own.System, IntPtr.Zero))).Message);
            GpuSystem wrong = own.System == GpuSystem.Metal ? GpuSystem.DirectX12 : GpuSystem.Metal;
            Assert.Throws<GpuUnavailableException>(() => new Gpu(new GpuDevice(wrong, own.Handle)));
            Assert.Throws<InvalidInputException>(() => new Gpu(new GpuDevice((GpuSystem)7, own.Handle)));
            Assert.Throws<InvalidInputException>(() => GpuDevice.CreateVulkan(default, out _));
        }
    }
}

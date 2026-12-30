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
    [CollectionDefinition("alone", DisableParallelization = true)]
    public class Alone { }

    /// <summary>They measure the whole process, so no other test runs next to them.</summary>
    [Collection("alone")]
    public class MemoryTests
    {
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
    }
}

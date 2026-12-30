// The same work as crates/crater-c/examples/plain.rs, from C#.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using Crater;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Gpu? gpu = null;
try { gpu = new Gpu(); } catch (GpuUnavailableException) { }

foreach (var (segments, rings) in new[] { (6, 3), (64, 32), (320, 160), (1000, 500) })
{
    using Mesh round = Cpu.Sphere(1, segments, rings);
    using var ball = new Mesh(round.Positions, round.Indices);
    using Mesh box = Cpu.Box(1.2, 1.2, 1.2);
    using var cube = new Mesh(box.Positions, box.Indices);
    using Values<byte> bytes = ball.Write(MeshFormat.Ply);
    byte[] file = bytes.ToArray();
    Time("write", () => ball.Write(MeshFormat.Ply));
    Time("read", () => Mesh.Read(file));
    // It moves every time, because the engine remembers the last result.
    int step = 0;
    (Mesh, Matrix4x4) Moved() => (cube, Matrix4x4.CreateTranslation(0.1f + (step = (step + 1) % 1000) * 1e-4f, 0, 0));
    Time("subtract", () => Cpu.Subtract(ball, Moved()));
    if (gpu != null) Time("gpu-subtract", () => gpu.Subtract(ball, Moved()));
    Time("repair", () => Cpu.Repair(ball, new RepairSettings { Holes = Holes.None }));
    Time("simplify", () => Cpu.Simplify(ball, new SimplifySettings { Ratio = 0.5 }));
    Time("inspect", () => { Cpu.Inspect(ball); return null; });

    void Time(string name, Func<IDisposable?> work)
    {
        work()?.Dispose();
        var times = new List<double>();
        var all = Stopwatch.StartNew();
        while (times.Count < 10 || all.ElapsedMilliseconds < 1500)
        {
            long start = Stopwatch.GetTimestamp();
            work()?.Dispose();
            times.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
        }
        times.Sort();
        Console.WriteLine($"{name} {ball.TriangleCount} {times[times.Count / 2]:F5}");
    }
}

// A cutter that moves through a mesh, as in a live preview.
//
//   dotnet run [columns of the ball, default 1000]
using System.Diagnostics;
using System.Numerics;
using Crater;

int columns = args.Length > 0 ? int.Parse(args[0]) : 1000;
using Mesh ball = Cpu.Sphere(segments: columns, rings: columns / 2);
using Mesh drill = Cpu.Cylinder(radius: 0.4, height: 3, segments: 64);
using var gpu = new Gpu();
using GpuPreview preview = gpu.Preview(BooleanOperation.Subtract, ball, drill);
Console.WriteLine($"{gpu}: {ball.TriangleCount} triangles");
preview.Move(Matrix4x4.Identity);

// Reused for every frame, with room for more than the first cut has.
var positions = new Vector3[preview.VertexCount * 2];
var indices = new uint[preview.TriangleCount * 6];

var times = new List<double>();
for (int frame = 0; frame < 100; frame++)
{
    var clock = Stopwatch.StartNew();
    preview.Move(Matrix4x4.CreateTranslation(frame * 0.005f, 0, 0));
    preview.CopyTo(new MeshMemory { Positions = positions, Indices = indices });
    times.Add(clock.Elapsed.TotalMilliseconds);
    // Draw preview.VertexCount positions and 3 * preview.TriangleCount indices here.
}
times.Sort();
Console.WriteLine($"{times[50]:0.0} ms for each frame, {preview.TriangleCount} triangles in the last one");

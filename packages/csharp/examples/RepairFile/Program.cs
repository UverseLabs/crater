// Closes the holes of a model and saves it.
//
//   dotnet run broken.stl fixed.stl
using Crater;

if (args.Length != 2)
{
    Console.Error.WriteLine("dotnet run broken.stl fixed.stl");
    return 1;
}

using Mesh mesh = Mesh.Read(args[0]);
using var result = Cpu.Repair(mesh);
Console.WriteLine($"{mesh.TriangleCount} triangles, {result.HolesFilled} holes filled");
Console.WriteLine(result.Closed ? "The model is closed." : "The model still has open edges.");
result.Mesh.Write(args[1]);
return 0;

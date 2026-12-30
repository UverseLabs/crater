using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using Xunit;

namespace Crater.Tests
{
    /// <summary>Only runs with the file of `cases.py`.</summary>
    public sealed class CaseTheoryAttribute : TheoryAttribute
    {
        public CaseTheoryAttribute(bool onGpu = false)
        {
            if (Cases.Path is null) Skip = "needs CRATER_CASES, the file of cases.py";
            else if (onGpu && !Graphics.IsThere) Skip = "needs a GPU";
        }
    }

    /// <summary>One GPU for all tests.</summary>
    internal static class Graphics
    {
        private static readonly Lazy<Gpu?> own = new(() =>
        {
            // Everything on the graphics device of another program.
            if (Environment.GetEnvironmentVariable("CRATER_SHARED") == "1") return Neighbour.Gpu.Value;
            if (Environment.GetEnvironmentVariable("CRATER_NEEDS_GPU") == "1") return new Gpu();
            try { return new Gpu(); }
            catch (GpuUnavailableException) { return null; }
        });
        private static readonly Lazy<bool> can = new(() =>
        {
            try { using var gpu = new Gpu(); return true; }
            catch (GpuUnavailableException) { return false; }
        });
        /// <summary>Whether there is a GPU at all, without <see cref="Gpu"/>.</summary>
        public static bool CanStart => can.Value;
        public static bool IsThere => own.Value != null;
        public static Gpu Gpu => own.Value!;
    }

    /// <summary>Every operation with every setting, against the results of Python.</summary>
    public class EveryCase
    {
        public static IEnumerable<object[]> Names() => Cases.Path is null
            ? new[] { new object[] { "" } }
            : Cases.ByName.Value.Keys.Select(name => new object[] { name });

        public static IEnumerable<object[]> OnGpu() => Cases.Path is null
            ? new[] { new object[] { "" } }
            : Cases.ByName.Value.Where(own => own.Value.TryGetProperty("gpu", out _)).Select(own => new object[] { own.Key });

        private static readonly Dictionary<string, Type[]> Errors = new()
        {
            ["OpenMeshError"] = new[] { typeof(OpenMeshException) },
            ["ValueError"] = new[] { typeof(InvalidInputException) },
            ["GpuChainError"] = new[] { typeof(GpuChainException) },
            ["GpuMemoryError"] = new[] { typeof(GpuMemoryException) },
            ["CraterError"] = new[] { typeof(CraterException) },
        };

        internal static object? Result(object? found)
        {
            if (found is Task task)
            {
                task.GetAwaiter().GetResult();
                return task.GetType().GetProperty("Result")!.GetValue(task);
            }
            return found;
        }

        internal static void Compare(JsonElement want, Func<object?> run, double tolerance, bool isUnordered = false)
        {
            if (want.TryGetProperty("error", out JsonElement error))
            {
                Exception thrown = Assert.ThrowsAny<Exception>(() => run());
                string text = want.GetProperty("text").GetString()!;
                Assert.True(Errors.GetValueOrDefault(error.GetString()!, new[] { typeof(InvalidInputException) }).Contains(thrown.GetType()),
                    $"{thrown.GetType().Name}: {thrown.Message}\ninstead of {error}: {text}");
                return;
            }
            object? got = run();
            if (got is ReconstructResult<Mesh> made && want.GetProperty("result").Is("mesh", out _)) got = made.Mesh;
            if (isUnordered)
            {
                Mesh one = want.GetProperty("result").Mesh(), two = Assert.IsType<Mesh>(got);
                Assert.Equal((one.VertexCount, one.TriangleCount), (two.VertexCount, two.TriangleCount));
                var (a, b) = (Crater.Cpu.Inspect(one), Crater.Cpu.Inspect(two));
                Assert.Equal(a.Volume, b.Volume, 1e-5);
                Assert.True(((System.Numerics.Vector3)a.Min - (System.Numerics.Vector3)b.Min).Length() < 1e-5);
                Assert.True(((System.Numerics.Vector3)a.Max - (System.Numerics.Vector3)b.Max).Length() < 1e-5);
                return;
            }
            Alike.Check(want.GetProperty("result"), got, "", tolerance);
            JsonElement operands = want.GetProperty("operands");
            if (operands.ValueKind != JsonValueKind.Null) Alike.Check(operands, ((Mesh)got!).Operands, "operands", 0);
        }

        /// <summary>Reads what is on the GPU, also inside of other results.</summary>
        internal static object? Read(object? kept)
        {
            switch (kept)
            {
                case GpuMesh mesh: return mesh.ToMesh();
                case GpuResult result: return result.GetType().GetMethod("Read")!.Invoke(result, null);
                case GpuMesh?[] all: return all.Select(one => one?.ToMesh()).ToArray();
                default: return kept;
            }
        }

        [CaseTheory]
        [MemberData(nameof(Names))]
        public void Cpu(string name)
        {
            JsonElement one = Cases.ByName.Value[name];
            foreach (string key in new[] { "Cpu", "CpuAsync" })
            {
                var arguments = new Arguments(one.GetProperty("arguments"));
                Compare(one.GetProperty("cpu"), () => Result(Calls.All[$"{key} {one.GetProperty("name")}"](arguments)), 0);
                Assert.Empty(arguments.Unused);
            }
        }

        [CaseTheory(true)]
        [MemberData(nameof(OnGpu))]
        public void Gpu(string name)
        {
            JsonElement one = Cases.ByName.Value[name];
            if (one.GetProperty("name").GetString() == "move_vertices") return;
            foreach (string key in new[] { "Gpu", "GpuAsync" })
            {
                var arguments = new Arguments(one.GetProperty("arguments"), Graphics.Gpu);
                Compare(one.GetProperty("gpu"), () => Result(Calls.All[$"{key} {one.GetProperty("name")}"](arguments)), 1e-6);
            }
            foreach (string key in new[] { "Kept", "KeptAsync" })
            {
                var arguments = new Arguments(one.GetProperty("arguments"), Graphics.Gpu);
                object? kept = null;
                Compare(one.GetProperty("kept"), () => ReadInside(kept = Result(Calls.All[$"{key} {one.GetProperty("name")}"](arguments))), 1e-6,
                    // Its triangles come in another order in every run.
                    one.GetProperty("name").GetString() == "field_boolean");
                (kept as IDisposable)?.Dispose();
            }
        }

        /// <summary>A result with meshes on the GPU as one with ordinary meshes.</summary>
        internal static object? ReadInside(object? kept)
        {
            if (kept is ValueTuple<ImprintResult<GpuMesh>, ImprintResult<GpuMesh>> pair)
            {
                return ((ImprintResult<Mesh>)ReadInside(pair.Item1)!, (ImprintResult<Mesh>)ReadInside(pair.Item2)!);
            }
            object? read = Read(kept);
            if (read is null || !read.GetType().IsGenericType) return read;
            Type type = read.GetType();
            if (type.GetGenericArguments()[0] != typeof(GpuMesh) || type.GetGenericTypeDefinition() == typeof(Values<>)) return read;
            Type want = type.GetGenericTypeDefinition().MakeGenericType(typeof(Mesh));
            object made = System.Runtime.CompilerServices.RuntimeHelpers.GetUninitializedObject(want);
            foreach (FieldInfo field in want.GetFields(BindingFlags.Instance | BindingFlags.NonPublic))
            {
                object? own = type.GetField(field.Name, BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(read);
                field.SetValue(made, own is GpuMesh mesh ? mesh.ToMesh() : own);
            }
            return made;
        }

        public static IEnumerable<object[]> Told() => Cases.Path is null
            ? new[] { new object[] { 0, "", "" } }
            : Cases.All.GetProperty("details").EnumerateArray().SelectMany((own, i) =>
                new[] { "cpu", "gpu" }.Where(where => (where == "cpu" || Graphics.IsThere) && own.TryGetProperty(where, out _)).Select(where => new object[] { i, own.GetProperty("name").GetString()!, where }));

        /// <summary>What the engine tells, with all fields of all reports.</summary>
        [CaseTheory]
        [MemberData(nameof(Told))]
        public void DetailsOf(int number, string name, string where)
        {
            JsonElement own = Cases.All.GetProperty("details")[number];
            JsonElement want = own.GetProperty(where);
            var arguments = new Arguments(own.GetProperty("arguments"), where == "gpu" ? Graphics.Gpu : null);
            IReadOnlyList<Details> found = Details.Collect(() => Calls.All[$"{(where == "gpu" ? "Gpu" : "Cpu")} {name}"](arguments));
            Assert.Equal(want.GetArrayLength(), found.Count);
            foreach (var (one, got) in want.EnumerateArray().Zip(found))
            {
                Assert.Equal(one.GetProperty("operation").GetString(), got.Operation);
                Alike.Check(one.GetProperty("sources"), got.Sources, "sources", 1e-5);
                JsonElement reports = one.GetProperty("reports");
                Assert.Equal(reports.GetArrayLength(), got.Reports.Count);
                foreach (var (report, told) in reports.EnumerateArray().Zip(got.Reports))
                {
                    Assert.Equal(report.GetProperty("report").GetProperty("report").GetString(), told.Report.Type.Replace("Rows", "") is var type && type != "" ? type : "Rows");
                    Alike.Check(report.GetProperty("report"), told.Report, "", 1e-5);
                    Alike.Check(report.GetProperty("inputs"), told.Inputs, "inputs", 0);
                    Alike.Check(report.GetProperty("vertices"), told.Vertices, "vertices", 0);
                }
            }
        }

        [CaseTheory]
        [InlineData(0)]
        public void Files(int _)
        {
            foreach (JsonElement one in Cases.All.GetProperty("files").EnumerateArray())
            {
                byte[] bytes = one.GetProperty("bytes").GetBytesFromBase64();
                ReadSettings settings = new Arguments(one.GetProperty("settings")).Settings<ReadSettings>();
                Compare(one.GetProperty("cpu"), () => Mesh.Read(bytes, settings), 0);
                Compare(one.GetProperty("cpu"), () => Mesh.ReadAsync(bytes, settings).GetAwaiter().GetResult(), 0);
                if (one.GetProperty("format").GetString() is not string format) continue;
                var kind = Enum.Parse<MeshFormat>(Arguments.Pascal(format.Replace('-', '_')));
                Mesh mesh = Cases.All.GetProperty("written").Mesh();
                Assert.Equal(bytes, mesh.Write(kind).ToArray());
                Assert.Equal(bytes, mesh.WriteAsync(kind).Result.ToArray());
                string path = Path.Combine(Path.GetTempPath(), $"crater {Guid.NewGuid()} ü.{format.Split('-')[0]}");
                try
                {
                    mesh.Write(path, kind);
                    Assert.Equal(bytes, File.ReadAllBytes(path));
                    Compare(one.GetProperty("cpu"), () => Mesh.Read(path, settings), 0);
                    mesh.WriteAsync(path, kind).Wait();
                    Compare(one.GetProperty("cpu"), () => Mesh.ReadAsync(path, settings).GetAwaiter().GetResult(), 0);
                }
                finally
                {
                    File.Delete(path);
                }
            }
        }
    }
}

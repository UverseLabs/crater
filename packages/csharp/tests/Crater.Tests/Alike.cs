using System;
using System.Collections;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Xunit;

namespace Crater.Tests
{
    /// <summary>Compares a result with the one of Python.</summary>
    internal static class Alike
    {
        public static void Check(JsonElement want, object? got, string where, double tolerance)
        {
            if (want.ValueKind == JsonValueKind.Null)
            {
                Assert.True(got is null, $"{where} should be nothing");
                return;
            }
            Assert.True(got is not null, $"{where} is missing");
            if (want.Is("mesh", out JsonElement parts))
            {
                var mesh = Assert.IsType<Mesh>(got);
                foreach (string name in new[] { "positions", "indices", "normals", "uvs", "colors", "tangents", "materials" })
                {
                    object? own = typeof(Mesh).GetProperty(Arguments.Pascal(name))!.GetValue(mesh);
                    if (parts.TryGetProperty(name, out JsonElement part)) Check(part, own, $"{where}.{name}", tolerance);
                    else Assert.True(own is null, $"{where} should have no {name}");
                }
                return;
            }
            if (want.Is("names", out JsonElement names))
            {
                Assert.Equal(names.EnumerateArray().Select(one => one.GetString()), Assert.IsAssignableFrom<System.Collections.Generic.IEnumerable<string>>(got));
                return;
            }
            if (want.ValueKind == JsonValueKind.String)
            {
                Assert.True((want.GetString() == got!.ToString()), $"{where} is {got} instead of {want}");
                return;
            }
            if (want.Is("report", out JsonElement type) && type.GetString() is not ("Rows" or "Known"))
            {
                Report(type.GetString()!, want.GetProperty("fields"), got!, where, tolerance);
                return;
            }
            if (want.Is("fields", out JsonElement fields))
            {
                foreach (JsonProperty field in fields.EnumerateObject())
                {
                    var property = got!.GetType().GetProperty(field.Name == "known" ? "IsKnown" : Arguments.Pascal(field.Name));
                    Assert.True(property != null, $"{where} has no {field.Name}");
                    object? own = property!.GetValue(got);
                    // Python has the size in the shape of the values.
                    if (got is GridField grid && field.Name == "values")
                    {
                        int[] shape = field.Value.GetProperty("shape").EnumerateArray().Select(v => v.GetInt32()).ToArray();
                        Assert.Equal(new[] { grid.Size.X, grid.Size.Y, grid.Size.Z }, shape);
                    }
                    if (got is GridField again && field.Name is "values" or "triangles" && own != null) own = Turned(((GridField)got).Size, own);
                    Check(field.Value, own, $"{where}.{field.Name}", tolerance);
                }
                return;
            }
            if (got is Matrix4x4 matrix)
            {
                Numbers(want.Numbers(), Flat(Matrix4x4.Transpose(matrix)), where, tolerance);
                return;
            }
            if (got is Matrix4x4[] matrices && want.ValueKind == JsonValueKind.Object)
            {
                Numbers(want.Numbers(), matrices.SelectMany(one => Flat(Matrix4x4.Transpose(one))).ToArray(), where, tolerance);
                return;
            }
            if (got is System.Runtime.CompilerServices.ITuple tuple)
            {
                Check(want, Enumerable.Range(0, tuple.Length).Select(i => tuple[i]).ToArray(), where, tolerance);
                return;
            }
            bool isMemory = got!.GetType().IsGenericType && got.GetType().GetGenericTypeDefinition() == typeof(Values<>);
            if (isMemory || got is Double3 || got is not (IList or bool or string or IConvertible))
            {
                Numbers(want.Numbers(), Flat(got), where, tolerance);
                return;
            }
            if (got is IList list)
            {
                Assert.Equal(want.GetArrayLength(), list.Count);
                for (int i = 0; i < list.Count; i++) Check(want[i], list[i], $"{where}[{i}]", tolerance);
                return;
            }
            double number = want.ValueKind switch { JsonValueKind.True => 1, JsonValueKind.False => 0, _ => want.Number() };
            Numbers(new[] { number }, new[] { Convert.ToDouble(got) }, where, tolerance);
        }

        /// <summary>All fields of a report, and no others.</summary>
        private static void Report(string type, JsonElement fields, object got, string where, double tolerance)
        {
            Assert.True(got.GetType().Name == type || got.GetType().Name == type + "Rows", $"{where} is {got.GetType().Name} instead of {type}");
            var known = fields.EnumerateObject().ToDictionary(field => Arguments.Pascal(field.Name), field => field.Value);
            foreach (var property in got.GetType().GetProperties())
            {
                if (property.Name == "Type") continue;
                // It is another one in every run.
                bool varies = type is "CacheMetrics" || property.Name is "Elapsed" or "Duration" || property.Name.Contains("Time");
                if (known.Remove(property.Name, out JsonElement want) && !varies) Check(want, property.GetValue(got), $"{where}.{type}.{property.Name}", tolerance);
                else if (varies) continue;
                else Assert.True(property.GetValue(got) is null, $"{type}.{property.Name} is new");
            }
            Assert.Empty(known.Keys);
        }

        /// <summary>Python has z fastest, and Crater x.</summary>
        private static object Turned(GridSize size, object values)
        {
            double[] own = Flat(values), turned = new double[own.Length];
            int at = 0;
            for (int x = 0; x < size.X; x++)
                for (int y = 0; y < size.Y; y++)
                    for (int z = 0; z < size.Z; z++)
                        turned[at++] = own[x + size.X * (y + size.Y * z)];
            return new Unpacked(turned);
        }

        private sealed record Unpacked(double[] Numbers);

        public static double[] Flat(object own) => own switch
        {
            Unpacked all => all.Numbers,
            Values<float> v => v.ToArray().Select(x => (double)x).ToArray(),
            Values<Vector2> v => Flat(v.As<float>()),
            Values<Vector3> v => Flat(v.As<float>()),
            Values<Vector4> v => Flat(v.As<float>()),
            Values<double> v => v.ToArray(),
            Values<Double2> v => Flat(v.As<double>()),
            Values<Double3> v => Flat(v.As<double>()),
            Values<long> v => v.ToArray().Select(x => (double)x).ToArray(),
            Values<int> v => v.ToArray().Select(x => (double)x).ToArray(),
            Values<Int3> v => Flat(v.As<int>()),
            Values<uint> v => v.ToArray().Select(x => (double)x).ToArray(),
            Values<Pair> v => Flat(v.As<uint>()),
            Values<byte> v => v.ToArray().Select(x => (double)x).ToArray(),
            Values<bool> v => Flat(v.As<byte>()),
            Matrix4x4 m => MemoryMarshal.Cast<Matrix4x4, float>(new[] { m }).ToArray().Select(x => (double)x).ToArray(),
            Vector2 v => new double[] { v.X, v.Y },
            Vector3 v => new double[] { v.X, v.Y, v.Z },
            Vector4 v => new double[] { v.X, v.Y, v.Z, v.W },
            Double2 v => new[] { v.X, v.Y },
            Pair v => new double[] { v.First, v.Second },
            Double3 v => new[] { v.X, v.Y, v.Z },
            _ => throw new NotSupportedException(own.GetType().ToString()),
        };

        // The last digits depend on the processor and the system, because sine and others do.
        // With results from another computer, CRATER_ROUNDING says how much may differ.
        private static readonly double Rounding = double.Parse(
            Environment.GetEnvironmentVariable("CRATER_ROUNDING") ?? "0", System.Globalization.CultureInfo.InvariantCulture);

        private static void Numbers(double[] want, double[] got, string where, double tolerance)
        {
            tolerance = Math.Max(tolerance, Rounding);
            Assert.True(want.Length == got.Length, $"{where} has {got.Length} numbers instead of {want.Length}");
            for (int i = 0; i < want.Length; i++)
            {
                double a = want[i], b = got[i];
                bool same = a.Equals(b) || a == b || Math.Abs(a - b) <= tolerance * Math.Max(1, Math.Abs(a));
                if (!same) Assert.Fail($"{where}[{i}] is {b:R} instead of {a:R}");
            }
        }
    }
}

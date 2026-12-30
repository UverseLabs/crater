using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace Crater.Tests
{
    /// <summary>What `cases.py` wrote.</summary>
    internal static class Cases
    {
        public static readonly string? Path = Environment.GetEnvironmentVariable("CRATER_CASES");

        private static readonly Lazy<JsonElement> all = new(() =>
        {
            using var file = new GZipStream(File.OpenRead(Path!), CompressionMode.Decompress);
            return JsonDocument.Parse(file).RootElement;
        });

        public static JsonElement All => all.Value;

        /// <summary>By name and setting.</summary>
        public static readonly Lazy<Dictionary<string, JsonElement>> ByName = new(() =>
            All.GetProperty("cases").EnumerateArray().ToDictionary(one => $"{one.GetProperty("name")} {one.GetProperty("setting")}".Trim()));
    }

    internal static class Json
    {
        public static bool Is(this JsonElement own, string name, out JsonElement inside)
        {
            inside = default;
            return own.ValueKind == JsonValueKind.Object && own.TryGetProperty(name, out inside);
        }

        public static double Number(this JsonElement own) => own.Is("float", out JsonElement text)
            ? text.GetString() switch { "inf" => double.PositiveInfinity, "-inf" => double.NegativeInfinity, _ => double.NaN }
            : own.GetDouble();

        /// <summary>All numbers of an array, or of lists inside of lists.</summary>
        public static double[] Numbers(this JsonElement own)
        {
            if (own.ValueKind == JsonValueKind.Array) return own.EnumerateArray().SelectMany(Numbers).ToArray();
            if (!own.Is("array", out JsonElement data)) return new[] { own.Number() };
            byte[] bytes = data.GetBytesFromBase64();
            return own.GetProperty("type").GetString() switch
            {
                "f4" => MemoryMarshal.Cast<byte, float>(bytes).ToArray().Select(v => (double)v).ToArray(),
                "f8" => MemoryMarshal.Cast<byte, double>(bytes).ToArray(),
                "i4" => MemoryMarshal.Cast<byte, int>(bytes).ToArray().Select(v => (double)v).ToArray(),
                "u4" => MemoryMarshal.Cast<byte, uint>(bytes).ToArray().Select(v => (double)v).ToArray(),
                "i8" => MemoryMarshal.Cast<byte, long>(bytes).ToArray().Select(v => (double)v).ToArray(),
                _ => bytes.Select(v => (double)v).ToArray(),
            };
        }

        public static float[] Floats(this JsonElement own) => own.Numbers().Select(v => (float)v).ToArray();
        public static uint[] Uints(this JsonElement own) => own.Numbers().Select(v => checked((uint)v)).ToArray();
        public static T[] As<T>(this Array own) where T : unmanaged => own switch
        {
            float[] all => MemoryMarshal.Cast<float, T>(all).ToArray(),
            double[] all => MemoryMarshal.Cast<double, T>(all).ToArray(),
            _ => throw new NotSupportedException(),
        };

        /// <summary>Python has the way in the last column.</summary>
        public static Matrix4x4 Matrix(this JsonElement own)
        {
            float[] v = own.Floats();
            return Matrix4x4.Transpose(MemoryMarshal.Cast<float, Matrix4x4>(v)[0]);
        }

        private static readonly Dictionary<string, Mesh> meshes = new();

        public static Mesh Mesh(this JsonElement own)
        {
            JsonElement parts = own.GetProperty("mesh");
            string key = parts.GetRawText();
            lock (meshes)
            {
                if (meshes.TryGetValue(key, out Mesh? known)) return known;
                float[] Part(string name) => parts.TryGetProperty(name, out JsonElement part) ? part.Floats() : Array.Empty<float>();
                uint[] materials = parts.TryGetProperty("materials", out JsonElement ids) ? ids.Uints() : Array.Empty<uint>();
                return meshes[key] = new Mesh(Part("positions"), parts.GetProperty("indices").Uints(), Part("normals"),
                    Part("uvs").As<Vector2>(), Part("colors").As<Vector4>(), Part("tangents").As<Vector4>(), materials);
            }
        }

        public static Placed Placed(this JsonElement own) => own.ValueKind == JsonValueKind.Array
            ? new Placed(own[0].Mesh(), own[1].Matrix())
            : own.Mesh();
    }

    /// <summary>The arguments of a case by name.</summary>
    internal sealed class Arguments
    {
        private readonly Dictionary<string, JsonElement> all;

        public Arguments(JsonElement fields, Gpu? gpu = null, GpuMany? many = null)
        {
            all = fields.GetProperty("fields").EnumerateObject().ToDictionary(own => Camel(own.Name), own => own.Value);
            this.gpu = gpu;
            Many = many!;
        }

        /// <summary>Puts every mesh of a list or a pair onto the GPU.</summary>
        public Func<Mesh, GpuMesh>? Hold { get; set; }
        private Placed On(Placed own) => Hold is null ? own : own.Place.IsIdentity ? Hold(own.Mesh) : (Hold(own.Mesh), own.Place);

        private readonly Gpu? gpu;
        public Gpu Gpu => gpu!;
        public GpuMany Many { get; }
        private readonly HashSet<string> used = new();
        public IEnumerable<string> Unused => all.Keys.Where(name => !used.Contains(name) && all[name].ValueKind != JsonValueKind.Null);

        public static string Camel(string name)
        {
            string[] parts = name.Split('_');
            return parts[0] + string.Concat(parts.Skip(1).Select(part => char.ToUpperInvariant(part[0]) + part[1..]));
        }

        public static string Pascal(string name)
        {
            string own = Camel(name);
            return own == "uvs" ? "UVs" : char.ToUpperInvariant(own[0]) + own[1..];
        }

        private JsonElement Get(string name)
        {
            used.Add(name);
            return all.TryGetValue(name, out JsonElement found) ? found : throw new KeyNotFoundException($"{name} of {string.Join(", ", all.Keys)}");
        }

        public bool Has(string name) => all.ContainsKey(name);
        public double Number(string name) => Get(name).Number();
        public int Count(string name) => checked((int)Get(name).Number());
        public bool Flag(string name) => Get(name).GetBoolean();
        public Mesh Mesh(string name) => Get(name).Mesh();
        public GpuMesh GpuMesh(string name)
        {
            Mesh mesh = Mesh(name);
            if (Hold != null) return Hold(mesh);
            return Gpu.Kept.MoveVertices(mesh, mesh.Positions);
        }
        public Placed Placed(string name) => On(Get(name).Placed());
        public GridSize GridSize(string name) => (GridSize)Value(Get(name), typeof(GridSize))!;
        public Double3 Double3(string name) => (Double3)Value(Get(name), typeof(Double3))!;
        public T Choice<T>(string name) => (T)Value(Get(name), typeof(T))!;
        public uint[] Uints(string name) => Get(name).Uints();
        public double[] Doubles(string name) => Get(name).Numbers();
        public Vector2[] Vector2s(string name) => Get(name).Floats().As<Vector2>();
        public Vector3[] Vector3s(string name)
        {
            JsonElement own = Get(name);
            return own.Is("mesh", out _) ? own.Mesh().Positions.ToArray() : own.Floats().As<Vector3>();
        }
        public Double2[] Double2s(string name) => Get(name).Numbers().As<Double2>();
        public Double3[] Double3s(string name) => Get(name).Numbers().As<Double3>();

        public Meshes Meshes(string name)
        {
            JsonElement own = Get(name);
            bool isOne = own.ValueKind == JsonValueKind.Object || own.GetArrayLength() == 2 && own[1].Is("array", out _);
            return isOne ? On(own.Placed()) : own.EnumerateArray().Select(one => On(one.Placed())).ToArray();
        }

        public BooleanStep[] BooleanSteps(string name) => Get(name).EnumerateArray()
            .Select(step => new BooleanStep((BooleanOperation)Value(step[0], typeof(BooleanOperation))!, On(step[1].Placed())))
            .ToArray();

        public T Settings<T>() where T : new()
        {
            var settings = new T();
            foreach (var property in typeof(T).GetProperties())
            {
                string name = char.ToLowerInvariant(property.Name[0]) + property.Name[1..];
                if (!all.TryGetValue(name, out JsonElement own)) continue;
                used.Add(name);
                if (own.ValueKind == JsonValueKind.Null) continue;
                property.SetValue(settings, Value(own, property.PropertyType));
            }
            return settings;
        }

        private static object? Value(JsonElement own, Type type)
        {
            type = Nullable.GetUnderlyingType(type) ?? type;
            if (type == typeof(double)) return own.Number();
            if (type == typeof(int)) return checked((int)own.Number());
            if (type == typeof(uint)) return checked((uint)own.Number());
            if (type == typeof(bool)) return own.GetBoolean();
            if (type == typeof(Defects)) return own.EnumerateArray().Aggregate(Defects.None, (sum, one) => sum | Enum.Parse<Defects>(Pascal(one.GetString()!)));
            if (type.IsEnum)
            {
                // Python has `True` and `False` for some.
                string text = own.ValueKind switch
                {
                    JsonValueKind.True => type == typeof(Sign) ? "parity" : "both",
                    JsonValueKind.False => "none",
                    _ => own.GetString()!,
                };
                return Enum.Parse(type, Pascal(text.Replace('-', '_')));
            }
            if (type == typeof(Matrix4x4)) return own.Matrix();
            if (type == typeof(Double3)) return own.Numbers().As<Double3>()[0];
            if (type == typeof(GridSize))
            {
                double[] v = own.Numbers();
                return v.Length == 1 ? (GridSize)(int)v[0] : new GridSize((int)v[0], (int)v[1], (int)v[2]);
            }
            if (type == typeof(ReadOnlyMemory<float>)) return (ReadOnlyMemory<float>)own.Floats();
            if (type == typeof(ReadOnlyMemory<double>)) return (ReadOnlyMemory<double>)own.Numbers();
            if (type == typeof(ReadOnlyMemory<uint>)) return (ReadOnlyMemory<uint>)own.Uints();
            if (type == typeof(ReadOnlyMemory<Vector3>)) return (ReadOnlyMemory<Vector3>)own.Floats().As<Vector3>();
            if (type == typeof(ReadOnlyMemory<Double2>)) return (ReadOnlyMemory<Double2>)own.Numbers().As<Double2>();
            if (type == typeof(ReadOnlyMemory<Double3>)) return (ReadOnlyMemory<Double3>)own.Numbers().As<Double3>();
            if (type == typeof(IReadOnlyList<Double2[]>)) return own.EnumerateArray().Select(ring => ring.Numbers().As<Double2>()).ToArray();
            throw new NotSupportedException(type.Name);
        }
    }
}

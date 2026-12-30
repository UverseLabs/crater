using System;

namespace Crater
{
    /// <summary>Reads a result of the native library.</summary>
    internal readonly unsafe struct Reader
    {
        private readonly ResultHandle owner;
        private readonly CraterValue* value;
        private readonly bool isTop;

        private Reader(ResultHandle owner, CraterValue* value, bool isTop)
        {
            this.owner = owner;
            this.value = value;
            this.isTop = isTop;
        }

        /// <summary>Turns a result into an object, and frees what that does not need.</summary>
        public static T Read<T>(CraterResult* result, Func<Reader, T> make)
        {
            var owner = new ResultHandle(result);
            try
            {
                T made = make(new Reader(owner, owner.Value, true));
                if (!owner.IsNeeded) owner.Dispose();
                return made;
            }
            catch
            {
                owner.Dispose();
                throw;
            }
        }

        /// <summary>For the object that the caller gets: disposing it frees everything.</summary>
        public IDisposable? Owner => isTop ? owner : null;

        private CraterKind Kind => Native.crater_value_kind(value);

        public bool IsMissing => value == null || Kind == CraterKind.CRATER_KIND_NOTHING;

        private Reader At(CraterValue* inside) => new Reader(owner, inside, false);

        public Reader Field(string name)
        {
            byte* own = stackalloc byte[name.Length + 1];
            for (int i = 0; i < name.Length; i++) own[i] = (byte)name[i];
            own[name.Length] = 0;
            return At(Native.crater_value_field(value, own));
        }

        public T Own<T>(Func<Reader, T> make) => make(this);

        public (T First, T Second) Two<T>(Func<Reader, T> make)
        {
            T[] all = List(make);
            return (all[0], all[1]);
        }

        public T[] List<T>(Func<Reader, T> make)
        {
            Expect(CraterKind.CRATER_KIND_LIST);
            var all = new T[checked((int)Native.crater_value_count(value))];
            for (int i = 0; i < all.Length; i++) all[i] = make(At(Native.crater_value_item(value, (nuint)i)));
            return all;
        }

        /// <summary>Null when there is nothing.</summary>
        public T? Maybe<T>(Func<Reader, T> make) where T : class => IsMissing ? null : make(this);

        public T? MaybeValue<T>(Func<Reader, T> make) where T : struct => IsMissing ? (T?)null : make(this);

        public Reports.Rows<T> Rows<T>(Func<Reader, T> make) =>
            new Reports.Rows<T>(Field("offsets").Values<long>(), make(Field("values")));

        public Reports.Known<T> Known<T>(Func<Reader, T> make) =>
            new Reports.Known<T>(Field("known").Values<bool>(), make(Field("values")));

        public Reports.Names Names() =>
            new Reports.Names(Field("values").Values<byte>(), Field("names").List(r => r.Text()));

        private void Expect(CraterKind kind)
        {
            if (value == null || Kind != kind) throw Wrong(kind.ToString());
        }

        private CraterException Wrong(string expected) =>
            new CraterException($"Crater has a bug here, please report it: a result has {(value == null ? "nothing" : Kind.ToString())} instead of {expected}");

        public bool Flag()
        {
            Expect(CraterKind.CRATER_KIND_FLAG);
            return Native.crater_value_number(value) != 0;
        }

        public double Number()
        {
            Expect(CraterKind.CRATER_KIND_NUMBER);
            return Native.crater_value_number(value);
        }

        public long Long() => (long)Number();

        public int Count() => checked((int)Number());

        public string Text() => Call.Text(Native.crater_value_text(value)) ?? "";

        public Mesh Mesh()
        {
            Expect(CraterKind.CRATER_KIND_MESH);
            CraterMesh* found;
            Call.Check(Native.crater_mesh_share(Native.crater_value_mesh(value), &found));
            return new Mesh(found);
        }

        public GpuMesh GpuMesh()
        {
            Expect(CraterKind.CRATER_KIND_GPU_MESH);
            CraterGpuMesh* found;
            Call.Check(Native.crater_gpu_mesh_share(Native.crater_value_gpu_mesh(value), &found));
            return new GpuMesh(found);
        }

        /// <summary>A mesh of one of the two kinds.</summary>
        public TMesh AnyMesh<TMesh>() where TMesh : class, IDisposable =>
            typeof(TMesh) == typeof(Mesh) ? (TMesh)(object)Mesh() : (TMesh)(object)GpuMesh();

        /// <summary>An array, which stays where it is.</summary>
        public Values<T> Values<T>() where T : unmanaged
        {
            long bytes = (long)Native.crater_value_count(value) * SizeOf(value == null ? CraterKind.CRATER_KIND_NOTHING : Kind);
            if (bytes % sizeof(T) != 0 || !Fits<T>()) throw Wrong(typeof(T).Name);
            owner.Needs(isTop ? bytes : 0);
            return new Values<T>(owner, Native.crater_value_array(value), bytes / sizeof(T), isTop);
        }

        private int SizeOf(CraterKind kind)
        {
            switch (kind)
            {
                case CraterKind.CRATER_KIND_BYTES: return 1;
                case CraterKind.CRATER_KIND_FLOATS:
                case CraterKind.CRATER_KIND_INTS:
                case CraterKind.CRATER_KIND_UINTS: return 4;
                case CraterKind.CRATER_KIND_DOUBLES:
                case CraterKind.CRATER_KIND_LONGS: return 8;
                default: throw Wrong("an array");
            }
        }

        private bool Fits<T>()
        {
            Type type = typeof(T);
            switch (Kind)
            {
                case CraterKind.CRATER_KIND_BYTES: return type == typeof(byte) || type == typeof(bool);
                case CraterKind.CRATER_KIND_INTS: return type == typeof(int) || type == typeof(Int3);
                case CraterKind.CRATER_KIND_UINTS: return type == typeof(uint) || type == typeof(Pair) || type == typeof(GridSize);
                case CraterKind.CRATER_KIND_LONGS: return type == typeof(long);
                case CraterKind.CRATER_KIND_DOUBLES:
                    return type == typeof(double) || type == typeof(Double2) || type == typeof(Double3);
                default:
                    return type == typeof(float) || type == typeof(System.Numerics.Vector2)
                        || type == typeof(System.Numerics.Vector3) || type == typeof(System.Numerics.Vector4) || type == typeof(System.Numerics.Matrix4x4);
            }
        }

        /// <summary>One value that is an array for the native library, such as a place.</summary>
        public T One<T>() where T : unmanaged
        {
            if (value == null || !Fits<T>() || (long)Native.crater_value_count(value) * SizeOf(Kind) != sizeof(T)) throw Wrong(typeof(T).Name);
            return *(T*)Native.crater_value_array(value);
        }
    }
}

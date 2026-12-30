using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace Crater
{
    /// <summary>
    /// Keeps everything that a call of the native library needs until it is
    /// over: the objects, the memory that must not move, and copies.
    /// </summary>
    internal sealed unsafe class Call : IDisposable
    {
        /// <summary>The caller goes on while the call runs, and may change its arrays.</summary>
        private readonly bool isLater;
        private readonly List<SafeHandle> held = new List<SafeHandle>(4);
        private List<IntPtr>? memory;
        private List<MemoryHandle>? pinned;

        /// <param name="isLater">The caller goes on meanwhile.</param>
        /// <param name="isOther">It runs on another thread.</param>
        public Call(bool isLater = false, bool isOther = true)
        {
            if (isLater && isOther) Details.ForbidLater();
            this.isLater = isLater;
        }

        public void Dispose()
        {
            foreach (SafeHandle one in held) one.DangerousRelease();
            held.Clear();
            if (memory != null)
            {
                foreach (IntPtr one in memory) Marshal.FreeHGlobal(one);
                memory = null;
            }
            if (pinned != null)
            {
                foreach (MemoryHandle one in pinned) one.Dispose();
                pinned = null;
            }
        }

        /// <summary>Runs in the background, and cleans up after that.</summary>
        public Task<T> Run<T>(Func<T> work, CancellationToken cancel)
        {
            if (cancel.IsCancellationRequested)
            {
                Dispose();
                return Task.FromCanceled<T>(cancel);
            }
            // The token goes no further: a task that never starts would clean up nothing.
            return Task.Run(() =>
            {
                try
                {
                    cancel.ThrowIfCancellationRequested();
                    return work();
                }
                finally
                {
                    Dispose();
                }
            });
        }

        public Task<T> Fail<T>(Exception error)
        {
            Dispose();
            return Task.FromException<T>(error);
        }

        /// <summary>Throws when a call of this thread did not work.</summary>
        public static void Check(CraterStatus status)
        {
            if (status != CraterStatus.CRATER_OK) throw Failure(status);
        }

        private static Exception Failure(CraterStatus status)
        {
            string text = Text(Native.crater_last_error()) ?? "";
            if (status != CraterStatus.CRATER_ERROR_FILE) text = Names(text);
            switch (status)
            {
                case CraterStatus.CRATER_ERROR_INVALID_INPUT: return new InvalidInputException(text);
                case CraterStatus.CRATER_ERROR_OPEN_MESH: return new OpenMeshException(text);
                case CraterStatus.CRATER_ERROR_GPU_UNAVAILABLE: return new GpuUnavailableException(text);
                case CraterStatus.CRATER_ERROR_GPU_LOST: return new GpuLostException(text);
                case CraterStatus.CRATER_ERROR_GPU_MEMORY: return new GpuMemoryException(text);
                case CraterStatus.CRATER_ERROR_GPU_CHAIN: return new GpuChainException(text.Contains("ToMesh") ? text : text + ". ToMesh() copies it");
                case CraterStatus.CRATER_ERROR_CLOSED: return new ObjectDisposedException(null, text);
                case CraterStatus.CRATER_ERROR_FILE: return new IOException(text);
                default: return new CraterException(text);
            }
        }

        /// <summary>The names of C# for those of C: <c>wall_material</c> is <c>WallMaterial</c>.</summary>
        internal static string Names(string text)
        {
            static bool InName(char c) => c == '_' || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
            // The name of a file stays as it is.
            static bool InPath(char c) => InName(c) || char.IsUpper(c) || c == '/' || c == '\\' || c == '-';
            var result = new StringBuilder(text.Length);
            for (int from = 0; from < text.Length;)
            {
                int to = from;
                while (to < text.Length && InName(text[to])) to++;
                if (to == from)
                {
                    result.Append(text[from++]);
                    continue;
                }
                bool path = from > 0 && (InPath(text[from - 1]) || text[from - 1] == '.')
                    || to < text.Length && (InPath(text[to]) || (text[to] == '.' && to + 1 < text.Length && text[to + 1] != ' '));
                string word = text.Substring(from, to - from);
                if (path || word.Trim('_').IndexOf('_') < 0 || word.StartsWith("crater_"))
                {
                    result.Append(word);
                }
                else
                {
                    foreach (string part in word.Split('_'))
                    {
                        if (part.Length > 0) result.Append(char.ToUpperInvariant(part[0])).Append(part, 1, part.Length - 1);
                    }
                }
                from = to;
            }
            return result.ToString();
        }

        public static string? Text(byte* text)
        {
            if (text == null) return null;
            int length = 0;
            while (text[length] != 0) length++;
            return Encoding.UTF8.GetString(text, length);
        }

        // Objects.

        public IntPtr Hold(SafeHandle handle, string type)
        {
            bool done = false;
            try
            {
                handle.DangerousAddRef(ref done);
            }
            catch (ObjectDisposedException)
            {
                throw new ObjectDisposedException(type);
            }
            held.Add(handle);
            return handle.DangerousGetHandle();
        }

        public CraterMesh* Use(Mesh mesh, string name)
        {
            if (mesh is null) throw new ArgumentNullException(name);
            return (CraterMesh*)Hold(mesh.Handle, nameof(Mesh));
        }

        public CraterMesh* Use(in Placed mesh, string name) => Use(mesh.Mesh, name);

        public CraterGpu* Use(Gpu gpu) => (CraterGpu*)Hold(gpu.Handle, nameof(Gpu));

        public CraterGpuMesh* Use(GpuMesh mesh, string name)
        {
            if (mesh is null) throw new ArgumentNullException(name);
            if (mesh.Plugin != null) throw new GpuChainException("This mesh is in the memory of a plugin, which Crater cannot read. Copy it with ToMesh() first.");
            return (CraterGpuMesh*)Hold(mesh.Handle!, nameof(GpuMesh));
        }

        public CraterMesh** Use(in Meshes meshes, string name)
        {
            var all = Room<IntPtr>(meshes.Count);
            for (int i = 0; i < meshes.Count; i++) all[i] = (IntPtr)Use(meshes[i], name);
            return (CraterMesh**)all;
        }

        /// <summary>The matrices of all meshes in a row, or null when none of them moves.</summary>
        public float* Places(in Placed first, in Meshes others)
        {
            bool moves = first.Moves;
            for (int i = 0; i < others.Count; i++) moves |= others[i].Moves;
            if (!moves) return null;
            var all = Room<System.Numerics.Matrix4x4>(others.Count + 1);
            all[0] = first.Place;
            for (int i = 0; i < others.Count; i++) all[i + 1] = others[i].Place;
            return (float*)all;
        }

        public float* Places(in Meshes meshes)
        {
            bool moves = false;
            for (int i = 0; i < meshes.Count; i++) moves |= meshes[i].Moves;
            if (!moves) return null;
            var all = Room<System.Numerics.Matrix4x4>(meshes.Count);
            for (int i = 0; i < meshes.Count; i++) all[i] = meshes[i].Place;
            return (float*)all;
        }

        public CraterStep* Use(ReadOnlySpan<BooleanStep> steps)
        {
            var all = Room<CraterStep>(steps.Length);
            for (int i = 0; i < steps.Length; i++)
            {
                all[i].mesh = Use(steps[i].Mesh, "steps");
                all[i].place = steps[i].Mesh.Moves ? (float*)Put(steps[i].Mesh.Place) : null;
                all[i].operation = (int)steps[i].Operation;
                all[i].sheet = steps[i].IsSheet ? (byte)1 : (byte)0;
            }
            return all;
        }

        // Memory.

        /// <summary>Zeros.</summary>
        public T* Room<T>(int count = 1) where T : unmanaged
        {
            if (count == 0) return null;
            long bytes = (long)count * sizeof(T);
            IntPtr own = Marshal.AllocHGlobal(new IntPtr(bytes));
            (memory ??= new List<IntPtr>(4)).Add(own);
            if (bytes <= int.MaxValue) new Span<byte>((void*)own, (int)bytes).Clear();
            return (T*)own;
        }

        public T* Put<T>(T value) where T : unmanaged
        {
            T* own = Room<T>();
            *own = value;
            return own;
        }

        public T* Copy<T>(ReadOnlySpan<T> from) where T : unmanaged
        {
            T* own = Room<T>(from.Length);
            from.CopyTo(new Span<T>(own, from.Length));
            return own;
        }

        /// <summary>An array of the settings.</summary>
        public T* Take<T>(ReadOnlyMemory<T> from) where T : unmanaged
        {
            if (isLater) return Copy(from.Span);
            MemoryHandle handle = from.Pin();
            (pinned ??= new List<MemoryHandle>(1)).Add(handle);
            return (T*)handle.Pointer;
        }

        /// <summary>Several lists of corners in a row.</summary>
        public Double2* Join(IReadOnlyList<Double2[]> rings, out uint* sizes, out int corners)
        {
            sizes = Room<uint>(rings.Count);
            corners = 0;
            for (int i = 0; i < rings.Count; i++)
            {
                sizes[i] = (uint)rings[i].Length;
                corners = checked(corners + rings[i].Length);
            }
            Double2* all = Room<Double2>(corners);
            int at = 0;
            foreach (Double2[] ring in rings)
            {
                ring.CopyTo(new Span<Double2>(all + at, ring.Length));
                at += ring.Length;
            }
            return all;
        }

        public byte* Text(string text, string name)
        {
            if (text is null) throw new ArgumentNullException(name);
            return Copy<byte>(Encoding.UTF8.GetBytes(text + "\0"));
        }

        public static uint Count(int count, string name) => count >= 0
            ? (uint)count
            : throw new InvalidInputException($"{name} must be 0 or more, not {count}");
    }
}

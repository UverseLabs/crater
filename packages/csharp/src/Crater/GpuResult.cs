using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

namespace Crater
{
    /// <summary>One array of a result on the GPU.</summary>
    public sealed class GpuArray
    {
        /// <summary>Describes one, for a <see cref="PluginResult{T}"/>.</summary>
        public GpuArray(string name, Type type, int count, int columns, long bytes) =>
            (Name, Type, Count, Columns, Bytes) = (name, type, count, columns, bytes);

        /// <summary>Its name.</summary>
        public string Name { get; }
        /// <summary>The type of its numbers: <c>float</c>, <c>int</c>, <c>uint</c> or <c>byte</c>.</summary>
        public Type Type { get; }
        /// <summary>How many numbers it has.</summary>
        public int Count { get; }
        /// <summary>How many of them belong together.</summary>
        public int Columns { get; }
        /// <summary>How much memory a copy needs.</summary>
        public long Bytes { get; }
    }

    /// <summary>Arrays in the memory of the GPU.</summary>
    public abstract unsafe class GpuResult : IDisposable
    {
        /// <summary>Null when it belongs to a plugin.</summary>
        private readonly GpuResultHandle? handle;
        private readonly GpuArray[] arrays;
        private int isGone;

        private protected GpuResult(bool uploaded, IReadOnlyList<GpuArray> all)
        {
            Uploaded = uploaded;
            arrays = System.Linq.Enumerable.ToArray(all);
        }

        private protected GpuResult(CraterGpuResult* own)
        {
            handle = new GpuResultHandle(own);
            Uploaded = Native.crater_gpu_result_uploaded(own) != 0;
            arrays = new GpuArray[checked((int)Native.crater_gpu_result_count(own))];
            for (int i = 0; i < arrays.Length; i++)
            {
                CraterGpuArrayInfo info;
                Call.Check(Native.crater_gpu_result_info(own, (nuint)i, &info));
                Type type = info.kind switch
                {
                    CraterKind.CRATER_KIND_FLOATS => typeof(float),
                    CraterKind.CRATER_KIND_INTS => typeof(int),
                    CraterKind.CRATER_KIND_UINTS => typeof(uint),
                    _ => typeof(byte),
                };
                arrays[i] = new GpuArray(Call.Text(info.name) ?? "", type, checked((int)info.count), (int)info.columns, (long)info.bytes);
            }
        }

        /// <summary>The CPU finished this result, and it was copied to the GPU.</summary>
        public bool Uploaded { get; }

        /// <summary>What there is.</summary>
        public IReadOnlyList<GpuArray> Arrays => arrays;

        internal CraterGpuResult* Use(Call call)
        {
            ThrowIfGone();
            if (handle is null) throw new GpuChainException("This result is in the memory of a plugin, which Crater cannot read. Copy it with Read() first.");
            return (CraterGpuResult*)call.Hold(handle, nameof(GpuResult));
        }

        private protected bool IsGone => isGone != 0;

        private protected void ThrowIfGone()
        {
            if (isGone != 0) throw new ObjectDisposedException(nameof(GpuResult));
        }

        private protected virtual void CopyFromPlugin(int index, Span<byte> memory) => throw new NotSupportedException();
        private protected virtual void DisposePlugin() { }

        internal int IndexOf(string name)
        {
            int at = Array.FindIndex(arrays, own => own.Name == name);
            return at >= 0 ? at : throw new InvalidInputException(
                $"the result has no {name}, only {string.Join(", ", Array.ConvertAll(arrays, own => own.Name))}");
        }

        /// <summary>Copies one array from the GPU straight into your memory.</summary>
        public void CopyTo<T>(string array, Span<T> memory) where T : unmanaged
        {
            Span<byte> bytes = MemoryMarshal.AsBytes(memory);
            if (handle is null)
            {
                ThrowIfGone();
                int index = IndexOf(array);
                if (bytes.Length < arrays[index].Bytes) throw new InvalidInputException($"{array} needs {arrays[index].Bytes} bytes, but the memory has {bytes.Length}");
                CopyFromPlugin(index, bytes.Slice(0, checked((int)arrays[index].Bytes)));
                return;
            }
            using var call = new Call();
            fixed (byte* own = bytes)
            {
                Call.Check(Native.crater_gpu_result_read_into(Use(call), (nuint)IndexOf(array), own, (nuint)bytes.Length));
            }
        }

        /// <summary>
        /// Copies one of <see cref="Arrays"/> into a buffer of another program on
        /// the same GPU, such as a game engine. Nothing goes through ordinary memory.
        /// </summary>
        /// <param name="array">The name of the array.</param>
        /// <param name="buffer">The buffer of the graphics system, as in <see cref="GpuRows"/>.</param>
        /// <param name="offset">Where the copy starts, in bytes. A multiple of 4.</param>
        /// <param name="wait">When the other program no longer needs what is in the buffer. Null when that is already so.</param>
        /// <param name="signal">Happens when the copy is there, and this method returns before. Null to wait for the copy.</param>
        public void CopyTo(string array, IntPtr buffer, long offset = 0, GpuEvent? wait = null, GpuEvent? signal = null)
        {
            if (offset < 0) throw new ArgumentOutOfRangeException(nameof(offset));
            using var call = new Call();
            CraterGpuResult* own = Use(call);
            CraterGpuEvent before = GpuEvent.From(wait), after = GpuEvent.From(signal);
            Call.Check(Native.crater_gpu_result_copy_to_buffer(own, (nuint)IndexOf(array), (void*)buffer, (ulong)offset,
                wait is null ? null : &before, signal is null ? null : &after));
        }

        /// <summary>Frees its memory on the GPU.</summary>
        public void Dispose()
        {
            if (Interlocked.Exchange(ref isGone, 1) != 0) return;
            handle?.Dispose();
            DisposePlugin();
        }
    }

    /// <summary>A result in the memory of the GPU.</summary>
    public sealed unsafe class GpuResult<T> : GpuResult
    {
        private readonly Func<Reader, T>? make;
        private readonly PluginResult<T>? plugin;

        internal GpuResult(CraterGpuResult* own, Func<Reader, T> make) : base(own) => this.make = make;

        /// <summary>A result in the memory of a <see cref="GpuPlugin"/>.</summary>
        public GpuResult(PluginResult<T> own) : base(
            (own ?? throw new ArgumentNullException(nameof(own))).Uploaded, own.Arrays) => plugin = own;

        /// <summary>What a plugin passed in, so that it finds its own results again. Null for one of Crater.</summary>
        public PluginResult<T>? Plugin
        {
            get
            {
                ThrowIfGone();
                return plugin;
            }
        }

        private bool IsOpenPlugin => plugin != null && !IsGone;

        private protected override void CopyFromPlugin(int index, Span<byte> memory) => plugin!.CopyTo(index, memory);
        private protected override void DisposePlugin() => plugin?.Dispose();

        internal static GpuResult<T>? Maybe(CraterGpuResult* own, Func<Reader, T> make) =>
            own == null ? null : new GpuResult<T>(own, make);

        /// <summary>Copies it into ordinary memory.</summary>
        public T Read()
        {
            if (Plugin is PluginResult<T> other) return other.Read();
            using var call = new Call();
            CraterResult* found;
            Call.Check(Native.crater_gpu_result_read(Use(call), &found));
            return Reader.Read(found, make!);
        }

        /// <summary>The same in the background.</summary>
        public Task<T> ReadAsync(CancellationToken cancel = default)
        {
            if (IsOpenPlugin) return plugin!.ReadAsync(cancel);
            var call = new Call(true);
            try
            {
                CraterGpuResult* own = Use(call);
                return call.Run(() =>
                {
                    CraterResult* found;
                    Call.Check(Native.crater_gpu_result_read(own, &found));
                    return Reader.Read(found, make!);
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<T>(error);
            }
        }
    }
}

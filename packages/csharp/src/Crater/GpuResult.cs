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
        internal GpuArray(string name, Type type, int count, int columns, long bytes) =>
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
        internal readonly GpuResultHandle Handle;
        private readonly GpuArray[] arrays;

        private protected GpuResult(CraterGpuResult* own)
        {
            Handle = new GpuResultHandle(own);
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

        internal CraterGpuResult* Use(Call call) => (CraterGpuResult*)call.Hold(Handle, nameof(GpuResult));

        internal int IndexOf(string name)
        {
            int at = Array.FindIndex(arrays, own => own.Name == name);
            return at >= 0 ? at : throw new InvalidInputException(
                $"the result has no {name}, only {string.Join(", ", Array.ConvertAll(arrays, own => own.Name))}");
        }

        /// <summary>Copies one array from the GPU straight into your memory.</summary>
        public void CopyTo<T>(string array, Span<T> memory) where T : unmanaged
        {
            using var call = new Call();
            Span<byte> bytes = MemoryMarshal.AsBytes(memory);
            fixed (byte* own = bytes)
            {
                Call.Check(Native.crater_gpu_result_read_into(Use(call), (nuint)IndexOf(array), own, (nuint)bytes.Length));
            }
        }

        /// <summary>Frees its memory on the GPU.</summary>
        public void Dispose() => Handle.Dispose();
    }

    /// <summary>A result in the memory of the GPU.</summary>
    public sealed unsafe class GpuResult<T> : GpuResult
    {
        private readonly Func<Reader, T> make;

        internal GpuResult(CraterGpuResult* own, Func<Reader, T> make) : base(own) => this.make = make;

        internal static GpuResult<T>? Maybe(CraterGpuResult* own, Func<Reader, T> make) =>
            own == null ? null : new GpuResult<T>(own, make);

        /// <summary>Copies it into ordinary memory.</summary>
        public T Read()
        {
            using var call = new Call();
            CraterResult* found;
            Call.Check(Native.crater_gpu_result_read(Use(call), &found));
            return Reader.Read(found, make);
        }

        /// <summary>The same in the background.</summary>
        public Task<T> ReadAsync(CancellationToken cancel = default)
        {
            var call = new Call(true);
            try
            {
                CraterGpuResult* own = Use(call);
                return call.Run(() =>
                {
                    CraterResult* found;
                    Call.Check(Native.crater_gpu_result_read(own, &found));
                    return Reader.Read(found, make);
                }, cancel);
            }
            catch (Exception error)
            {
                return call.Fail<T>(error);
            }
        }
    }
}

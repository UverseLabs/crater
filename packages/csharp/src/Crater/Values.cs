using System;
using System.Collections;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace Crater
{
    /// <summary>
    /// Numbers in the memory of Crater. Nothing is copied until you ask for it.
    /// They stay as long as this object, but no longer than the mesh or the
    /// result that they come from.
    /// </summary>
    public sealed unsafe class Values<T> : IReadOnlyList<T>, IDisposable where T : unmanaged
    {
        private readonly SafeHandle owner;
        private readonly bool isOwn;
        private readonly T* start;
        private readonly int length;

        internal Values(SafeHandle owner, void* start, long length, bool isOwn = false)
        {
            this.owner = owner;
            this.start = (T*)start;
            this.length = checked((int)length);
            this.isOwn = isOwn;
        }

        /// <summary>
        /// From an array of your own, which is not copied. The results of a
        /// <see cref="GpuPlugin"/> need these.
        /// </summary>
        public Values(T[] values)
        {
            if (values is null) throw new ArgumentNullException(nameof(values));
            var pinned = new PinnedHandle(values);
            owner = pinned;
            start = (T*)pinned.Start;
            length = values.Length;
            isOwn = true;
        }

        internal SafeHandle Owner => owner;

        /// <summary>How many there are.</summary>
        public int Length => length;

        int IReadOnlyCollection<T>.Count => length;

        /// <summary>One of them.</summary>
        public T this[int index]
        {
            get
            {
                if ((uint)index >= (uint)length) throw new IndexOutOfRangeException();
                T value = Start[index];
                GC.KeepAlive(this);
                return value;
            }
        }

        private T* Start => owner.IsClosed
            ? throw new ObjectDisposedException(null, "The mesh or the result with these values was disposed.")
            : start;

        /// <summary>
        /// All of them, without a copy. Keep this object, or the mesh or result
        /// that it comes from, for as long as you use the span.
        /// </summary>
        public ReadOnlySpan<T> Span => new ReadOnlySpan<T>(Start, length);

        /// <summary>Copies them into your memory.</summary>
        public void CopyTo(Span<T> memory)
        {
            Span.CopyTo(memory);
            GC.KeepAlive(this);
        }

        /// <summary>A copy as an array.</summary>
        public T[] ToArray()
        {
            T[] all = Span.ToArray();
            GC.KeepAlive(this);
            return all;
        }

        /// <summary>
        /// The same memory as another type, such as a vector type of your own,
        /// or <c>int</c> instead of <c>uint</c>.
        /// </summary>
        public Values<TOther> As<TOther>() where TOther : unmanaged
        {
            long bytes = (long)length * sizeof(T);
            if (bytes % sizeof(TOther) != 0)
            {
                throw new InvalidInputException($"{bytes} bytes do not divide into pieces of {sizeof(TOther)}");
            }
            return new Values<TOther>(owner, Start, bytes / sizeof(TOther), isOwn);
        }

        /// <summary>
        /// Frees the memory when these values are a whole result. It goes with
        /// the garbage collector anyway.
        /// </summary>
        public void Dispose()
        {
            if (isOwn) owner.Dispose();
        }

        /// <summary>Goes through all of them.</summary>
        public IEnumerator<T> GetEnumerator()
        {
            for (int i = 0; i < length; i++) yield return this[i];
        }

        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
    }
}

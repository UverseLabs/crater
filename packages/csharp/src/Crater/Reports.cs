using System;
using System.Collections;
using System.Collections.Generic;

namespace Crater.Reports
{
    /// <summary>
    /// A report of the engine. The classes have the names and the fields of
    /// the Rust library, which says what they mean.
    /// </summary>
    /// <remarks>
    /// Many things are one object with an array for each field: its class ends
    /// with <c>Rows</c>. In these arrays -1 stands for nothing in whole
    /// numbers, and NaN in others.
    /// </remarks>
    public abstract partial class Report
    {
        private protected Report(string type) => Type = type;

        /// <summary>The name that the Rust library has for it.</summary>
        public string Type { get; }

        internal static Report Read(Reader from)
        {
            string type = from.Text();
            return Made(type, from) ?? throw new CraterException($"Crater has a bug here, please report it: nobody knows the report {type}");
        }
    }

    /// <summary>Lists of different lengths: row <c>i</c> goes from <c>Offsets[i]</c> to <c>Offsets[i + 1]</c> in <c>Values</c>.</summary>
    public sealed class Rows<T> : Report
    {
        internal Rows(Values<long> offsets, T values) : base("Rows") => (Offsets, Values) = (offsets, values);

        /// <summary>One more than there are rows.</summary>
        public Values<long> Offsets { get; }
        /// <summary>What is in all rows.</summary>
        public T Values { get; }
    }

    /// <summary>A list with gaps.</summary>
    public sealed class Known<T> : Report
    {
        internal Known(Values<bool> isKnown, T values) : base("Known") => (IsKnown, Values) = (isKnown, values);

        /// <summary>Where there is something.</summary>
        public Values<bool> IsKnown { get; }
        /// <summary>Only what is there.</summary>
        public T Values { get; }
    }

    /// <summary>A list of a few different names.</summary>
    public sealed class Names : IReadOnlyList<string>
    {
        private readonly string[] all;

        internal Names(Values<byte> numbers, string[] all) => (Numbers, this.all) = (numbers, all);

        /// <summary>A number for each one, into <see cref="All"/>.</summary>
        public Values<byte> Numbers { get; }
        /// <summary>The different names.</summary>
        public IReadOnlyList<string> All => all;

        /// <summary>How long the list is.</summary>
        public int Length => Numbers.Length;
        int IReadOnlyCollection<string>.Count => Numbers.Length;

        /// <summary>One of them.</summary>
        public string this[int index] => all[Numbers[index]];

        /// <summary>Goes through all of them.</summary>
        public IEnumerator<string> GetEnumerator()
        {
            for (int i = 0; i < Length; i++) yield return this[i];
        }

        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
    }
}

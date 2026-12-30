using System;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Crater
{
    /// <summary>Two exact numbers.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct Double2 : IEquatable<Double2>
    {
        /// <summary>The first one.</summary>
        public readonly double X;
        /// <summary>The second one.</summary>
        public readonly double Y;

        /// <summary>From both.</summary>
        public Double2(double x, double y) => (X, Y) = (x, y);

        /// <summary>From both.</summary>
        public static implicit operator Double2((double X, double Y) from) => new Double2(from.X, from.Y);
        /// <summary>From a vector.</summary>
        public static implicit operator Double2(Vector2 from) => new Double2(from.X, from.Y);
        /// <summary>As a vector, which is less exact.</summary>
        public static explicit operator Vector2(Double2 from) => new Vector2((float)from.X, (float)from.Y);

        /// <inheritdoc/>
        public bool Equals(Double2 other) => X.Equals(other.X) && Y.Equals(other.Y);
        /// <inheritdoc/>
        public override bool Equals(object? other) => other is Double2 own && Equals(own);
        /// <inheritdoc/>
        public override int GetHashCode() => HashCode.Combine(X, Y);
        /// <inheritdoc/>
        public override string ToString() => string.Format(CultureInfo.InvariantCulture, "<{0}, {1}>", X, Y);
    }

    /// <summary>Three exact numbers: a place or a direction.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct Double3 : IEquatable<Double3>
    {
        /// <summary>Along x.</summary>
        public readonly double X;
        /// <summary>Along y.</summary>
        public readonly double Y;
        /// <summary>Along z.</summary>
        public readonly double Z;

        /// <summary>From all three.</summary>
        public Double3(double x, double y, double z) => (X, Y, Z) = (x, y, z);

        /// <summary>From all three.</summary>
        public static implicit operator Double3((double X, double Y, double Z) from) => new Double3(from.X, from.Y, from.Z);
        /// <summary>From a vector.</summary>
        public static implicit operator Double3(Vector3 from) => new Double3(from.X, from.Y, from.Z);
        /// <summary>As a vector, which is less exact.</summary>
        public static explicit operator Vector3(Double3 from) => new Vector3((float)from.X, (float)from.Y, (float)from.Z);

        /// <inheritdoc/>
        public bool Equals(Double3 other) => X.Equals(other.X) && Y.Equals(other.Y) && Z.Equals(other.Z);
        /// <inheritdoc/>
        public override bool Equals(object? other) => other is Double3 own && Equals(own);
        /// <inheritdoc/>
        public override int GetHashCode() => HashCode.Combine(X, Y, Z);
        /// <inheritdoc/>
        public override string ToString() => string.Format(CultureInfo.InvariantCulture, "<{0}, {1}, {2}>", X, Y, Z);
    }

    /// <summary>Two numbers of triangles, vertices or points that belong together.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct Pair : IEquatable<Pair>
    {
        private readonly uint first, second;

        /// <summary>From both.</summary>
        public Pair(int first, int second) => (this.first, this.second) = ((uint)first, (uint)second);

        /// <summary>The first one.</summary>
        public int First => (int)first;
        /// <summary>The second one.</summary>
        public int Second => (int)second;

        /// <summary>Takes both apart.</summary>
        public void Deconstruct(out int first, out int second) => (first, second) = (First, Second);

        /// <inheritdoc/>
        public bool Equals(Pair other) => first == other.first && second == other.second;
        /// <inheritdoc/>
        public override bool Equals(object? other) => other is Pair own && Equals(own);
        /// <inheritdoc/>
        public override int GetHashCode() => HashCode.Combine(first, second);
        /// <inheritdoc/>
        public override string ToString() => $"({first}, {second})";
    }

    /// <summary>A number for each of the three edges of a triangle.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct Int3 : IEquatable<Int3>
    {
        /// <summary>The first one.</summary>
        public readonly int X;
        /// <summary>The second one.</summary>
        public readonly int Y;
        /// <summary>The third one.</summary>
        public readonly int Z;

        /// <summary>From all three.</summary>
        public Int3(int x, int y, int z) => (X, Y, Z) = (x, y, z);

        /// <inheritdoc/>
        public bool Equals(Int3 other) => X == other.X && Y == other.Y && Z == other.Z;
        /// <inheritdoc/>
        public override bool Equals(object? other) => other is Int3 own && Equals(own);
        /// <inheritdoc/>
        public override int GetHashCode() => HashCode.Combine(X, Y, Z);
        /// <inheritdoc/>
        public override string ToString() => $"({X}, {Y}, {Z})";
    }
}

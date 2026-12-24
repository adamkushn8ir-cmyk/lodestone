using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Lodestone.Index;

/// <summary>How two vectors are compared. Whichever is used, a smaller distance always means a closer match.</summary>
public enum Metric
{
    /// <summary>The angle between two vectors, ignoring their length. The usual choice for text.</summary>
    Cosine,

    /// <summary>The dot product. For embeddings whose length carries meaning.</summary>
    DotProduct,

    /// <summary>Straight-line distance.</summary>
    Euclidean,
}

public static class VectorMath
{
    /// <summary>The dot product, taken a whole processor register of numbers at a time.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        ref var left = ref MemoryMarshal.GetReference(a);
        ref var right = ref MemoryMarshal.GetReference(b);
        var length = Math.Min(a.Length, b.Length);
        var width = Vector<float>.Count;
        var index = 0;
        var sum = 0f;

        if (Vector.IsHardwareAccelerated && length >= width * 2)
        {
            // Two running totals, so the processor can work on both at once.
            var first = Vector<float>.Zero;
            var second = Vector<float>.Zero;
            for (; index <= length - width * 2; index += width * 2)
            {
                first += Vector.LoadUnsafe(ref left, (nuint)index) * Vector.LoadUnsafe(ref right, (nuint)index);
                second += Vector.LoadUnsafe(ref left, (nuint)(index + width)) * Vector.LoadUnsafe(ref right, (nuint)(index + width));
            }
            sum = Vector.Sum(first + second);
        }

        for (; index < length; index++) sum += Unsafe.Add(ref left, index) * Unsafe.Add(ref right, index);
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float SquaredDistance(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        ref var left = ref MemoryMarshal.GetReference(a);
        ref var right = ref MemoryMarshal.GetReference(b);
        var length = Math.Min(a.Length, b.Length);
        var width = Vector<float>.Count;
        var index = 0;
        var sum = 0f;

        if (Vector.IsHardwareAccelerated && length >= width)
        {
            var total = Vector<float>.Zero;
            for (; index <= length - width; index += width)
            {
                var difference = Vector.LoadUnsafe(ref left, (nuint)index) - Vector.LoadUnsafe(ref right, (nuint)index);
                total += difference * difference;
            }
            sum = Vector.Sum(total);
        }

        for (; index < length; index++)
        {
            var difference = Unsafe.Add(ref left, index) - Unsafe.Add(ref right, index);
            sum += difference * difference;
        }
        return sum;
    }

    /// <summary>Scales a vector to length one, in place. A vector of zeros is left alone.</summary>
    public static void Normalize(Span<float> vector)
    {
        var length = MathF.Sqrt(Dot(vector, vector));
        if (length <= float.Epsilon) return;
        var scale = 1f / length;
        for (var index = 0; index < vector.Length; index++) vector[index] *= scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Distance(Metric metric, ReadOnlySpan<float> a, ReadOnlySpan<float> b) => metric switch
    {
        // Cosine vectors are stored at length one, so their dot product is the cosine itself.
        Metric.Cosine => 1f - Dot(a, b),
        Metric.DotProduct => -Dot(a, b),
        _ => SquaredDistance(a, b),
    };

    /// <summary>Turns an internal distance back into the number people expect: a similarity, or a true distance.</summary>
    public static float Score(Metric metric, float distance) => metric switch
    {
        Metric.Cosine => 1f - distance,
        Metric.DotProduct => -distance,
        _ => MathF.Sqrt(MathF.Max(0f, distance)),
    };
}

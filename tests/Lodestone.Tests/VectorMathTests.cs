using Lodestone.Index;

namespace Lodestone.Tests;

public sealed class VectorMathTests
{
    [Fact]
    public void TheFastVersions_AgreeWithTheObviousOnes_AtEveryLength()
    {
        var random = new Random(3);
        // Lengths either side of every register width, so the leftover numbers at the end are covered too.
        for (var length = 0; length <= 70; length++)
        {
            var a = Vectors.Gaussian(random, length, 1f);
            var b = Vectors.Gaussian(random, length, 1f);
            float dot = 0, squared = 0;
            for (var index = 0; index < length; index++)
            {
                dot += a[index] * b[index];
                squared += (a[index] - b[index]) * (a[index] - b[index]);
            }

            Assert.Equal(dot, VectorMath.Dot(a, b), tolerance: 1e-4f * (1 + MathF.Abs(dot)));
            Assert.Equal(squared, VectorMath.SquaredDistance(a, b), tolerance: 1e-4f * (1 + squared));
        }
    }

    [Fact]
    public void Normalizing_GivesLengthOne_AndLeavesZerosAlone()
    {
        var vector = new float[] { 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        var zeros = new float[17];

        VectorMath.Normalize(vector);
        VectorMath.Normalize(zeros);

        Assert.Equal(0.6f, vector[0], 5);
        Assert.Equal(0.8f, vector[1], 5);
        Assert.All(zeros, value => Assert.Equal(0f, value));
    }

    [Theory]
    [InlineData(Metric.Cosine)]
    [InlineData(Metric.DotProduct)]
    [InlineData(Metric.Euclidean)]
    public void ACloserVector_AlwaysHasASmallerDistance(Metric metric)
    {
        float[] query = [1, 0, 0, 0];
        float[] near = [0.9f, 0.436f, 0, 0];
        float[] far = [0, 1, 0, 0];

        Assert.True(VectorMath.Distance(metric, query, near) < VectorMath.Distance(metric, query, far));
        Assert.True(VectorMath.Score(Metric.Cosine, VectorMath.Distance(Metric.Cosine, query, query)) > 0.999f);
        Assert.Equal(5f, VectorMath.Score(Metric.Euclidean, VectorMath.Distance(Metric.Euclidean, [0, 0], [3, 4])), 4);
    }
}

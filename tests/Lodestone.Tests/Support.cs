using Lodestone.Embeddings;
using Lodestone.Index;

namespace Lodestone.Tests;

internal sealed class TemporaryFolder : IDisposable
{
    public string Path { get; } = Directory.CreateTempSubdirectory("lodestone-tests-").FullName;
    public string Sub(string name) => System.IO.Path.Combine(Path, name);
    public void Dispose() => Directory.Delete(Path, recursive: true);
}

internal static class Vectors
{
    /// <summary>Points gathered in clumps, the way real embeddings are.</summary>
    public static float[][] Clustered(int count, int dimensions, int seed = 1, int clusters = 20)
    {
        var random = new Random(seed);
        var centres = Enumerable.Range(0, clusters).Select(_ => Gaussian(random, dimensions, 1f)).ToArray();
        return [.. Enumerable.Range(0, count).Select(_ =>
        {
            var centre = centres[random.Next(clusters)];
            var point = Gaussian(random, dimensions, 0.4f);
            for (var index = 0; index < dimensions; index++) point[index] += centre[index];
            return point;
        })];
    }

    public static float[] Gaussian(Random random, int dimensions, float scale)
    {
        var point = new float[dimensions];
        for (var index = 0; index < dimensions; index++)
        {
            var u = 1.0 - random.NextDouble();
            point[index] = (float)(Math.Sqrt(-2.0 * Math.Log(u)) * Math.Cos(2.0 * Math.PI * random.NextDouble())) * scale;
        }
        return point;
    }

    public static HnswIndex Index(float[][] vectors, Metric metric = Metric.Cosine, HnswOptions? options = null)
    {
        var index = new HnswIndex(vectors[0].Length, metric, options);
        foreach (var vector in vectors) index.Add(vector);
        return index;
    }

    /// <summary>The share of the true nearest neighbours that the index also returned.</summary>
    public static double Recall(HnswIndex index, float[][] queries, int k, int efSearch, Func<int, bool>? filter = null)
    {
        var found = 0;
        var possible = 0;
        foreach (var query in queries)
        {
            var truth = index.SearchExact(query, k, filter).Select(hit => hit.Node).ToHashSet();
            possible += truth.Count;
            found += index.Search(query, k, efSearch, filter).Count(hit => truth.Contains(hit.Node));
        }
        return found / (double)possible;
    }
}

/// <summary>
/// Stands in for the real model in tests that are not about the model: each word adds to a slot
/// picked by its letters, so texts sharing words land close together.
/// </summary>
internal sealed class WordCountEmbedder : IEmbedder
{
    public string Name => "word-count";
    public int Dimensions => 384;
    public int Calls { get; private set; }

    public float[][] Embed(IReadOnlyList<string> texts)
    {
        Calls++;
        return [.. texts.Select(text =>
        {
            var vector = new float[Dimensions];
            foreach (var word in text.ToLowerInvariant().Split([' ', '.', ',', '?', '!'], StringSplitOptions.RemoveEmptyEntries))
            {
                var slot = 0;
                foreach (var letter in word) slot = (slot * 31 + letter) % Dimensions;
                vector[slot] += 1f;
            }
            VectorMath.Normalize(vector);
            return vector;
        })];
    }

    public void Dispose() { }
}

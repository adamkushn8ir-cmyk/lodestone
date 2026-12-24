using Lodestone.Index;

namespace Lodestone.Tests;

public sealed class HnswIndexTests
{
    private static readonly float[][] Data = Vectors.Clustered(4_000, 32);
    private static readonly float[][] Queries = Vectors.Clustered(100, 32, seed: 99);

    [Theory]
    [InlineData(Metric.Cosine, 0.95)]
    [InlineData(Metric.Euclidean, 0.95)]
    // With a plain dot product a long vector can beat a nearer short one, which this kind of graph
    // handles less well. It works, with a lower bar.
    [InlineData(Metric.DotProduct, 0.85)]
    public void TheIndex_FindsNearlyAllOfTheTrueNearestNeighbours(Metric metric, double atLeast)
    {
        var index = Vectors.Index(Data, metric);

        var recall = Vectors.Recall(index, Queries, k: 10, efSearch: 64);

        Assert.True(recall >= atLeast, $"Recall was {recall:P1}.");
    }

    [Fact]
    public void LookingHarder_FindsMore()
    {
        // A deliberately sparse graph, so a quick search has something to miss.
        var index = Vectors.Index(Data, options: new HnswOptions { M = 6, EfConstruction = 30 });

        var quick = Vectors.Recall(index, Queries, k: 10, efSearch: 10);
        var careful = Vectors.Recall(index, Queries, k: 10, efSearch: 400);

        Assert.True(careful >= quick + 0.03 && careful >= 0.9, $"Careful {careful:P1}, quick {quick:P1}.");
    }

    [Fact]
    public void AStoredVector_IsItsOwnNearestNeighbour()
    {
        var index = Vectors.Index(Data);

        for (var node = 0; node < Data.Length; node += 97)
        {
            var nearest = index.Search(Data[node], k: 1, efSearch: 64)[0];
            Assert.Equal(node, nearest.Node);
            Assert.True(index.Score(nearest.Distance) > 0.9999f);
        }
    }

    [Fact]
    public void Results_ComeClosestFirst_AndNeverMoreThanAskedFor()
    {
        var index = Vectors.Index(Data);

        var hits = index.Search(Queries[0], k: 25, efSearch: 100);

        Assert.Equal(25, hits.Count);
        Assert.Equal(hits.OrderBy(hit => hit.Distance).Select(hit => hit.Node), hits.Select(hit => hit.Node));
        Assert.Equal(25, hits.Select(hit => hit.Node).Distinct().Count());
    }

    [Fact]
    public void TheGraph_IsWellFormed()
    {
        var index = Vectors.Index(Data);

        Assert.Empty(index.FindProblems());
    }

    [Fact]
    public void ARemovedVector_IsNeverReturned_ButItsNeighboursStillAre()
    {
        var index = Vectors.Index(Data);
        var before = index.Search(Queries[0], k: 10, efSearch: 100);
        var gone = before.Take(5).Select(hit => hit.Node).ToHashSet();

        foreach (var node in gone) Assert.True(index.Remove(node));

        var after = index.Search(Queries[0], k: 10, efSearch: 100);
        Assert.False(index.Remove(gone.First()));
        Assert.Equal(Data.Length - 5, index.LiveCount);
        Assert.DoesNotContain(after, hit => gone.Contains(hit.Node));
        Assert.Equal(before.Skip(5).Select(hit => hit.Node), after.Take(5).Select(hit => hit.Node));
        Assert.True(Vectors.Recall(index, Queries, k: 10, efSearch: 64) >= 0.95);
    }

    [Theory]
    [InlineData(2)]     // half pass
    [InlineData(50)]    // one in fifty passes
    public void AFilter_OnlyLetsMatchingVectorsThrough_AndStillFindsTheNearestOfThem(int keepOneIn)
    {
        var index = Vectors.Index(Data);
        bool Allowed(int node) => node % keepOneIn == 0;

        var hits = index.Search(Queries[1], k: 10, efSearch: 64, Allowed);

        Assert.Equal(10, hits.Count);
        Assert.All(hits, hit => Assert.True(Allowed(hit.Node)));
        Assert.True(Vectors.Recall(index, Queries, k: 10, efSearch: 64, Allowed) >= 0.9);
    }

    [Fact]
    public void ASavedIndex_AnswersExactlyAsBefore_AndCanKeepGrowing()
    {
        var index = Vectors.Index(Data);
        index.Remove(7);
        using var stream = new MemoryStream();
        index.Save(stream);
        stream.Position = 0;

        var loaded = HnswIndex.Load(stream);

        Assert.Equal(index.NodeCount, loaded.NodeCount);
        Assert.Equal(index.LiveCount, loaded.LiveCount);
        Assert.True(loaded.IsRemoved(7));
        foreach (var query in Queries.Take(20)) Assert.Equal(index.Search(query, 10, 64), loaded.Search(query, 10, 64));

        var added = loaded.Add(Queries[5]);
        Assert.Equal(added, loaded.Search(Queries[5], 1, 64)[0].Node);
        Assert.Empty(loaded.FindProblems());
    }

    [Theory]
    [InlineData(0)]         // the first byte
    [InlineData(5_000)]     // somewhere inside the vectors
    public void ADamagedFile_IsRefused_NotQuietlyLoaded(int position)
    {
        using var stream = new MemoryStream();
        Vectors.Index(Data[..500]).Save(stream);
        var bytes = stream.ToArray();
        var cutShort = bytes[..(bytes.Length / 2)];
        bytes[position] ^= 0x40;

        Assert.Throws<InvalidDataException>(() => HnswIndex.Load(new MemoryStream(bytes)));
        Assert.Throws<InvalidDataException>(() => HnswIndex.Load(new MemoryStream(cutShort)));
    }

    [Fact]
    public void BuildingTwice_GivesTheSameIndex()
    {
        var first = Vectors.Index(Data[..1_000]);
        var second = Vectors.Index(Data[..1_000]);

        foreach (var query in Queries.Take(20)) Assert.Equal(first.Search(query, 10, 32), second.Search(query, 10, 32));
    }

    [Fact]
    public void ManySearchesAtOnce_GiveTheSameAnswersAsOneAtATime()
    {
        var index = Vectors.Index(Data);
        var expected = Queries.Select(query => index.Search(query, 10, 64)).ToArray();

        var actual = new List<Neighbor>[Queries.Length * 20];
        Parallel.For(0, actual.Length, new ParallelOptions { MaxDegreeOfParallelism = 8 }, run => actual[run] = index.Search(Queries[run % Queries.Length], 10, 64));

        for (var run = 0; run < actual.Length; run++) Assert.Equal(expected[run % Queries.Length], actual[run]);
    }

    [Fact]
    public void SmallAndEmptyIndexes_BehaveSensibly()
    {
        var index = new HnswIndex(3);
        Assert.Empty(index.Search([1, 0, 0], 5));
        Assert.Empty(index.SearchExact([1, 0, 0], 5));

        index.Add([1, 0, 0]);
        index.Add([0, 1, 0]);

        Assert.Equal([0, 1], index.Search([0.9f, 0.1f, 0], 5).Select(hit => hit.Node));
        Assert.Throws<ArgumentException>(() => index.Add([1, 2]));
        Assert.Throws<ArgumentException>(() => index.Search([1, 2], 5));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search([1, 0, 0], 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new HnswIndex(3, options: new HnswOptions { M = 1 }));
    }
}

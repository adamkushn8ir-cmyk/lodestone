using Lodestone.Collections;

namespace Lodestone.Tests;

public sealed class CollectionTests
{
    private static readonly CollectionOptions Options = new() { Dimensions = 8 };
    private static readonly float[][] Data = Vectors.Clustered(300, 8, seed: 5);

    private static Document Doc(int number, string? kind = null) =>
        new($"doc-{number}", Data[number], $"text {number}", kind is null ? null : new Dictionary<string, string> { ["kind"] = kind, ["number"] = number.ToString() });

    private static string[] Ids(VectorCollection collection, float[] query, int k = 5) =>
        [.. collection.Search(new SearchRequest { Vector = query, K = k, Exact = true }).Select(hit => hit.Id)];

    [Fact]
    public void Documents_CanBeAddedFoundReplacedAndDeleted()
    {
        using var folder = new TemporaryFolder();
        using var collection = VectorCollection.Create("docs", folder.Sub("docs"), Options);
        collection.Upsert([.. Enumerable.Range(0, 50).Select(number => Doc(number, "old"))]);

        var top = collection.Search(new SearchRequest { Vector = Data[7], K = 1 })[0];
        collection.Upsert([new Document("doc-7", Data[200], "replaced")]);
        var deleted = collection.Delete("doc-8");

        Assert.Equal(("doc-7", "text 7", "old"), (top.Id, top.Text, top.Metadata!["kind"]));
        Assert.True(top.Score > 0.999f);
        Assert.Equal(49, collection.Count);
        Assert.Equal("replaced", collection.Get("doc-7")!.Text);
        Assert.NotEqual("doc-7", collection.Search(new SearchRequest { Vector = Data[7], K = 1 })[0].Id);
        Assert.True(deleted);
        Assert.False(collection.Delete("doc-8"));
        Assert.Null(collection.Get("doc-8"));
    }

    [Fact]
    public void EverythingWritten_IsStillThereAfterReopening()
    {
        using var folder = new TemporaryFolder();
        string[] before;
        using (var collection = VectorCollection.Create("docs", folder.Sub("docs"), Options))
        {
            collection.Upsert([.. Enumerable.Range(0, 100).Select(number => Doc(number, "a"))]);
            collection.Snapshot();
            // After the snapshot: these live only in the change log until the next one.
            collection.Upsert([.. Enumerable.Range(100, 50).Select(number => Doc(number, "b"))]);
            collection.Delete("doc-3");
            collection.Upsert([new Document("doc-4", Data[250], "changed")]);
            before = Ids(collection, Data[120], 20);
        }

        using var reopened = VectorCollection.Open("docs", folder.Sub("docs"));

        Assert.Equal(149, reopened.Count);
        Assert.Equal(before, Ids(reopened, Data[120], 20));
        Assert.Null(reopened.Get("doc-3"));
        Assert.Equal("changed", reopened.Get("doc-4")!.Text);
        Assert.Equal("b", reopened.Get("doc-120")!.Metadata!["kind"]);
    }

    [Fact]
    public void AWriteCutShortByACrash_IsDropped_AndEverythingBeforeItSurvives()
    {
        using var folder = new TemporaryFolder();
        using (var collection = VectorCollection.Create("docs", folder.Sub("docs"), Options))
        {
            collection.Upsert([.. Enumerable.Range(0, 20).Select(number => Doc(number))]);
        }
        // Chop the end off the log, as if the power went while the last document was being written.
        var log = Path.Combine(folder.Sub("docs"), "log.bin");
        var bytes = File.ReadAllBytes(log);
        File.WriteAllBytes(log, bytes[..^11]);

        using (var recovered = VectorCollection.Open("docs", folder.Sub("docs")))
        {
            Assert.Equal(19, recovered.Count);
            Assert.NotNull(recovered.Get("doc-18"));
            Assert.Null(recovered.Get("doc-19"));
            recovered.Upsert([Doc(19)]);
        }

        // The log carried on cleanly from the last good record.
        using var again = VectorCollection.Open("docs", folder.Sub("docs"));
        Assert.Equal(20, again.Count);
        Assert.NotNull(again.Get("doc-19"));
    }

    [Fact]
    public void ACrashBetweenSavingASnapshotAndEmptyingTheLog_DoesNotApplyChangesTwice()
    {
        using var folder = new TemporaryFolder();
        var log = Path.Combine(folder.Sub("docs"), "log.bin");
        string[] expected;
        using (var collection = VectorCollection.Create("docs", folder.Sub("docs"), Options))
        {
            collection.Upsert([.. Enumerable.Range(0, 30).Select(number => Doc(number))]);
            collection.Delete("doc-5");
            File.Copy(log, log + ".kept");
            collection.Snapshot();
            expected = Ids(collection, Data[10], 29);
        }
        // Put the old log back: the snapshot already holds every change in it.
        File.Move(log + ".kept", log, overwrite: true);

        using var reopened = VectorCollection.Open("docs", folder.Sub("docs"));

        Assert.Equal(29, reopened.Count);
        // Replaying the old log on top would have left 30 replaced documents behind, not the one deletion.
        Assert.Equal(1, reopened.Stats().RemovedAwaitingCleanup);
        Assert.Equal(expected, Ids(reopened, Data[10], 29));
    }

    [Fact]
    public void AFilter_ReturnsOnlyMatchingDocuments_EvenWhenVeryFewMatch()
    {
        using var folder = new TemporaryFolder();
        using var collection = VectorCollection.Create("docs", folder.Sub("docs"), Options);
        collection.Upsert([.. Enumerable.Range(0, 300).Select(number => Doc(number, number % 100 == 0 ? "rare" : number % 2 == 0 ? "even" : "odd"))]);

        var even = collection.Search(new SearchRequest { Vector = Data[1], K = 10, Filter = new Dictionary<string, string> { ["kind"] = "even" } });
        var rare = collection.Search(new SearchRequest { Vector = Data[1], K = 10, Filter = new Dictionary<string, string> { ["kind"] = "rare" } });
        var both = collection.Search(new SearchRequest { Vector = Data[1], K = 10, Filter = new Dictionary<string, string> { ["kind"] = "rare", ["number"] = "200" } });
        var none = collection.Search(new SearchRequest { Vector = Data[1], K = 10, Filter = new Dictionary<string, string> { ["kind"] = "missing" } });

        Assert.Equal(10, even.Count);
        Assert.All(even, hit => Assert.Equal("even", hit.Metadata!["kind"]));
        Assert.Equal(["doc-0", "doc-100", "doc-200"], rare.Select(hit => hit.Id).Order());
        Assert.Equal("doc-200", Assert.Single(both).Id);
        Assert.Empty(none);
    }

    [Fact]
    public void ASnapshot_ClearsOutDeletedDocumentsForGood()
    {
        using var folder = new TemporaryFolder();
        using var collection = VectorCollection.Create("docs", folder.Sub("docs"), Options);
        collection.Upsert([.. Enumerable.Range(0, 100).Select(number => Doc(number))]);
        for (var number = 0; number < 40; number++) collection.Delete($"doc-{number}");
        var before = Ids(collection, Data[60], 20);

        Assert.Equal(40, collection.Stats().RemovedAwaitingCleanup);
        collection.Snapshot();

        Assert.Equal(0, collection.Stats().RemovedAwaitingCleanup);
        Assert.Equal(60, collection.Count);
        Assert.Equal(before, Ids(collection, Data[60], 20));
        Assert.Equal(0, collection.Stats().LogBytes);
    }

    [Fact]
    public void ABatchWithOneBadDocument_SavesNoneOfIt()
    {
        using var folder = new TemporaryFolder();
        using var collection = VectorCollection.Create("docs", folder.Sub("docs"), Options);

        var wrongSize = Assert.Throws<ArgumentException>(() => collection.Upsert([Doc(1), new Document("short", [1, 2, 3])]));
        Assert.Throws<ArgumentException>(() => collection.Upsert([Doc(1), new Document("nan", [float.NaN, 0, 0, 0, 0, 0, 0, 0])]));
        Assert.Throws<ArgumentException>(() => collection.Upsert([new Document(" ", Data[0])]));
        Assert.Throws<ArgumentException>(() => collection.Search(new SearchRequest { Vector = [1, 2, 3] }));

        Assert.Contains("'short'", wrongSize.Message);
        Assert.Equal(0, collection.Count);
        Assert.Equal(0, collection.Stats().LogBytes);
    }

    [Fact]
    public async Task SearchesKeepWorking_WhileDocumentsAreBeingWritten()
    {
        using var folder = new TemporaryFolder();
        using var collection = VectorCollection.Create("docs", folder.Sub("docs"), Options);
        collection.Upsert([.. Enumerable.Range(0, 50).Select(number => Doc(number))]);
        using var stop = new CancellationTokenSource();
        var searches = new int[4];

        // Each reader gets a thread of its own, so they are searching for real while the writes happen.
        var readers = Enumerable.Range(0, 4).Select(reader => Task.Factory.StartNew(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                var hits = collection.Search(new SearchRequest { Vector = Data[(reader * 31 + searches[reader]) % 300], K = 5 });
                Assert.Equal(5, hits.Count);
                Assert.All(hits, hit => Assert.NotNull(hit.Text));
                Interlocked.Increment(ref searches[reader]);
            }
        }, TaskCreationOptions.LongRunning)).ToArray();

        bool AllPast(int[] counts) => searches.Select((count, reader) => Volatile.Read(ref searches[reader]) > counts[reader]).All(passed => passed);
        Assert.True(SpinWait.SpinUntil(() => AllPast([0, 0, 0, 0]), TimeSpan.FromSeconds(30)));

        var during = (int[])searches.Clone();
        for (var number = 50; number < 300; number++)
        {
            collection.Upsert([Doc(number)]);
            if (number % 40 == 0) collection.Delete($"doc-{number - 30}");
            if (number % 90 == 0) collection.Snapshot();
        }
        var afterWrites = (int[])searches.Clone();
        Assert.True(SpinWait.SpinUntil(() => AllPast(afterWrites), TimeSpan.FromSeconds(30)));
        stop.Cancel();
        await Task.WhenAll(readers);

        // Searches were not shut out while the 250 writes went through.
        Assert.True(afterWrites.Sum() > during.Sum(), "No search finished while documents were being written.");
        Assert.Equal(294, collection.Count);
    }

    [Fact]
    public void ALargeLog_IsFoldedIntoASnapshotWithoutBeingAsked()
    {
        using var folder = new TemporaryFolder();
        using var collection = VectorCollection.Create("docs", folder.Sub("docs"), Options with { SnapshotAfterLogBytes = 2_000 });

        collection.Upsert([.. Enumerable.Range(0, 100).Select(number => Doc(number))]);

        Assert.Equal(0, collection.Stats().LogBytes);
        Assert.True(collection.Stats().SnapshotBytes > 0);
    }
}

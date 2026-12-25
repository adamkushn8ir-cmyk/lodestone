using Lodestone.Index;

namespace Lodestone.Collections;

/// <summary>One searchable item: a vector, with the text and labels that came with it.</summary>
public sealed record Document(string Id, float[] Vector, string? Text = null, IReadOnlyDictionary<string, string>? Metadata = null);

/// <param name="Score">
/// How good the match is. By meaning: how alike the vectors are. By words: the BM25 score. By both: a
/// blend of how alike the vectors are and how much of the question's wording the document has, where
/// 1 would be the same meaning with every word.
/// </param>
/// <param name="MeaningRank">Where the document came when ranked by meaning, from 1. Unset if it did not make that list.</param>
/// <param name="WordsRank">Where it came when ranked by its words, from 1. Unset if it shares no word with the question.</param>
/// <param name="Matched">Where in the text the question's words appear. Filled in for a search by words or by both.</param>
public sealed record SearchHit(string Id, float Score, string? Text, IReadOnlyDictionary<string, string>? Metadata, int? MeaningRank = null, int? WordsRank = null, IReadOnlyList<Lodestone.Text.TextSpan>? Matched = null);

/// <summary>What a search goes by.</summary>
public enum SearchMode
{
    /// <summary>How close the meaning is: nearest vectors.</summary>
    Meaning,

    /// <summary>Which documents use the question's words, with rare words counting most.</summary>
    Words,

    /// <summary>Both, with a document ranked highly by either rising to the top.</summary>
    Both,
}

public sealed record SearchRequest
{
    /// <summary>The question as a vector. Not needed when searching by words alone.</summary>
    public float[] Vector { get; init; } = [];

    /// <summary>The question as text. Needed when searching by words, or by both.</summary>
    public string? Text { get; init; }

    public SearchMode Mode { get; init; } = SearchMode.Meaning;

    /// <summary>
    /// In a search by both, how much meaning counts against words: 1 is meaning alone, 0 is words
    /// alone. Left unset, the collection's usual balance is used.
    /// </summary>
    public float? MeaningWeight { get; init; }
    public int K { get; init; } = 10;

    /// <summary>Higher is more accurate and slower. Left unset, the collection's default is used.</summary>
    public int? EfSearch { get; init; }

    /// <summary>Only documents whose metadata has every one of these values can be returned.</summary>
    public IReadOnlyDictionary<string, string>? Filter { get; init; }

    /// <summary>Compare with every document instead of using the index. Slow, and always right.</summary>
    public bool Exact { get; init; }
}

public sealed record CollectionOptions
{
    public required int Dimensions { get; init; }
    public Metric Metric { get; init; } = Metric.Cosine;
    public HnswOptions Index { get; init; } = new();
    public int DefaultEfSearch { get; init; } = 64;

    /// <summary>Once the change log is this big, it is folded into a fresh snapshot.</summary>
    public long SnapshotAfterLogBytes { get; init; } = 64L * 1024 * 1024;

    /// <summary>
    /// Wait for each write to reach the disk itself, not just the operating system. Safe against
    /// power loss, and much slower. Without it a write survives the program crashing but may not
    /// survive the machine losing power.
    /// </summary>
    public bool SyncEveryWrite { get; init; }
}

/// <param name="Words">How many different words the collection can be searched by.</param>
public sealed record CollectionStats(string Name, int Documents, int Dimensions, Metric Metric, int RemovedAwaitingCleanup, long LogBytes, long SnapshotBytes, int Words = 0);

using Lodestone.Index;

namespace Lodestone.Collections;

/// <summary>One searchable item: a vector, with the text and labels that came with it.</summary>
public sealed record Document(string Id, float[] Vector, string? Text = null, IReadOnlyDictionary<string, string>? Metadata = null);

public sealed record SearchHit(string Id, float Score, string? Text, IReadOnlyDictionary<string, string>? Metadata);

public sealed record SearchRequest
{
    public required float[] Vector { get; init; }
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

public sealed record CollectionStats(string Name, int Documents, int Dimensions, Metric Metric, int RemovedAwaitingCleanup, long LogBytes, long SnapshotBytes);

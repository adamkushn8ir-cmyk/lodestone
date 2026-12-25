namespace Lodestone.Server;

public sealed record CreateCollectionRequest(int? Dimensions, string? Metric, int? M, int? EfConstruction);

public sealed record DocumentInput(string? Id, string? Text, float[]? Vector, Dictionary<string, string>? Metadata);

public sealed record UpsertRequest(List<DocumentInput>? Documents);

/// <param name="Mode">"meaning" (the default), "words" or "both".</param>
public sealed record SearchInput(string? Text, float[]? Vector, int? K, int? EfSearch, Dictionary<string, string>? Filter, bool? Exact, bool? Compare, string? Mode = null, float? MeaningWeight = null);

/// <param name="Matched">Start and length of each of the question's words in the text.</param>
public sealed record HitOutput(string Id, float Score, string? Text, IReadOnlyDictionary<string, string>? Metadata, int? MeaningRank = null, int? WordsRank = null, int[][]? Matched = null);

/// <param name="EmbedMs">Time spent turning the question into a vector. Zero when a vector was sent.</param>
/// <param name="SearchMs">Time spent finding the nearest documents.</param>
/// <param name="Comparison">Filled in when the request asked to be checked against comparing with every document.</param>
public sealed record SearchOutput(List<HitOutput> Hits, double EmbedMs, double SearchMs, int Documents, ComparisonOutput? Comparison, string Mode = "meaning");

public sealed record ComparisonOutput(double ExactMs, int SameAsExact, int Of);

public sealed record ErrorOutput(string Error);

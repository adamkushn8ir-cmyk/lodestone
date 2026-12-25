using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using Lodestone.Collections;
using Lodestone.Embeddings;

namespace Lodestone.Bench;

/// <summary>
/// Measures how good the answers are, not how fast: on a benchmark where people have marked which
/// documents answer which question, how often does each way of searching bring those documents back?
///
///   python scripts/get-benchmark.py scifact benchmarks/scifact
///   dotnet run -c Release --project bench/Lodestone.Bench -- quality benchmarks/scifact [--weights 0.3,0.5,0.7] [--out results.json]
/// </summary>
public static class Quality
{
    private const int K = 10;
    private const int Batch = 64;

    public static async Task<int> RunAsync(string[] args)
    {
        if (args.Length < 1 || !Directory.Exists(args[0]))
        {
            Console.Error.WriteLine("Usage: quality <benchmark folder> [--weights 0.3,0.5,0.7] [--out results.json]");
            return 1;
        }
        var folder = args[0];
        var output = Option("--out");
        // By both, at each of these balances between meaning and words. Left out, the usual balance alone.
        float?[] weights = Option("--weights") is { } list
            ? [.. list.Split(',').Select(weight => (float?)float.Parse(weight, CultureInfo.InvariantCulture))]
            : [null];
        string? Option(string flag) => Array.IndexOf(args, flag) is var at and >= 0 && at + 1 < args.Length ? args[at + 1] : null;

        var corpus = ReadLines(Path.Combine(folder, "corpus.jsonl"));
        var queries = ReadLines(Path.Combine(folder, "queries.jsonl"));
        var answers = ReadAnswers(Path.Combine(folder, "answers.tsv"));
        Console.WriteLine($"{Path.GetFileName(Path.GetFullPath(folder))}: {corpus.Count:N0} documents, {queries.Count:N0} questions");

        using var embedder = await MiniLmEmbedder.LoadAsync(log: Console.WriteLine);
        var vectors = Embed(embedder, corpus, Path.Combine(folder, "vectors.f32"));

        var directory = Path.Combine(Path.GetTempPath(), "lodestone-quality-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var collection = VectorCollection.Create("benchmark", directory, new CollectionOptions { Dimensions = embedder.Dimensions });
            var clock = Stopwatch.StartNew();
            for (var start = 0; start < corpus.Count; start += 1000)
            {
                collection.Upsert([.. Enumerable.Range(start, Math.Min(1000, corpus.Count - start)).Select(index => new Document(corpus[index].Id, vectors[index], corpus[index].Text))]);
            }
            Console.WriteLine($"Indexed in {clock.Elapsed.TotalSeconds:F1} s\n");

            var questionVectors = embedder.Embed([.. queries.Select(query => query.Text)]);
            Console.WriteLine("  search by   right answer in top 10   nDCG@10   ms a search");

            var rows = new List<object>();
            var runs = new List<(string Name, SearchMode Mode, float? Weight)> { ("words", SearchMode.Words, null), ("meaning", SearchMode.Meaning, null) };
            foreach (var weight in weights)
                runs.Add((weight is null ? "both" : string.Create(CultureInfo.InvariantCulture, $"both {weight:F2}"), SearchMode.Both, weight));

            foreach (var (name, mode, weight) in runs)
            {
                double found = 0, gain = 0, asked = 0;
                var searching = new Stopwatch();
                for (var index = 0; index < queries.Count; index++)
                {
                    if (!answers.TryGetValue(queries[index].Id, out var right)) continue;
                    var request = new SearchRequest { Vector = questionVectors[index], Text = queries[index].Text, Mode = mode, MeaningWeight = weight, K = K };
                    searching.Start();
                    var hits = collection.Search(request);
                    searching.Stop();

                    asked++;
                    if (hits.Any(hit => right.ContainsKey(hit.Id))) found++;
                    gain += Ndcg(hits, right);
                }
                var ms = searching.Elapsed.TotalMilliseconds / asked;
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  {name,-9}   {100 * found / asked,21:F1}%   {gain / asked,7:F3}   {ms,11:F2}"));
                rows.Add(new { mode = mode.ToString().ToLowerInvariant(), meaningWeight = mode == SearchMode.Both ? weight ?? VectorCollection.UsualMeaningWeight : (float?)null, rightAnswerInTop10 = found / asked, ndcgAt10 = gain / asked, msPerSearch = ms });
            }

            if (output is not null)
            {
                File.WriteAllText(output, JsonSerializer.Serialize(
                    new { benchmark = Path.GetFileName(Path.GetFullPath(folder)), documents = corpus.Count, questions = queries.Count, model = embedder.Name, results = rows },
                    new JsonSerializerOptions { WriteIndented = true }));
            }
            return 0;
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>
    /// The usual score for these benchmarks. A right answer counts for more the higher it is placed,
    /// and the total is given as a share of the best any ordering could have scored.
    /// </summary>
    private static double Ndcg(List<SearchHit> hits, Dictionary<string, int> right)
    {
        double actual = 0;
        for (var rank = 0; rank < hits.Count; rank++)
        {
            if (right.TryGetValue(hits[rank].Id, out var worth)) actual += worth / Math.Log2(rank + 2);
        }
        double ideal = 0;
        var best = right.Values.OrderDescending().Take(K).ToArray();
        for (var rank = 0; rank < best.Length; rank++) ideal += best[rank] / Math.Log2(rank + 2);
        return ideal == 0 ? 0 : actual / ideal;
    }

    /// <summary>Embedding a large corpus takes minutes, so the vectors are kept beside it for next time.</summary>
    private static float[][] Embed(MiniLmEmbedder embedder, List<Line> corpus, string cache)
    {
        var vectors = new float[corpus.Count][];
        var size = embedder.Dimensions * sizeof(float);
        if (File.Exists(cache) && new FileInfo(cache).Length == (long)corpus.Count * size)
        {
            using var stream = File.OpenRead(cache);
            for (var index = 0; index < corpus.Count; index++)
            {
                vectors[index] = new float[embedder.Dimensions];
                stream.ReadExactly(MemoryMarshal.AsBytes(vectors[index].AsSpan()));
            }
            Console.WriteLine("Vectors read from " + cache);
            return vectors;
        }

        var clock = Stopwatch.StartNew();
        for (var start = 0; start < corpus.Count; start += Batch)
        {
            var count = Math.Min(Batch, corpus.Count - start);
            var embedded = embedder.Embed([.. corpus.Skip(start).Take(count).Select(line => line.Text)]);
            embedded.CopyTo(vectors, start);
            Console.Write($"\rEmbedding: {start + count:N0} of {corpus.Count:N0}, {(start + count) / clock.Elapsed.TotalSeconds:N0} a second   ");
        }
        Console.WriteLine();

        using (var stream = File.Create(cache))
        {
            foreach (var vector in vectors) stream.Write(MemoryMarshal.AsBytes(vector.AsSpan()));
        }
        return vectors;
    }

    private static List<Line> ReadLines(string path)
    {
        var lines = new List<Line>();
        foreach (var line in File.ReadLines(path))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            lines.Add(JsonSerializer.Deserialize<Line>(line, JsonSerializerOptions.Web)!);
        }
        return lines;
    }

    /// <summary>Question id → the documents that answer it, and how well (1, or 2 for the best).</summary>
    private static Dictionary<string, Dictionary<string, int>> ReadAnswers(string path)
    {
        var answers = new Dictionary<string, Dictionary<string, int>>(StringComparer.Ordinal);
        foreach (var line in File.ReadLines(path).Skip(1))
        {
            var parts = line.Split('\t');
            if (parts.Length < 3 || !int.TryParse(parts[2], CultureInfo.InvariantCulture, out var worth) || worth <= 0) continue;
            if (!answers.TryGetValue(parts[0], out var right)) answers[parts[0]] = right = new Dictionary<string, int>(StringComparer.Ordinal);
            right[parts[1]] = worth;
        }
        return answers;
    }

    private sealed record Line(string Id, string Text);
}

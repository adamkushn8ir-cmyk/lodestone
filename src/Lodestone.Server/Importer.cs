using System.Diagnostics;
using System.Text.Json;
using Lodestone.Collections;
using Lodestone.Embeddings;

namespace Lodestone.Server;

/// <summary>
/// Fills a collection from a file with one JSON document per line:
/// <c>{ "id": "...", "text": "...", "metadata": { ... } }</c>.
/// Run it while the server is stopped, because one program at a time owns the data folder.
/// </summary>
public static class Importer
{
    private const int Batch = 256;

    public static async Task<int> RunAsync(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: import <collection> <file.jsonl> [--data <folder>] [--limit <n>]");
            return 1;
        }

        var (name, file) = (args[0], args[1]);
        var data = Option("--data") ?? "data";
        var limit = int.TryParse(Option("--limit"), out var parsed) ? parsed : int.MaxValue;
        if (!File.Exists(file))
        {
            Console.Error.WriteLine($"File not found: {file}");
            return 1;
        }

        using var database = new Database(data);
        var collection = database.Find(name) ?? database.Create(name, new CollectionOptions { Dimensions = EmbedderProvider.Dimensions });
        using var embedder = await MiniLmEmbedder.LoadAsync(log: Console.WriteLine);

        var clock = Stopwatch.StartNew();
        var imported = 0;
        var batch = new List<DocumentInput>(Batch);
        foreach (var line in File.ReadLines(file))
        {
            if (imported + batch.Count >= limit) break;
            if (string.IsNullOrWhiteSpace(line)) continue;
            var document = JsonSerializer.Deserialize<DocumentInput>(line, JsonSerializerOptions.Web);
            if (document?.Id is null || string.IsNullOrWhiteSpace(document.Text)) continue;
            batch.Add(document);
            if (batch.Count == Batch) Flush();
        }
        Flush();
        collection.Snapshot();
        Console.WriteLine($"\n{imported:N0} documents in {clock.Elapsed.TotalSeconds:F0} s. '{name}' now holds {collection.Count:N0}.");
        return 0;

        void Flush()
        {
            if (batch.Count == 0) return;
            var vectors = embedder.Embed([.. batch.Select(document => document.Text!)]);
            collection.Upsert([.. batch.Select((document, index) => new Document(document.Id!, vectors[index], document.Text, document.Metadata))]);
            imported += batch.Count;
            batch.Clear();
            Console.Write($"\r{imported:N0} documents, {imported / clock.Elapsed.TotalSeconds:N0} a second   ");
        }

        string? Option(string flag)
        {
            var index = Array.IndexOf(args, flag);
            return index >= 0 && index + 1 < args.Length ? args[index + 1] : null;
        }
    }
}

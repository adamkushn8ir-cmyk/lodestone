using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Lodestone.Index;

// Measures how often the index finds the true nearest neighbours, and how fast, against comparing
// with every vector. Vectors come from a file of raw floats, or are made up if none is given.
//
//   dotnet run -c Release --project bench/Lodestone.Bench -- [--collection data/wikipedia | --vectors file.f32 --dimensions 384] [--count 100000] [--queries 1000] [--out results.json]

if (args is ["quality", ..]) return await Lodestone.Bench.Quality.RunAsync(args[1..]);

var options = new Dictionary<string, string>();
for (var index = 0; index + 1 < args.Length; index += 2) options[args[index].TrimStart('-')] = args[index + 1];
int Int(string name, int fallback) => options.TryGetValue(name, out var value) ? int.Parse(value, CultureInfo.InvariantCulture) : fallback;

var dimensions = Int("dimensions", 128);
var count = Int("count", 100_000);
var queryCount = Int("queries", 1_000);
var k = Int("k", 10);
var m = Int("m", 16);
var efConstruction = Int("ef-construction", 200);

float[][] all;
string source;
if (options.TryGetValue("collection", out var folder))
{
    // A collection Lodestone has already built: measure on the vectors you actually search.
    folder = Path.GetFullPath(folder);
    using var collection = Lodestone.Collections.VectorCollection.Open(Path.GetFileName(folder), folder);
    dimensions = collection.Options.Dimensions;
    var stored = collection.CopyVectors();
    count = Math.Min(count, stored.Count - queryCount);
    // Shuffled, so the queries held back are spread across the whole collection.
    var order = Enumerable.Range(0, stored.Count).ToArray();
    new Random(7).Shuffle(order);
    all = order.Take(count + queryCount).Select(position => stored[position]).ToArray();
    source = $"the {Path.GetFileName(folder)} collection";
}
else if (options.TryGetValue("vectors", out var file))
{
    var bytes = File.ReadAllBytes(file);
    var available = bytes.Length / sizeof(float) / dimensions;
    count = Math.Min(count, available - queryCount);
    all = new float[count + queryCount][];
    for (var row = 0; row < all.Length; row++)
    {
        all[row] = new float[dimensions];
        Buffer.BlockCopy(bytes, row * dimensions * sizeof(float), all[row], 0, dimensions * sizeof(float));
    }
    source = Path.GetFileName(file);
}
else
{
    // Made-up data in clumps, because real embeddings clump and evenly spread points are unrealistically hard.
    var random = new Random(7);
    var centres = Enumerable.Range(0, 200).Select(_ => Gaussian(random, dimensions, 1f)).ToArray();
    all = Enumerable.Range(0, count + queryCount).Select(_ =>
    {
        var centre = centres[random.Next(centres.Length)];
        var point = Gaussian(random, dimensions, 0.35f);
        for (var index = 0; index < dimensions; index++) point[index] += centre[index];
        return point;
    }).ToArray();
    source = "synthetic clusters";
}

// The last vectors are held back as queries, so no query is ever sitting in the index.
var queries = all[count..];
var vectors = all[..count];

Console.WriteLine($"{count:N0} vectors of {dimensions} numbers from {source}, {queries.Length:N0} queries, top {k}");

var index0 = new HnswIndex(dimensions, Metric.Cosine, new HnswOptions { M = m, EfConstruction = efConstruction });
var clock = Stopwatch.StartNew();
foreach (var vector in vectors) index0.Add(vector);
var buildSeconds = clock.Elapsed.TotalSeconds;
Console.WriteLine($"Built in {buildSeconds:F1} s ({count / buildSeconds:N0} vectors a second)");

clock.Restart();
var truth = queries.Select(query => index0.SearchExact(query, k).Select(hit => hit.Node).ToHashSet()).ToArray();
var exactMs = clock.Elapsed.TotalMilliseconds / queries.Length;
Console.WriteLine($"Comparing with every vector: {exactMs:F2} ms a query ({1000 / exactMs:N0} a second)");
Console.WriteLine();
Console.WriteLine("  efSearch   recall@{0}   ms/query   queries/s   speed-up", k);

var rows = new List<object>();
foreach (var ef in new[] { 10, 20, 40, 80, 160, 320 })
{
    foreach (var query in queries.Take(100)) index0.Search(query, k, ef);

    clock.Restart();
    var found = 0;
    for (var query = 0; query < queries.Length; query++)
    {
        foreach (var hit in index0.Search(queries[query], k, ef))
        {
            if (truth[query].Contains(hit.Node)) found++;
        }
    }
    var ms = clock.Elapsed.TotalMilliseconds / queries.Length;
    var recall = found / (double)(queries.Length * k);
    Console.WriteLine($"  {ef,8}   {recall,9:F4}   {ms,8:F3}   {1000 / ms,9:N0}   {exactMs / ms,7:F0}x");
    rows.Add(new { efSearch = ef, recall, msPerQuery = ms, queriesPerSecond = 1000 / ms, speedUp = exactMs / ms });
}

if (options.TryGetValue("out", out var output))
{
    File.WriteAllText(output, JsonSerializer.Serialize(
        new { source, count, dimensions, queries = queries.Length, k, m, efConstruction, buildSeconds, exactMsPerQuery = exactMs, cores = Environment.ProcessorCount, results = rows },
        new JsonSerializerOptions { WriteIndented = true }));
}

return 0;

static float[] Gaussian(Random random, int dimensions, float scale)
{
    var point = new float[dimensions];
    for (var index = 0; index < dimensions; index++)
    {
        var u = 1.0 - random.NextDouble();
        var v = random.NextDouble();
        point[index] = (float)(Math.Sqrt(-2.0 * Math.Log(u)) * Math.Cos(2.0 * Math.PI * v)) * scale;
    }
    return point;
}

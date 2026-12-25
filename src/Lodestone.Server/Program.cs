using System.Diagnostics;
using System.Text.Json;
using Lodestone.Collections;
using Lodestone.Embeddings;
using Lodestone.Index;
using Lodestone.Server;

if (args is ["import", ..])
{
    return await Importer.RunAsync(args[1..]);
}

var builder = WebApplication.CreateBuilder(args);
// Works from any folder: the address has a default, and the page is built into the program.
if (string.IsNullOrEmpty(builder.Configuration["urls"])) builder.WebHost.UseUrls("http://localhost:5070");
builder.Services.AddSingleton(services => new Database(services.GetRequiredService<IConfiguration>()["Lodestone:DataDirectory"] ?? "data"));
builder.Services.AddSingleton(services =>
{
    var log = services.GetRequiredService<ILogger<EmbedderProvider>>();
    return new EmbedderProvider(async () => await MiniLmEmbedder.LoadAsync(log: message => log.LogInformation("{Message}", message)));
});
builder.Services.ConfigureHttpJsonOptions(json =>
{
    json.SerializerOptions.DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull;
    // "cosine", not 0.
    json.SerializerOptions.Converters.Add(new System.Text.Json.Serialization.JsonStringEnumConverter(System.Text.Json.JsonNamingPolicy.CamelCase));
});

var app = builder.Build();
const int LargestBatch = 1_000;

// Mistakes in a request are answered with what was wrong, not with a stack trace.
app.Use(async (context, next) =>
{
    try
    {
        await next(context);
    }
    catch (Exception exception) when (exception is ArgumentException or InvalidOperationException or JsonException or BadHttpRequestException)
    {
        context.Response.StatusCode = exception is InvalidOperationException ? StatusCodes.Status409Conflict : StatusCodes.Status400BadRequest;
        await context.Response.WriteAsJsonAsync(new ErrorOutput(exception.Message));
    }
});

var apiKey = app.Configuration["Lodestone:ApiKey"];
if (!string.IsNullOrEmpty(apiKey))
{
    app.Use(async (context, next) =>
    {
        if (context.Request.Path.StartsWithSegments("/api") && context.Request.Headers.Authorization != $"Bearer {apiKey}")
        {
            context.Response.StatusCode = StatusCodes.Status401Unauthorized;
            await context.Response.WriteAsJsonAsync(new ErrorOutput("Send the API key as 'Authorization: Bearer <key>'."));
            return;
        }
        await next(context);
    });
}

app.MapGet("/", () => Results.Content(Page.Html, "text/html; charset=utf-8"));

var api = app.MapGroup("/api");

api.MapGet("/collections", (Database database) => database.List().Select(name => database.Find(name)!.Stats()));

api.MapPut("/collections/{name}", (string name, CreateCollectionRequest? request, Database database) =>
{
    if (database.Find(name) is not null) return Results.Conflict(new ErrorOutput($"Collection '{name}' already exists."));
    var metric = Metric.Cosine;
    if (request?.Metric is { } wanted && !Enum.TryParse(wanted, ignoreCase: true, out metric))
        throw new ArgumentException("metric must be cosine, dotProduct or euclidean.");

    var defaults = new HnswOptions();
    var collection = database.Create(name, new CollectionOptions
    {
        Dimensions = request?.Dimensions ?? EmbedderProvider.Dimensions,
        Metric = metric,
        Index = new HnswOptions { M = request?.M ?? defaults.M, EfConstruction = request?.EfConstruction ?? defaults.EfConstruction },
    });
    return Results.Created($"/api/collections/{name}", collection.Stats());
});

api.MapGet("/collections/{name}", (string name, Database database) =>
    database.Find(name) is { } collection ? Results.Ok(collection.Stats()) : NoCollection(name));

api.MapDelete("/collections/{name}", (string name, Database database) =>
    database.Drop(name) ? Results.NoContent() : NoCollection(name));

api.MapPost("/collections/{name}/snapshot", (string name, Database database) =>
{
    if (database.Find(name) is not { } collection) return NoCollection(name);
    collection.Snapshot();
    return Results.Ok(collection.Stats());
});

api.MapPost("/collections/{name}/documents", async (string name, UpsertRequest request, Database database, EmbedderProvider embedder, CancellationToken cancellation) =>
{
    if (database.Find(name) is not { } collection) return NoCollection(name);
    var inputs = request.Documents ?? [];
    if (inputs.Count is 0 or > LargestBatch) throw new ArgumentException($"Send between 1 and {LargestBatch:N0} documents at a time.");

    // Documents that arrive as text are embedded here; ones that bring their own vector are kept as they are.
    var needVectors = new List<int>();
    for (var index = 0; index < inputs.Count; index++)
    {
        if (string.IsNullOrWhiteSpace(inputs[index].Id)) throw new ArgumentException($"Document {index + 1} has no id.");
        if (inputs[index].Vector is not null) continue;
        if (string.IsNullOrWhiteSpace(inputs[index].Text)) throw new ArgumentException($"Document '{inputs[index].Id}' needs text or a vector.");
        needVectors.Add(index);
    }

    var vectors = inputs.Select(input => input.Vector).ToArray();
    if (needVectors.Count > 0)
    {
        RequireEmbedderSize(collection);
        var embedded = await embedder.EmbedAsync([.. needVectors.Select(index => inputs[index].Text!)], cancellation);
        for (var index = 0; index < needVectors.Count; index++) vectors[needVectors[index]] = embedded[index];
    }

    collection.Upsert([.. inputs.Select((input, index) => new Document(input.Id!, vectors[index]!, input.Text, input.Metadata))]);
    return Results.Ok(new { upserted = inputs.Count, documents = collection.Count });
});

api.MapGet("/collections/{name}/documents/{id}", (string name, string id, Database database) =>
{
    if (database.Find(name) is not { } collection) return NoCollection(name);
    return collection.Get(id) is { } document
        ? Results.Ok(new DocumentInput(document.Id, document.Text, document.Vector, document.Metadata?.ToDictionary()))
        : Results.NotFound(new ErrorOutput($"There is no document '{id}'."));
});

api.MapDelete("/collections/{name}/documents/{id}", (string name, string id, Database database) =>
{
    if (database.Find(name) is not { } collection) return NoCollection(name);
    return collection.Delete(id) ? Results.NoContent() : Results.NotFound(new ErrorOutput($"There is no document '{id}'."));
});

api.MapPost("/collections/{name}/search", async (string name, SearchInput input, Database database, EmbedderProvider embedder, CancellationToken cancellation) =>
{
    if (database.Find(name) is not { } collection) return NoCollection(name);
    if (input.Vector is null && string.IsNullOrWhiteSpace(input.Text)) throw new ArgumentException("Send text or a vector to search for.");

    var mode = SearchMode.Meaning;
    if (input.Mode is { } asked && !Enum.TryParse(asked, ignoreCase: true, out mode)) throw new ArgumentException("mode must be meaning, words or both.");
    if (mode != SearchMode.Meaning && string.IsNullOrWhiteSpace(input.Text)) throw new ArgumentException("Searching by words needs the question as text.");

    // A search by words alone never needs the embedding model.
    var clock = Stopwatch.StartNew();
    var vector = input.Vector;
    var embedded = false;
    if (vector is null && mode != SearchMode.Words)
    {
        RequireEmbedderSize(collection);
        vector = (await embedder.EmbedAsync([input.Text!], cancellation))[0];
        embedded = true;
    }
    var embedMs = embedded ? clock.Elapsed.TotalMilliseconds : 0;

    var request = new SearchRequest { Vector = vector ?? [], Text = input.Text, Mode = mode, MeaningWeight = input.MeaningWeight, K = input.K ?? 10, EfSearch = input.EfSearch, Filter = input.Filter, Exact = input.Exact ?? false };
    clock.Restart();
    var hits = collection.Search(request);
    var searchMs = clock.Elapsed.TotalMilliseconds;

    // Words are always matched against every document, so only a search that goes by meaning has anything to check.
    ComparisonOutput? comparison = null;
    if (input.Compare == true && !request.Exact && mode != SearchMode.Words)
    {
        clock.Restart();
        var exact = collection.Search(request with { Exact = true });
        var exactMs = clock.Elapsed.TotalMilliseconds;
        var truth = exact.Select(hit => hit.Id).ToHashSet(StringComparer.Ordinal);
        comparison = new ComparisonOutput(exactMs, hits.Count(hit => truth.Contains(hit.Id)), exact.Count);
    }

    return Results.Ok(new SearchOutput(
        [.. hits.Select(hit => new HitOutput(hit.Id, hit.Score, hit.Text, hit.Metadata, hit.MeaningRank, hit.WordsRank, hit.Matched?.Select(span => new[] { span.Start, span.Length }).ToArray()))],
        embedMs, searchMs, collection.Count, comparison, mode.ToString().ToLowerInvariant()));
});

app.Lifetime.ApplicationStopping.Register(() => app.Services.GetRequiredService<Database>().Dispose());
app.Run();
return 0;

static IResult NoCollection(string name) => Results.NotFound(new ErrorOutput($"There is no collection '{name}'."));

static void RequireEmbedderSize(VectorCollection collection)
{
    if (collection.Options.Dimensions != EmbedderProvider.Dimensions)
        throw new ArgumentException($"This collection holds vectors of {collection.Options.Dimensions} numbers, so text cannot be embedded for it. Send vectors instead.");
}

public partial class Program;

internal static class Page
{
    /// <summary>Where the page says the shared look goes. The look itself is one file, house.css.</summary>
    private const string HouseStyleMarker = "/*! house.css */";

    public static readonly string Html = Read("index.html").Replace(HouseStyleMarker, Read("house.css"), StringComparison.Ordinal);

    private static string Read(string file)
    {
        using var stream = typeof(Page).Assembly.GetManifestResourceStream("Lodestone.Server." + file)
            ?? throw new InvalidOperationException($"The search page is missing {file} from this build.");
        using var reader = new StreamReader(stream);
        return reader.ReadToEnd();
    }
}

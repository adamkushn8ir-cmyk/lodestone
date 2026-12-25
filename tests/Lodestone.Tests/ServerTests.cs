using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Lodestone.Embeddings;
using Lodestone.Server;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace Lodestone.Tests;

public sealed class ServerTests : IDisposable
{
    private readonly TemporaryFolder _folder = new();
    private readonly WordCountEmbedder _embedder = new();
    private readonly List<IDisposable> _started = [];

    /// <summary>The real server, on a throwaway data folder, with a stand-in for the embedding model.</summary>
    private HttpClient Start(string? apiKey = null)
    {
        var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(host =>
        {
            host.UseSetting("Lodestone:DataDirectory", _folder.Path);
            host.UseSetting("Lodestone:ApiKey", apiKey ?? "");
            host.ConfigureServices(services =>
            {
                services.RemoveAll<EmbedderProvider>();
                services.AddSingleton(new EmbedderProvider(() => Task.FromResult<IEmbedder>(_embedder)));
            });
        });
        _started.Add(factory);
        return factory.CreateClient();
    }

    public void Dispose()
    {
        foreach (var started in _started) started.Dispose();
        _folder.Dispose();
    }

    private static object Docs(params (string Id, string Text, string Topic)[] documents) =>
        new { documents = documents.Select(document => new { id = document.Id, text = document.Text, metadata = new { topic = document.Topic } }) };

    private static async Task<JsonElement> Json(HttpResponseMessage response) => await response.Content.ReadFromJsonAsync<JsonElement>();

    private static async Task<string[]> Search(HttpClient client, object request) =>
        [.. (await Json(await client.PostAsJsonAsync("/api/collections/notes/search", request))).GetProperty("hits").EnumerateArray().Select(hit => hit.GetProperty("id").GetString()!)];

    [Fact]
    public async Task TextGoesIn_AndTheClosestTextComesBackOut()
    {
        var client = Start();
        var created = await client.PutAsJsonAsync("/api/collections/notes", new { });
        var added = await client.PostAsJsonAsync("/api/collections/notes/documents", Docs(
            ("serve", "how to hit a tennis serve", "tennis"),
            ("bread", "how to bake sourdough bread", "food"),
            ("volley", "tennis volley drills at the net", "tennis")));

        var response = await client.PostAsJsonAsync("/api/collections/notes/search", new { text = "tennis serve", k = 2, compare = true });
        var body = await Json(response);

        Assert.Equal(HttpStatusCode.Created, created.StatusCode);
        Assert.Equal(3, (await Json(added)).GetProperty("documents").GetInt32());
        Assert.Equal("serve", body.GetProperty("hits")[0].GetProperty("id").GetString());
        Assert.Equal("tennis", body.GetProperty("hits")[0].GetProperty("metadata").GetProperty("topic").GetString());
        Assert.Equal(2, body.GetProperty("comparison").GetProperty("sameAsExact").GetInt32());
        Assert.Equal(["bread"], await Search(client, new { text = "tennis serve bread", filter = new { topic = "food" } }));
    }

    [Fact]
    public async Task ADocument_CanBeReadReplacedAndDeleted()
    {
        var client = Start();
        await client.PutAsJsonAsync("/api/collections/notes", new { });
        await client.PostAsJsonAsync("/api/collections/notes/documents", Docs(("a", "first version", "x")));
        await client.PostAsJsonAsync("/api/collections/notes/documents", Docs(("a", "second version", "x")));

        var read = await Json(await client.GetAsync("/api/collections/notes/documents/a"));
        var deleted = await client.DeleteAsync("/api/collections/notes/documents/a");
        var gone = await client.GetAsync("/api/collections/notes/documents/a");

        Assert.Equal("second version", read.GetProperty("text").GetString());
        Assert.Equal(384, read.GetProperty("vector").GetArrayLength());
        Assert.Equal(HttpStatusCode.NoContent, deleted.StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, gone.StatusCode);
        Assert.Equal(0, (await Json(await client.GetAsync("/api/collections/notes"))).GetProperty("documents").GetInt32());
    }

    [Fact]
    public async Task YourOwnVectors_WorkWithoutTheEmbeddingModel()
    {
        var client = Start();
        await client.PutAsJsonAsync("/api/collections/notes", new { dimensions = 3, metric = "euclidean" });
        await client.PostAsJsonAsync("/api/collections/notes/documents", new
        {
            documents = new[] { new { id = "x", vector = new[] { 1f, 0, 0 } }, new { id = "y", vector = new[] { 0f, 1, 0 } } },
        });

        var nearest = await Search(client, new { vector = new[] { 0.1f, 0.9f, 0 }, k = 1 });
        var asText = await client.PostAsJsonAsync("/api/collections/notes/search", new { text = "hello" });

        Assert.Equal(["y"], nearest);
        Assert.Equal(0, _embedder.Calls);
        Assert.Equal(HttpStatusCode.BadRequest, asText.StatusCode);
        Assert.Contains("Send vectors instead", (await Json(asText)).GetProperty("error").GetString());
    }

    [Fact]
    public async Task DocumentsSurviveARestart()
    {
        var first = Start();
        await first.PutAsJsonAsync("/api/collections/notes", new { });
        await first.PostAsJsonAsync("/api/collections/notes/documents", Docs(("serve", "how to hit a tennis serve", "tennis")));
        _started[0].Dispose();

        var second = Start();

        Assert.Equal(["serve"], await Search(second, new { text = "tennis serve" }));
        var collections = await Json(await second.GetAsync("/api/collections"));
        Assert.Equal("notes", collections[0].GetProperty("name").GetString());
    }

    [Theory]
    [InlineData("PUT", "/api/collections/Bad Name", "{}", HttpStatusCode.BadRequest, "lower-case")]
    [InlineData("PUT", "/api/collections/other", """{ "metric": "manhattan" }""", HttpStatusCode.BadRequest, "metric must be")]
    [InlineData("PUT", "/api/collections/notes", "{}", HttpStatusCode.Conflict, "already exists")]
    [InlineData("GET", "/api/collections/missing", null, HttpStatusCode.NotFound, "no collection 'missing'")]
    [InlineData("POST", "/api/collections/notes/documents", """{ "documents": [] }""", HttpStatusCode.BadRequest, "between 1 and")]
    [InlineData("POST", "/api/collections/notes/documents", """{ "documents": [{ "id": "a" }] }""", HttpStatusCode.BadRequest, "needs text or a vector")]
    [InlineData("POST", "/api/collections/notes/documents", """{ "documents": [{ "text": "no id" }] }""", HttpStatusCode.BadRequest, "has no id")]
    [InlineData("POST", "/api/collections/notes/documents", """{ "documents": [{ "id": "a", "vector": [1, 2] }] }""", HttpStatusCode.BadRequest, "384")]
    [InlineData("POST", "/api/collections/notes/search", "{}", HttpStatusCode.BadRequest, "text or a vector")]
    [InlineData("POST", "/api/collections/notes/search", """{ "text": "x", "k": 0 }""", HttpStatusCode.BadRequest, "k must be")]
    public async Task AMistake_GetsAPlainReason(string method, string path, string? json, HttpStatusCode status, string reason)
    {
        var client = Start();
        await client.PutAsJsonAsync("/api/collections/notes", new { });

        var request = new HttpRequestMessage(new HttpMethod(method), path);
        if (json is not null) request.Content = new StringContent(json, System.Text.Encoding.UTF8, "application/json");
        var response = await client.SendAsync(request);

        Assert.Equal(status, response.StatusCode);
        Assert.Contains(reason, (await Json(response)).GetProperty("error").GetString());
    }

    [Fact]
    public async Task WithAnApiKeySet_TheApiNeedsIt_AndThePageDoesNot()
    {
        var client = Start(apiKey: "let-me-in");

        var refused = await client.GetAsync("/api/collections");
        var page = await client.GetAsync("/");
        client.DefaultRequestHeaders.Authorization = new("Bearer", "let-me-in");
        var allowed = await client.GetAsync("/api/collections");

        Assert.Equal(HttpStatusCode.Unauthorized, refused.StatusCode);
        Assert.Contains("<title>Lodestone</title>", await page.Content.ReadAsStringAsync());
        Assert.Equal(HttpStatusCode.OK, allowed.StatusCode);
    }

    [Fact]
    public async Task ThePage_CarriesTheSharedLook()
    {
        var page = await Start().GetStringAsync("/");

        Assert.Contains("--surface-1:#071d16", page);
        Assert.Contains("class=\"hs-bar\"", page);
        Assert.DoesNotContain("/*! house.css */", page);
    }

    [Fact]
    public async Task ASearchByWords_FindsAnExactCode_WithoutUsingTheModel()
    {
        var client = Start();
        await client.PutAsJsonAsync("/api/collections/notes", new { });
        await client.PostAsJsonAsync("/api/collections/notes/documents", Docs(
            ("invoice", "Invoice INV-2041 covers court hire in March.", "money"),
            ("lesson", "Junior lessons are on Saturday mornings.", "coaching")));
        var callsBefore = _embedder.Calls;

        var body = await Json(await client.PostAsJsonAsync("/api/collections/notes/search", new { text = "inv-2041", mode = "words" }));

        var hit = body.GetProperty("hits").EnumerateArray().Single();
        Assert.Equal("invoice", hit.GetProperty("id").GetString());
        Assert.Equal(1, hit.GetProperty("wordsRank").GetInt32());
        Assert.Equal([8, 3], hit.GetProperty("matched")[0].EnumerateArray().Select(number => number.GetInt32()));
        Assert.Equal("words", body.GetProperty("mode").GetString());
        Assert.Equal(0, body.GetProperty("embedMs").GetDouble());
        Assert.Equal(callsBefore, _embedder.Calls);
    }

    [Fact]
    public async Task ASearchByBoth_SaysWhereEachResultCameInEachRanking()
    {
        var client = Start();
        await client.PutAsJsonAsync("/api/collections/notes", new { });
        await client.PostAsJsonAsync("/api/collections/notes/documents", Docs(
            ("serve", "how to hit a tennis serve", "tennis"),
            ("bread", "how to bake sourdough bread", "food")));

        var body = await Json(await client.PostAsJsonAsync("/api/collections/notes/search", new { text = "tennis serve", mode = "both", compare = true }));
        var allMeaning = await Json(await client.PostAsJsonAsync("/api/collections/notes/search", new { text = "tennis serve", mode = "both", meaningWeight = 1 }));
        var byMeaning = await Json(await client.PostAsJsonAsync("/api/collections/notes/search", new { text = "tennis serve" }));
        var tooMuch = await client.PostAsJsonAsync("/api/collections/notes/search", new { text = "tennis serve", mode = "both", meaningWeight = 3 });

        var top = body.GetProperty("hits")[0];
        Assert.Equal(("serve", 1, 1), (top.GetProperty("id").GetString(), top.GetProperty("meaningRank").GetInt32(), top.GetProperty("wordsRank").GetInt32()));
        Assert.InRange(top.GetProperty("score").GetSingle(), 0.5f, 1f);
        Assert.Equal(2, body.GetProperty("comparison").GetProperty("sameAsExact").GetInt32());
        // With all the weight on meaning, the blend is the plain search by meaning.
        Assert.Equal(byMeaning.GetProperty("hits")[0].GetProperty("score").GetSingle(), allMeaning.GetProperty("hits")[0].GetProperty("score").GetSingle(), 4);
        Assert.Equal(HttpStatusCode.BadRequest, tooMuch.StatusCode);
    }

    [Fact]
    public async Task AModeThatDoesNotExist_OrWordsWithNoText_IsRefusedWithTheReason()
    {
        var client = Start();
        await client.PutAsJsonAsync("/api/collections/notes", new { });

        var unknown = await client.PostAsJsonAsync("/api/collections/notes/search", new { text = "tennis", mode = "vibes" });
        var noText = await client.PostAsJsonAsync("/api/collections/notes/search", new { vector = new float[384], mode = "both" });

        Assert.Equal(HttpStatusCode.BadRequest, unknown.StatusCode);
        Assert.Contains("meaning, words or both", (await Json(unknown)).GetProperty("error").GetString());
        Assert.Equal(HttpStatusCode.BadRequest, noText.StatusCode);
    }
}

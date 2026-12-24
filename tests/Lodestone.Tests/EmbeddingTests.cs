using System.Text.Json;
using Lodestone.Embeddings;
using Lodestone.Index;

namespace Lodestone.Tests;

/// <summary>Loads the real model once for every test that needs it. The first run downloads it.</summary>
public sealed class ModelFixture : IAsyncLifetime
{
    public MiniLmEmbedder Embedder { get; private set; } = null!;
    public WordPieceTokenizer Tokenizer { get; private set; } = null!;

    public async Task InitializeAsync()
    {
        Embedder = await MiniLmEmbedder.LoadAsync();
        Tokenizer = WordPieceTokenizer.FromFile(Path.Combine(MiniLmEmbedder.DefaultDirectory, "vocab.txt"));
    }

    public Task DisposeAsync()
    {
        Embedder.Dispose();
        return Task.CompletedTask;
    }
}

public sealed class EmbeddingTests(ModelFixture model) : IClassFixture<ModelFixture>
{
    private sealed record Reference(string Text, long[] Ids, float[] Vector);

    /// <summary>What the model's own Python tooling produces for some awkward texts.</summary>
    private static readonly Reference[] References = JsonSerializer.Deserialize<Reference[]>(
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "minilm-reference.json")), JsonSerializerOptions.Web)!;

    [Fact]
    public void TheTokenizer_CutsTextExactlyAsTheReferenceOneDoes()
    {
        Assert.Equal(13, References.Length);
        foreach (var reference in References)
        {
            Assert.Equal(reference.Ids, model.Tokenizer.Encode(reference.Text, MiniLmEmbedder.MaximumTokens));
        }
    }

    [Fact]
    public void Vectors_MatchTheReferenceImplementation()
    {
        var vectors = model.Embedder.Embed([.. References.Select(reference => reference.Text)]);

        for (var index = 0; index < References.Length; index++)
        {
            var similarity = VectorMath.Dot(vectors[index], References[index].Vector);
            Assert.True(similarity > 0.9999f, $"'{References[index].Text}' came out {similarity:F5} like the reference.");
            Assert.Equal(1f, VectorMath.Dot(vectors[index], vectors[index]), 4);
        }
    }

    [Fact]
    public void ATextEmbeddedInABatch_GetsTheSameVectorAsOnItsOwn()
    {
        string[] texts = ["Short.", "A much longer sentence, so that the short one beside it has to be padded out.", "Why is the sky blue?"];

        var together = model.Embedder.Embed(texts);

        for (var index = 0; index < texts.Length; index++)
        {
            Assert.True(VectorMath.Dot(together[index], model.Embedder.Embed(texts[index])) > 0.9999f);
        }
    }

    [Fact]
    public void TextsThatMeanSimilarThings_EndUpClose_EvenWithNoWordsInCommon()
    {
        var question = model.Embedder.Embed("How do I get better at hitting the ball back when my opponent serves?");
        var tennis = model.Embedder.Embed("Tips for improving your return of serve in tennis.");
        var cooking = model.Embedder.Embed("Simmer the onions gently until they turn golden.");

        Assert.True(VectorMath.Dot(question, tennis) > 0.5f);
        Assert.True(VectorMath.Dot(question, cooking) < 0.2f);
    }
}

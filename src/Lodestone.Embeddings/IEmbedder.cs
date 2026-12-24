namespace Lodestone.Embeddings;

/// <summary>Turns text into vectors, so that texts with similar meanings end up close together.</summary>
public interface IEmbedder : IDisposable
{
    string Name { get; }
    int Dimensions { get; }

    /// <summary>One vector per text, each of length one.</summary>
    float[][] Embed(IReadOnlyList<string> texts);
}

public static class EmbedderExtensions
{
    public static float[] Embed(this IEmbedder embedder, string text) => embedder.Embed([text])[0];
}

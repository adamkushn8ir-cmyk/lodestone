using Lodestone.Embeddings;

namespace Lodestone.Server;

/// <summary>Loads the embedding model the first time text needs embedding, and lets one request use it at a time.</summary>
public sealed class EmbedderProvider(Func<Task<IEmbedder>> load) : IAsyncDisposable
{
    private readonly SemaphoreSlim _gate = new(1, 1);
    private IEmbedder? _embedder;

    public const int Dimensions = 384;

    public async Task<float[][]> EmbedAsync(IReadOnlyList<string> texts, CancellationToken cancellation)
    {
        await _gate.WaitAsync(cancellation);
        try
        {
            _embedder ??= await load();
            // The model uses every core by itself, so running two texts side by side would only slow both.
            return await Task.Run(() => _embedder.Embed(texts), cancellation);
        }
        finally
        {
            _gate.Release();
        }
    }

    public async ValueTask DisposeAsync()
    {
        await _gate.WaitAsync();
        _embedder?.Dispose();
    }
}

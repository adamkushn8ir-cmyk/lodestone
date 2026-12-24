using System.Security.Cryptography;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Lodestone.Embeddings;

/// <summary>
/// Runs all-MiniLM-L6-v2, a small open sentence-embedding model, on this machine. The model is
/// about 90 MB and is fetched from Hugging Face the first time it is needed, then kept on disk.
/// Nothing is sent anywhere when text is embedded.
/// </summary>
public sealed class MiniLmEmbedder : IEmbedder
{
    public const int MaximumTokens = 256;
    private const int BatchSize = 32;
    private const string Source = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/";

    // The exact files this was tested with. A download that differs is thrown away.
    private static readonly (string Name, string Path, string Sha256)[] Files =
    [
        ("model.onnx", "onnx/model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
        ("vocab.txt", "vocab.txt", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"),
    ];

    private readonly InferenceSession _session;
    private readonly WordPieceTokenizer _tokenizer;

    private MiniLmEmbedder(InferenceSession session, WordPieceTokenizer tokenizer)
    {
        _session = session;
        _tokenizer = tokenizer;
    }

    public string Name => "all-MiniLM-L6-v2";
    public int Dimensions => 384;

    /// <summary>Where the model is kept: LODESTONE_MODEL_DIR if set, otherwise a folder in the user's cache.</summary>
    public static string DefaultDirectory =>
        Environment.GetEnvironmentVariable("LODESTONE_MODEL_DIR") is { Length: > 0 } configured
            ? configured
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData, Environment.SpecialFolderOption.Create), "lodestone", "all-MiniLM-L6-v2");

    public static async Task<MiniLmEmbedder> LoadAsync(string? directory = null, Action<string>? log = null, CancellationToken cancellation = default)
    {
        directory ??= DefaultDirectory;
        Directory.CreateDirectory(directory);
        foreach (var file in Files) await EnsureAsync(directory, file, log, cancellation);

        var options = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL, IntraOpNumThreads = Environment.ProcessorCount };
        return new MiniLmEmbedder(
            new InferenceSession(Path.Combine(directory, "model.onnx"), options),
            WordPieceTokenizer.FromFile(Path.Combine(directory, "vocab.txt")));
    }

    private static async Task EnsureAsync(string directory, (string Name, string Path, string Sha256) file, Action<string>? log, CancellationToken cancellation)
    {
        var path = Path.Combine(directory, file.Name);
        if (File.Exists(path) && await HashAsync(path, cancellation) == file.Sha256) return;

        log?.Invoke($"Downloading {file.Name} for the embedding model…");
        var temporary = path + ".downloading";
        using (var http = new HttpClient { Timeout = TimeSpan.FromMinutes(10) })
        await using (var source = await http.GetStreamAsync(Source + file.Path, cancellation))
        await using (var target = File.Create(temporary))
        {
            await source.CopyToAsync(target, cancellation);
        }

        if (await HashAsync(temporary, cancellation) != file.Sha256)
        {
            File.Delete(temporary);
            throw new InvalidDataException($"{file.Name} did not match the expected file, so it was not kept.");
        }
        File.Move(temporary, path, overwrite: true);
    }

    private static async Task<string> HashAsync(string path, CancellationToken cancellation)
    {
        await using var stream = File.OpenRead(path);
        return Convert.ToHexStringLower(await SHA256.HashDataAsync(stream, cancellation));
    }

    public float[][] Embed(IReadOnlyList<string> texts)
    {
        var vectors = new float[texts.Count][];
        var encoded = new long[texts.Count][];
        for (var index = 0; index < texts.Count; index++) encoded[index] = _tokenizer.Encode(texts[index], MaximumTokens);

        // Texts of similar length go through together, so short ones are not padded out to the longest.
        var order = Enumerable.Range(0, texts.Count).OrderBy(index => encoded[index].Length).ToArray();
        for (var start = 0; start < order.Length; start += BatchSize)
        {
            var batch = order.AsSpan(start, Math.Min(BatchSize, order.Length - start));
            var longest = encoded[batch[^1]].Length;
            var ids = new DenseTensor<long>([batch.Length, longest]);
            var mask = new DenseTensor<long>([batch.Length, longest]);
            var types = new DenseTensor<long>([batch.Length, longest]);
            for (var row = 0; row < batch.Length; row++)
            {
                var tokens = encoded[batch[row]];
                for (var column = 0; column < tokens.Length; column++)
                {
                    ids[row, column] = tokens[column];
                    mask[row, column] = 1;
                }
            }

            using var results = _session.Run(
            [
                NamedOnnxValue.CreateFromTensor("input_ids", ids),
                NamedOnnxValue.CreateFromTensor("attention_mask", mask),
                NamedOnnxValue.CreateFromTensor("token_type_ids", types),
            ]);
            var hidden = results[0].AsTensor<float>().ToDenseTensor().Buffer.Span;

            for (var row = 0; row < batch.Length; row++)
            {
                // The text's vector is the average of its tokens' vectors, leaving padding out.
                var length = encoded[batch[row]].Length;
                var vector = new float[Dimensions];
                for (var token = 0; token < length; token++)
                {
                    var from = hidden.Slice((row * longest + token) * Dimensions, Dimensions);
                    for (var index = 0; index < Dimensions; index++) vector[index] += from[index];
                }
                Lodestone.Index.VectorMath.Normalize(vector);
                vectors[batch[row]] = vector;
            }
        }
        return vectors;
    }

    public void Dispose() => _session.Dispose();
}

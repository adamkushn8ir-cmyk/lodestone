using System.Globalization;
using System.Text;

namespace Lodestone.Embeddings;

/// <summary>
/// The tokenizer BERT-family models were trained with: lower-case, strip accents, split off
/// punctuation, then cut each word into the longest pieces found in the vocabulary. A piece that
/// continues a word is written with "##" in front.
/// </summary>
public sealed class WordPieceTokenizer
{
    private const int LongestWord = 100;

    private readonly Dictionary<string, int> _vocabulary;
    private readonly int _unknown;
    private readonly int _start;
    private readonly int _end;

    public WordPieceTokenizer(IEnumerable<string> vocabularyLines)
    {
        _vocabulary = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var line in vocabularyLines) _vocabulary.TryAdd(line.TrimEnd('\r', '\n'), _vocabulary.Count);
        _unknown = Id("[UNK]");
        _start = Id("[CLS]");
        _end = Id("[SEP]");

        int Id(string token) => _vocabulary.TryGetValue(token, out var id) ? id : throw new InvalidDataException($"The vocabulary has no {token} token.");
    }

    public static WordPieceTokenizer FromFile(string path) => new(File.ReadLines(path));

    /// <summary>Token numbers for the text, with the start and end markers the model expects, cut to <paramref name="maximumTokens"/>.</summary>
    public long[] Encode(string text, int maximumTokens)
    {
        var ids = new List<long>(Math.Min(maximumTokens, text.Length / 3 + 8)) { _start };
        foreach (var word in Words(text))
        {
            if (ids.Count >= maximumTokens - 1) break;
            AddPieces(word, ids, maximumTokens - 1);
        }
        ids.Add(_end);
        return [.. ids];
    }

    private void AddPieces(string word, List<long> ids, int limit)
    {
        if (word.Length > LongestWord)
        {
            ids.Add(_unknown);
            return;
        }

        var first = ids.Count;
        var start = 0;
        while (start < word.Length)
        {
            var end = word.Length;
            var found = -1;
            while (end > start)
            {
                var piece = start == 0 ? word[..end] : string.Concat("##", word.AsSpan(start, end - start));
                if (_vocabulary.TryGetValue(piece, out found)) break;
                found = -1;
                end--;
            }
            if (found < 0)
            {
                // Part of the word is not in the vocabulary, so the whole word counts as unknown.
                ids.RemoveRange(first, ids.Count - first);
                ids.Add(_unknown);
                return;
            }
            ids.Add(found);
            start = end;
        }
        if (ids.Count > limit) ids.RemoveRange(limit, ids.Count - limit);
    }

    private static IEnumerable<string> Words(string text)
    {
        var word = new StringBuilder();
        foreach (var rune in text.Normalize(NormalizationForm.FormD).EnumerateRunes())
        {
            var category = Rune.GetUnicodeCategory(rune);
            if (rune.Value is 0 or 0xFFFD || category == UnicodeCategory.NonSpacingMark) continue;
            if (category is UnicodeCategory.Control or UnicodeCategory.Format && rune.Value is not ('\t' or '\n' or '\r')) continue;

            if (Rune.IsWhiteSpace(rune) || rune.Value is '\t' or '\n' or '\r')
            {
                if (word.Length > 0) yield return Take(word);
            }
            else if (IsPunctuation(rune, category) || IsCjk(rune.Value))
            {
                // Punctuation and Chinese, Japanese and Korean characters each stand as a word of their own.
                if (word.Length > 0) yield return Take(word);
                yield return rune.ToString();
            }
            else
            {
                word.Append(Rune.ToLowerInvariant(rune).ToString());
            }
        }
        if (word.Length > 0) yield return Take(word);

        static string Take(StringBuilder builder)
        {
            var value = builder.ToString();
            builder.Clear();
            return value;
        }
    }

    private static bool IsPunctuation(Rune rune, UnicodeCategory category) =>
        rune.Value is >= 33 and <= 47 or >= 58 and <= 64 or >= 91 and <= 96 or >= 123 and <= 126
        || category is UnicodeCategory.ConnectorPunctuation or UnicodeCategory.DashPunctuation or UnicodeCategory.OpenPunctuation
            or UnicodeCategory.ClosePunctuation or UnicodeCategory.InitialQuotePunctuation or UnicodeCategory.FinalQuotePunctuation
            or UnicodeCategory.OtherPunctuation;

    private static bool IsCjk(int value) =>
        value is >= 0x4E00 and <= 0x9FFF or >= 0x3400 and <= 0x4DBF or >= 0x20000 and <= 0x2A6DF or >= 0x2A700 and <= 0x2B73F
            or >= 0x2B740 and <= 0x2B81F or >= 0x2B820 and <= 0x2CEAF or >= 0xF900 and <= 0xFAFF or >= 0x2F800 and <= 0x2FA1F;
}

namespace Lodestone.Text;

/// <summary>
/// Cuts text into the words a keyword search matches on. Lower case, letters and digits only,
/// with the commonest English words dropped and plurals folded onto their singular, so that
/// "Icebergs" in a passage is found by "iceberg" in a question.
/// </summary>
public static class Words
{
    private const int LongestWord = 64;

    // Words that say nothing about what a passage is about. They are in nearly every passage, so
    // scoring them costs the most and tells the least.
    private static readonly HashSet<string> Ignored = new(StringComparer.Ordinal)
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
        "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these",
        "they", "this", "to", "was", "will", "with",
    };

    /// <summary>
    /// Calls <paramref name="found"/> once for every word in the text, in order, with where in the
    /// text the word as written starts and how long it is.
    /// </summary>
    public static void Split(ReadOnlySpan<char> text, WordFound found)
    {
        Span<char> word = stackalloc char[LongestWord];
        var length = 0;
        var start = 0;
        for (var index = 0; index <= text.Length; index++)
        {
            var character = index < text.Length ? text[index] : ' ';
            if (char.IsLetterOrDigit(character))
            {
                if (length == 0) start = index;
                // A word longer than this is a URL or a hash. Its start is kept and the rest dropped.
                if (length < LongestWord) word[length] = char.ToLowerInvariant(character);
                length++;
                continue;
            }
            if (length == 0) continue;

            var whole = Singular(word[..Math.Min(length, LongestWord)]);
            var written = length;
            length = 0;
            if (Ignored.GetAlternateLookup<ReadOnlySpan<char>>().Contains(whole)) continue;
            found(whole, start, written);
        }
    }

    /// <summary>Every word in the text, as a list. Handy for tests and for short questions.</summary>
    public static List<string> List(string text)
    {
        var words = new List<string>();
        Split(text, (word, _, _) => words.Add(word.ToString()));
        return words;
    }

    /// <summary>Where in <paramref name="text"/> the words of <paramref name="question"/> appear, in order.</summary>
    public static List<TextSpan> Find(string? text, string question)
    {
        var spans = new List<TextSpan>();
        if (string.IsNullOrEmpty(text)) return spans;

        var asked = new HashSet<string>(StringComparer.Ordinal);
        Split(question, (word, _, _) => asked.Add(word.ToString()));
        if (asked.Count == 0) return spans;

        var lookup = asked.GetAlternateLookup<ReadOnlySpan<char>>();
        Split(text, (word, start, length) =>
        {
            if (lookup.Contains(word)) spans.Add(new TextSpan(start, length));
        });
        return spans;
    }

    /// <summary>
    /// Folds a plural onto its singular: "ponies" to "pony", "boxes" to "box", "cats" to "cat".
    /// It only ever removes an ending, so it cannot turn one word into an unrelated one.
    /// </summary>
    private static ReadOnlySpan<char> Singular(Span<char> word)
    {
        var length = word.Length;
        if (length < 4 || word[length - 1] != 's') return word;

        if (word.EndsWith("ies") && length > 4)
        {
            word[length - 3] = 'y';
            return word[..(length - 2)];
        }
        if (word.EndsWith("sses") || word.EndsWith("xes") || word.EndsWith("ches") || word.EndsWith("shes")) return word[..(length - 2)];
        // "glass", "virus", "basis" are not plurals.
        if (word.EndsWith("ss") || word.EndsWith("us") || word.EndsWith("is")) return word;
        return word[..(length - 1)];
    }
}

public delegate void WordFound(ReadOnlySpan<char> word, int start, int length);

/// <summary>A run of characters in a text.</summary>
public readonly record struct TextSpan(int Start, int Length);

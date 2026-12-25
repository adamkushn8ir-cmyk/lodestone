using System.Buffers;

namespace Lodestone.Text;

/// <summary>A document found by its words, and how strongly it matched.</summary>
public readonly record struct WordMatch(int Node, float Score);

/// <summary>
/// Finds documents by the words in them, ranked with BM25: a word counts for more the rarer it is
/// across the collection, counts a little more each time it repeats, and counts for less in a long
/// document than in a short one.
///
/// For each word it keeps the list of documents that use it. Not safe to change while it is being
/// searched; the collection that owns it takes care of that.
/// </summary>
public sealed class KeywordIndex
{
    // The usual BM25 settings. K1 is how quickly repeats of a word stop adding to the score; B is how
    // much a long document is marked down.
    private const float K1 = 1.2f;
    private const float B = 0.75f;

    private readonly Dictionary<string, Postings> _words = new(StringComparer.Ordinal);
    private readonly Dictionary<string, int> _counting = new(StringComparer.Ordinal);
    // Scores are added up in a borrowed array with a slot per document. Only this index borrows from
    // the pool, and every slot is put back to zero before the array is returned, so a borrowed array
    // never needs clearing first.
    private readonly ArrayPool<float> _scorePool = ArrayPool<float>.Create(maxArrayLength: 1 << 28, maxArraysPerBucket: 2 * Environment.ProcessorCount);
    private int[] _lengths = new int[1024];
    private long _totalLength;

    /// <summary>How many documents can currently be found.</summary>
    public int Count { get; private set; }

    /// <summary>How many different words are indexed.</summary>
    public int WordCount => _words.Count;

    /// <summary>Indexes a document's text under a number that has not been used before.</summary>
    public void Add(int node, string? text)
    {
        if (string.IsNullOrEmpty(text)) return;
        if (node >= _lengths.Length) Array.Resize(ref _lengths, Math.Max(node + 1, _lengths.Length * 2));
        if (_lengths[node] != 0) throw new InvalidOperationException($"Document {node} is already indexed.");

        var length = Tally(text);
        if (length == 0) return;

        foreach (var (word, count) in _counting)
        {
            if (!_words.TryGetValue(word, out var postings)) _words[word] = postings = new Postings();
            postings.Add(node, count);
        }
        _lengths[node] = length;
        _totalLength += length;
        Count++;
    }

    /// <summary>
    /// Stops a document being found. Its entries stay in the lists and are skipped, which costs
    /// nothing at the time; a rebuilt index starts without them.
    /// </summary>
    public void Remove(int node, string? text)
    {
        if (string.IsNullOrEmpty(text) || node >= _lengths.Length || _lengths[node] == 0) return;

        Tally(text);
        foreach (var word in _counting.Keys)
        {
            if (_words.TryGetValue(word, out var postings)) postings.Live--;
        }
        _totalLength -= _lengths[node];
        _lengths[node] = 0;
        Count--;
    }

    /// <summary>
    /// Reads a question once, so that it can be searched for and then scored against particular
    /// documents without cutting it into words again.
    /// </summary>
    public Question Ask(string text)
    {
        var known = new List<(Postings Postings, float Rarity)>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var lookup = _words.GetAlternateLookup<ReadOnlySpan<char>>();
        var most = 0f;
        Words.Split(text, (word, _, _) =>
        {
            if (!seen.Add(word.ToString())) return;
            var live = lookup.TryGetValue(word, out var postings) ? postings.Live : 0;
            // Rare words score high, words in most documents score next to nothing. A word no document
            // has is the rarest there can be: it earns nothing, and counts in full towards what was asked for.
            var rarity = MathF.Log(1 + (Count - live + 0.5f) / (live + 0.5f));
            most += rarity * (K1 + 1);
            if (live > 0) known.Add((postings!, rarity));
        });
        return new Question(known, most);
    }

    /// <summary>The best-matching documents for a question, best first. Empty when no word of it is known.</summary>
    public List<WordMatch> Search(string query, int k, Func<int, bool>? filter = null) => Search(Ask(query), k, filter);

    /// <summary>
    /// One document's score for a question, whether or not it would have made the best few.
    /// Zero when it shares no word with the question.
    /// </summary>
    public float Score(Question question, int node)
    {
        if (node >= _lengths.Length || _lengths[node] == 0 || Count == 0) return 0;
        var averageLength = (float)_totalLength / Count;
        var score = 0f;
        foreach (var (postings, rarity) in question.Known)
        {
            // Documents are added in order, so each word's list is in order and can be searched by halving.
            var at = Array.BinarySearch(postings.Nodes, 0, postings.Count, node);
            if (at >= 0) score += Bm25(rarity, postings.Counts[at], _lengths[node], averageLength);
        }
        return score;
    }

    public List<WordMatch> Search(Question question, int k, Func<int, bool>? filter = null)
    {
        var matches = new List<WordMatch>();
        if (Count == 0 || k < 1 || question.Known.Count == 0) return matches;

        var averageLength = (float)_totalLength / Count;
        var scores = _scorePool.Rent(_lengths.Length);
        var touched = ArrayPool<int>.Shared.Rent(1024);
        var touchedCount = 0;
        try
        {
            foreach (var (postings, rarity) in question.Known)
            {
                for (var index = 0; index < postings.Count; index++)
                {
                    var node = postings.Nodes[index];
                    var length = _lengths[node];
                    if (length == 0) continue;

                    var score = Bm25(rarity, postings.Counts[index], length, averageLength);
                    if (scores[node] == 0)
                    {
                        if (touchedCount == touched.Length) Grow(ref touched);
                        touched[touchedCount++] = node;
                    }
                    scores[node] += score;
                }
            }

            // Keep the k best in a heap whose top is the weakest of them.
            var best = new PriorityQueue<int, (float Score, int Node)>(k + 1);
            for (var index = 0; index < touchedCount; index++)
            {
                var node = touched[index];
                var score = scores[node];
                scores[node] = 0;
                if (filter is not null && !filter(node)) continue;
                // Ties go to the document added first, so the same question always gives the same order.
                var rank = (score, -node);
                if (best.Count < k) best.Enqueue(node, rank);
                else if (best.TryPeek(out _, out var weakest) && rank.CompareTo(weakest) > 0) best.EnqueueDequeue(node, rank);
            }

            while (best.TryDequeue(out var node, out var rank)) matches.Add(new WordMatch(node, rank.Score));
            matches.Reverse();
            return matches;
        }
        finally
        {
            // Already zero unless something threw part-way.
            for (var index = 0; index < touchedCount; index++) scores[touched[index]] = 0;
            _scorePool.Return(scores);
            ArrayPool<int>.Shared.Return(touched);
        }
    }

    private static float Bm25(float rarity, float count, int length, float averageLength) =>
        rarity * count * (K1 + 1) / (count + K1 * (1 - B + B * length / averageLength));

    /// <summary>A question, cut into words and matched to the lists of documents that use them.</summary>
    public sealed class Question
    {
        internal Question(List<(Postings Postings, float Rarity)> known, float most)
        {
            Known = known;
            Most = most;
        }

        internal List<(Postings Postings, float Rarity)> Known { get; }

        /// <summary>
        /// The score a document would approach if it used every word of the question over and over.
        /// A document's score as a share of this says how much of what was asked for it has.
        /// </summary>
        public float Most { get; }
    }

    /// <summary>Counts each word of the text into <see cref="_counting"/> and returns how many words there were.</summary>
    private int Tally(string text)
    {
        _counting.Clear();
        var length = 0;
        var lookup = _counting.GetAlternateLookup<ReadOnlySpan<char>>();
        Words.Split(text, (word, _, _) =>
        {
            length++;
            if (lookup.TryGetValue(word, out var count)) lookup[word] = count + 1;
            else _counting[word.ToString()] = 1;
        });
        return length;
    }

    private static void Grow(ref int[] array)
    {
        var bigger = ArrayPool<int>.Shared.Rent(array.Length * 2);
        array.CopyTo(bigger, 0);
        ArrayPool<int>.Shared.Return(array);
        array = bigger;
    }

    /// <summary>The documents one word appears in, and how many times in each.</summary>
    internal sealed class Postings
    {
        public int[] Nodes = new int[4];
        public ushort[] Counts = new ushort[4];
        public int Count;

        /// <summary>How many of the documents listed can still be found.</summary>
        public int Live;

        public void Add(int node, int count)
        {
            if (Count > 0 && node <= Nodes[Count - 1]) throw new InvalidOperationException("Documents must be indexed in order.");
            if (Count == Nodes.Length)
            {
                Array.Resize(ref Nodes, Count * 2);
                Array.Resize(ref Counts, Count * 2);
            }
            Nodes[Count] = node;
            Counts[Count] = (ushort)Math.Min(count, ushort.MaxValue);
            Count++;
            Live++;
        }
    }
}

using System.Text;
using System.Text.Json;
using Lodestone.Index;
using Lodestone.Storage;
using Lodestone.Text;

namespace Lodestone.Collections;

/// <summary>
/// A named set of documents that can be searched by vector, kept in one folder on disk:
///
///   options.json   what the collection was created with
///   snapshot.bin   the index and every document, as of some change number
///   log.bin        every change since that snapshot
///
/// Opening loads the snapshot and replays the log. Any number of searches can run at once; writes
/// take turns.
/// </summary>
public sealed class VectorCollection : IDisposable
{
    private const string OptionsFile = "options.json";
    private const string SnapshotFile = "snapshot.bin";
    private const string LogFile = "log.bin";
    private const uint SnapshotMagic = 0x4E53444C; // "LDSN"
    private const byte Upserted = 1;
    private const byte Deleted = 2;

    /// <summary>Removed entries are cleared out at the next snapshot once they pass this share of the index.</summary>
    private const double RebuildWhenRemovedShare = 0.2;

    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web) { WriteIndented = true, Converters = { new System.Text.Json.Serialization.JsonStringEnumConverter(JsonNamingPolicy.CamelCase) } };

    // Writers take turns on the gate. The read/write lock is held only for the moment memory changes,
    // one document at a time, so a large batch never shuts searches out for long.
    private readonly Lock _writers = new();
    private readonly ReaderWriterLockSlim _lock = new();
    private readonly string _directory;
    private readonly Dictionary<string, int> _nodes = new(StringComparer.Ordinal);
    private readonly List<Stored?> _documents = [];
    private readonly WriteAheadLog _log;
    private HnswIndex _index;
    private KeywordIndex _words = new();
    private long _sequence;
    private bool _disposed;

    private VectorCollection(string name, string directory, CollectionOptions options)
    {
        Name = name;
        Options = options;
        _directory = directory;
        _index = new HnswIndex(options.Dimensions, options.Metric, options.Index);

        var snapshot = Path.Combine(directory, SnapshotFile);
        var snapshotSequence = File.Exists(snapshot) ? LoadSnapshot(snapshot) : 0;
        _sequence = snapshotSequence;
        // A crash between writing a snapshot and emptying the log leaves changes in both. Each change
        // carries a number, and anything the snapshot already holds is skipped.
        _log = WriteAheadLog.Open(Path.Combine(directory, LogFile), options.SyncEveryWrite, record => Replay(record.Span, snapshotSequence));
    }

    public string Name { get; }
    public CollectionOptions Options { get; }

    public int Count
    {
        get
        {
            _lock.EnterReadLock();
            try { return _nodes.Count; }
            finally { _lock.ExitReadLock(); }
        }
    }

    public static VectorCollection Create(string name, string directory, CollectionOptions options)
    {
        if (options.Dimensions < 1) throw new ArgumentException("Dimensions must be at least 1.", nameof(options));
        options.Index.Validate();
        if (File.Exists(Path.Combine(directory, OptionsFile))) throw new InvalidOperationException($"Collection '{name}' already exists.");
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, OptionsFile), JsonSerializer.Serialize(options, Json));
        return new VectorCollection(name, directory, options);
    }

    public static VectorCollection Open(string name, string directory)
    {
        var path = Path.Combine(directory, OptionsFile);
        if (!File.Exists(path)) throw new DirectoryNotFoundException($"Collection '{name}' was not found.");
        var options = JsonSerializer.Deserialize<CollectionOptions>(File.ReadAllText(path), Json)
            ?? throw new InvalidDataException($"Collection '{name}' has an empty options file.");
        return new VectorCollection(name, directory, options);
    }

    /// <summary>
    /// Adds documents, replacing any that share an id. The batch is saved as a whole or not at all;
    /// its documents then become searchable one after another.
    /// </summary>
    public void Upsert(IReadOnlyCollection<Document> documents)
    {
        foreach (var document in documents) Check(document);
        if (documents.Count == 0) return;

        lock (_writers)
        {
            ThrowIfDisposed();
            var buffer = new MemoryStream();
            foreach (var document in documents)
            {
                buffer.SetLength(0);
                using (var writer = new BinaryWriter(buffer, Encoding.UTF8, leaveOpen: true)) WriteUpsert(writer, _sequence + 1, document);
                _log.Append(buffer.GetBuffer().AsSpan(0, (int)buffer.Length));
                _sequence++;
            }
            _log.Commit();

            foreach (var document in documents) Change(() => Apply(document));
            if (_log.Length >= Options.SnapshotAfterLogBytes) Change(WriteSnapshot);
        }
    }

    public bool Delete(string id)
    {
        lock (_writers)
        {
            ThrowIfDisposed();
            if (!_nodes.ContainsKey(id)) return false;
            var buffer = new MemoryStream();
            using (var writer = new BinaryWriter(buffer, Encoding.UTF8, leaveOpen: true))
            {
                writer.Write(Deleted);
                writer.Write(++_sequence);
                writer.Write(id);
            }
            _log.Append(buffer.GetBuffer().AsSpan(0, (int)buffer.Length));
            _log.Commit();
            Change(() => Forget(id));
            return true;
        }
    }

    private void Change(Action change)
    {
        _lock.EnterWriteLock();
        try
        {
            change();
        }
        finally
        {
            _lock.ExitWriteLock();
        }
        // Let searches that queued up behind this change go before the next one starts.
        if (_lock.WaitingReadCount > 0) Thread.Yield();
    }

    public Document? Get(string id)
    {
        _lock.EnterReadLock();
        try
        {
            if (!_nodes.TryGetValue(id, out var node)) return null;
            var stored = _documents[node]!;
            return new Document(stored.Id, _index.VectorOf(node).ToArray(), stored.Text, stored.Metadata);
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    /// <summary>A copy of every stored vector, for measuring and exporting.</summary>
    public List<float[]> CopyVectors()
    {
        _lock.EnterReadLock();
        try
        {
            var vectors = new List<float[]>(_nodes.Count);
            foreach (var node in _nodes.Values) vectors.Add(_index.VectorOf(node).ToArray());
            return vectors;
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    /// <summary>
    /// In a search by both, how far down each ranking to look. Deeper than the answer needs, because a
    /// document that is middling on one count and strong on the other should still be found.
    /// </summary>
    private const int FusionDepth = 100;

    /// <summary>
    /// In a search by both, how much meaning counts against words unless the search says otherwise.
    /// Chosen on the practice questions of three public benchmarks, never on the questions it is
    /// measured with; the README has the numbers.
    /// </summary>
    public const float UsualMeaningWeight = 0.7f;

    /// <summary>The usual constant for merging by place, used when the vectors' scores are not on a fixed scale.</summary>
    private const int PlaceSmoothing = 60;

    public List<SearchHit> Search(SearchRequest request)
    {
        var byMeaning = request.Mode is SearchMode.Meaning or SearchMode.Both;
        var byWords = request.Mode is SearchMode.Words or SearchMode.Both;
        if (byMeaning && request.Vector.Length != Options.Dimensions)
            throw new ArgumentException($"This collection holds vectors of {Options.Dimensions} numbers; the query has {request.Vector.Length}.");
        if (byWords && string.IsNullOrWhiteSpace(request.Text)) throw new ArgumentException("A search by words needs the question as text.");
        if (request.K is < 1 or > 10_000) throw new ArgumentOutOfRangeException(nameof(request), "k must be between 1 and 10,000.");

        _lock.EnterReadLock();
        try
        {
            ThrowIfDisposed();
            Func<int, bool>? filter = request.Filter is { Count: > 0 } wanted ? node => Matches(_documents[node]!, wanted) : null;
            var depth = request.Mode == SearchMode.Both ? Math.Max(FusionDepth, request.K) : request.K;

            var question = byWords ? _words.Ask(request.Text!) : null;
            var nearest = byMeaning ? Nearest(request, depth, filter) : [];
            var matching = question is null ? [] : _words.Search(question, depth, filter);

            var hits = new List<SearchHit>(request.K);
            if (request.Mode == SearchMode.Meaning)
            {
                for (var rank = 0; rank < nearest.Count; rank++) hits.Add(Hit(nearest[rank].Node, _index.Score(nearest[rank].Distance), rank + 1, null, null));
            }
            else if (request.Mode == SearchMode.Words)
            {
                for (var rank = 0; rank < matching.Count; rank++) hits.Add(Hit(matching[rank].Node, matching[rank].Score, null, rank + 1, request.Text));
            }
            else
            {
                foreach (var blended in Blend(request, nearest, matching, question!)) hits.Add(Hit(blended.Node, blended.Score, blended.MeaningRank, blended.WordsRank, request.Text));
            }
            return hits;
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    private List<Neighbor> Nearest(SearchRequest request, int k, Func<int, bool>? filter)
    {
        var ef = Math.Max(request.EfSearch ?? Options.DefaultEfSearch, k);
        var found = request.Exact
            ? _index.SearchExact(request.Vector, k, filter)
            : _index.Search(request.Vector, k, ef, filter);

        // A filter that few documents pass can leave the graph walk short. Comparing with every
        // document is then both cheap and certain.
        if (!request.Exact && filter is not null && found.Count < Math.Min(k, _nodes.Count))
            found = _index.SearchExact(request.Vector, k, filter);
        return found;
    }

    /// <summary>
    /// Puts the two rankings together. Every document from either list is given both scores, whether
    /// or not it made the other list, and the two are blended:
    ///
    ///   how alike the vectors are (the cosine), and
    ///   how much of the question's wording the document has (its BM25 score as a share of the most
    ///   any document could score for this question).
    ///
    /// Both are on a fixed scale, so a weak word match stays weak even when it is the best there is.
    /// That matters: merging by place alone treats "best of a bad lot" as a first place.
    /// </summary>
    private List<Blended> Blend(SearchRequest request, List<Neighbor> nearest, List<WordMatch> matching, KeywordIndex.Question question)
    {
        if (request.MeaningWeight is < 0 or > 1) throw new ArgumentOutOfRangeException(nameof(request), "meaningWeight must be between 0 and 1.");
        var weight = request.MeaningWeight ?? UsualMeaningWeight;

        var byNode = new Dictionary<int, Blended>(nearest.Count + matching.Count);
        for (var rank = 0; rank < nearest.Count; rank++)
            byNode[nearest[rank].Node] = new Blended(nearest[rank].Node, 0, _index.Score(nearest[rank].Distance), null, rank + 1, null);

        var unplaced = new List<int>();
        for (var rank = 0; rank < matching.Count; rank++)
        {
            var node = matching[rank].Node;
            if (byNode.TryGetValue(node, out var already)) byNode[node] = already with { Words = matching[rank].Score, WordsRank = rank + 1 };
            else
            {
                byNode[node] = new Blended(node, 0, null, matching[rank].Score, null, rank + 1);
                unplaced.Add(node);
            }
        }

        var blended = new List<Blended>(byNode.Count);
        if (Options.Metric != Metric.Cosine)
        {
            // A dot product or a distance has no fixed scale to blend on, so these go by place instead.
            foreach (var entry in byNode.Values)
            {
                var score = (entry.MeaningRank is { } m ? weight / (PlaceSmoothing + m) : 0) + (entry.WordsRank is { } w ? (1 - weight) / (PlaceSmoothing + w) : 0);
                blended.Add(entry with { Score = score * (PlaceSmoothing + 1) });
            }
        }
        else
        {
            // Documents found only by their words still need to know how close they are in meaning.
            var distances = new float[unplaced.Count];
            _index.Distances(request.Vector, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(unplaced), distances);
            for (var index = 0; index < unplaced.Count; index++)
                byNode[unplaced[index]] = byNode[unplaced[index]] with { Meaning = _index.Score(distances[index]) };

            foreach (var entry in byNode.Values)
            {
                // And documents found only by meaning may still use some of the words.
                var words = entry.Words ?? _words.Score(question, entry.Node);
                var share = question.Most > 0 ? words / question.Most : 0;
                blended.Add(entry with { Score = weight * entry.Meaning!.Value + (1 - weight) * share });
            }
        }

        // Equal scores go to the better placing by meaning, then to the earlier document, so the order never wavers.
        blended.Sort((a, b) =>
        {
            var order = b.Score.CompareTo(a.Score);
            if (order != 0) return order;
            order = (a.MeaningRank ?? int.MaxValue).CompareTo(b.MeaningRank ?? int.MaxValue);
            return order != 0 ? order : a.Node.CompareTo(b.Node);
        });
        if (blended.Count > request.K) blended.RemoveRange(request.K, blended.Count - request.K);
        return blended;
    }

    private SearchHit Hit(int node, float score, int? meaningRank, int? wordsRank, string? question)
    {
        var stored = _documents[node]!;
        var matched = question is null ? null : Words.Find(stored.Text, question);
        return new SearchHit(stored.Id, score, stored.Text, stored.Metadata, meaningRank, wordsRank, matched);
    }

    private readonly record struct Blended(int Node, float Score, float? Meaning, float? Words, int? MeaningRank, int? WordsRank);

    public CollectionStats Stats()
    {
        _lock.EnterReadLock();
        try
        {
            var snapshot = new FileInfo(Path.Combine(_directory, SnapshotFile));
            return new CollectionStats(Name, _nodes.Count, Options.Dimensions, Options.Metric, _index.RemovedCount, _log.Length, snapshot.Exists ? snapshot.Length : 0, _words.WordCount);
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    /// <summary>Writes everything to one file and empties the change log, so the next start is quick.</summary>
    public void Snapshot()
    {
        lock (_writers)
        {
            ThrowIfDisposed();
            Change(WriteSnapshot);
        }
    }

    private void WriteSnapshot()
    {
        if (_index.RemovedCount > 0 && _index.RemovedCount >= _index.NodeCount * RebuildWhenRemovedShare) Rebuild();

        // Written under another name and then swapped in, so a crash part-way leaves the old snapshot whole.
        var path = Path.Combine(_directory, SnapshotFile);
        var temporary = path + ".writing";
        using (var stream = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
        {
            using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true))
            {
                writer.Write(SnapshotMagic);
                writer.Write(_sequence);
            }
            _index.Save(stream);

            var checksum = new ChecksumStream(stream, writing: true);
            using (var writer = new BinaryWriter(checksum, Encoding.UTF8, leaveOpen: true))
            {
                writer.Write(_documents.Count);
                foreach (var stored in _documents)
                {
                    writer.Write(stored is not null);
                    if (stored is not null) WriteStored(writer, stored);
                }
            }
            stream.Write(BitConverter.GetBytes(checksum.Checksum));
            stream.Flush(flushToDisk: true);
        }
        File.Move(temporary, path, overwrite: true);
        _log.Reset();
    }

    private long LoadSnapshot(string path)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        long sequence;
        using (var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true))
        {
            if (reader.ReadUInt32() != SnapshotMagic) throw new InvalidDataException($"The snapshot of '{Name}' is not a Lodestone snapshot.");
            sequence = reader.ReadInt64();
        }
        _index = HnswIndex.Load(stream);
        if (_index.Dimensions != Options.Dimensions || _index.Metric != Options.Metric)
            throw new InvalidDataException($"The snapshot of '{Name}' does not match its options file.");

        var checksum = new ChecksumStream(stream, writing: false);
        using (var reader = new BinaryReader(checksum, Encoding.UTF8, leaveOpen: true))
        {
            var count = reader.ReadInt32();
            if (count != _index.NodeCount) throw new InvalidDataException($"The snapshot of '{Name}' is damaged.");
            for (var node = 0; node < count; node++)
            {
                var stored = reader.ReadBoolean() ? ReadStored(reader) : null;
                _documents.Add(stored);
                if (stored is null) continue;
                _nodes[stored.Id] = node;
                // The word lists are not saved. Rebuilding them from the text is quick, and it means a
                // change to how words are cut never needs old files converting.
                _words.Add(node, stored.Text);
            }
        }
        Span<byte> trailer = stackalloc byte[4];
        stream.ReadExactly(trailer);
        if (BitConverter.ToUInt32(trailer) != checksum.Checksum) throw new InvalidDataException($"The snapshot of '{Name}' is damaged: its checksum does not match.");
        return sequence;
    }

    /// <summary>Builds a fresh index from the documents that are left, dropping the removed ones for good.</summary>
    private void Rebuild()
    {
        var fresh = new HnswIndex(Options.Dimensions, Options.Metric, Options.Index);
        var freshWords = new KeywordIndex();
        var documents = new List<Stored?>(_nodes.Count);
        _nodes.Clear();
        for (var node = 0; node < _documents.Count; node++)
        {
            if (_documents[node] is not { } stored) continue;
            var moved = fresh.Add(_index.VectorOf(node));
            _nodes[stored.Id] = moved;
            freshWords.Add(moved, stored.Text);
            documents.Add(stored);
        }
        _index = fresh;
        _words = freshWords;
        _documents.Clear();
        _documents.AddRange(documents);
    }

    private void Replay(ReadOnlySpan<byte> record, long alreadyInSnapshot)
    {
        using var reader = new BinaryReader(new MemoryStream(record.ToArray()), Encoding.UTF8);
        var kind = reader.ReadByte();
        var sequence = reader.ReadInt64();
        if (kind == Upserted)
        {
            var id = reader.ReadString();
            var vector = new float[reader.ReadInt32()];
            reader.BaseStream.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(vector.AsSpan()));
            var stored = ReadStored(reader, id);
            if (sequence > alreadyInSnapshot) Apply(new Document(id, vector, stored.Text, stored.Metadata));
        }
        else if (kind == Deleted)
        {
            var id = reader.ReadString();
            if (sequence > alreadyInSnapshot) Forget(id);
        }
        else
        {
            throw new InvalidDataException($"The change log of '{Name}' holds a record of an unknown kind.");
        }
        _sequence = Math.Max(_sequence, sequence);
    }

    private void Apply(Document document)
    {
        Forget(document.Id);
        var node = _index.Add(document.Vector);
        _nodes[document.Id] = node;
        while (_documents.Count <= node) _documents.Add(null);
        _documents[node] = new Stored(document.Id, document.Text, document.Metadata);
        _words.Add(node, document.Text);
    }

    private void Forget(string id)
    {
        if (!_nodes.Remove(id, out var node)) return;
        _index.Remove(node);
        _words.Remove(node, _documents[node]?.Text);
        _documents[node] = null;
    }

    private void Check(Document document)
    {
        if (string.IsNullOrWhiteSpace(document.Id)) throw new ArgumentException("Every document needs an id.");
        if (document.Id.Length > 512) throw new ArgumentException("A document id can be at most 512 characters.");
        if (document.Vector.Length != Options.Dimensions)
            throw new ArgumentException($"Document '{document.Id}' has {document.Vector.Length} numbers; this collection holds vectors of {Options.Dimensions}.");
        foreach (var value in document.Vector)
        {
            if (!float.IsFinite(value)) throw new ArgumentException($"Document '{document.Id}' has a vector containing a value that is not a number.");
        }
    }

    private static bool Matches(Stored stored, IReadOnlyDictionary<string, string> wanted)
    {
        if (stored.Metadata is null) return false;
        foreach (var (key, value) in wanted)
        {
            if (!stored.Metadata.TryGetValue(key, out var actual) || !string.Equals(actual, value, StringComparison.Ordinal)) return false;
        }
        return true;
    }

    private static void WriteUpsert(BinaryWriter writer, long sequence, Document document)
    {
        writer.Write(Upserted);
        writer.Write(sequence);
        writer.Write(document.Id);
        writer.Write(document.Vector.Length);
        writer.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(document.Vector.AsSpan()));
        WriteBody(writer, document.Text, document.Metadata);
    }

    private static void WriteStored(BinaryWriter writer, Stored stored)
    {
        writer.Write(stored.Id);
        WriteBody(writer, stored.Text, stored.Metadata);
    }

    private static void WriteBody(BinaryWriter writer, string? text, IReadOnlyDictionary<string, string>? metadata)
    {
        writer.Write(text is not null);
        if (text is not null) writer.Write(text);
        writer.Write(metadata?.Count ?? 0);
        if (metadata is null) return;
        foreach (var (key, value) in metadata)
        {
            writer.Write(key);
            writer.Write(value);
        }
    }

    private static Stored ReadStored(BinaryReader reader, string? id = null)
    {
        id ??= reader.ReadString();
        var text = reader.ReadBoolean() ? reader.ReadString() : null;
        var count = reader.ReadInt32();
        Dictionary<string, string>? metadata = null;
        if (count > 0)
        {
            metadata = new Dictionary<string, string>(count, StringComparer.Ordinal);
            for (var index = 0; index < count; index++) metadata[reader.ReadString()] = reader.ReadString();
        }
        return new Stored(id, text, metadata);
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);

    public void Dispose()
    {
        lock (_writers)
        {
            if (_disposed) return;
            Change(() => _disposed = true);
            _log.Dispose();
        }
    }

    private sealed record Stored(string Id, string? Text, IReadOnlyDictionary<string, string>? Metadata);
}

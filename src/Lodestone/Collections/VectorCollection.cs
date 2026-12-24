using System.Text;
using System.Text.Json;
using Lodestone.Index;
using Lodestone.Storage;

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

    public List<SearchHit> Search(SearchRequest request)
    {
        if (request.Vector.Length != Options.Dimensions)
            throw new ArgumentException($"This collection holds vectors of {Options.Dimensions} numbers; the query has {request.Vector.Length}.");
        if (request.K is < 1 or > 10_000) throw new ArgumentOutOfRangeException(nameof(request), "k must be between 1 and 10,000.");

        _lock.EnterReadLock();
        try
        {
            ThrowIfDisposed();
            Func<int, bool>? filter = request.Filter is { Count: > 0 } wanted ? node => Matches(_documents[node]!, wanted) : null;
            var ef = Math.Max(request.EfSearch ?? Options.DefaultEfSearch, request.K);

            var found = request.Exact
                ? _index.SearchExact(request.Vector, request.K, filter)
                : _index.Search(request.Vector, request.K, ef, filter);

            // A filter that few documents pass can leave the graph walk short. Comparing with every
            // document is then both cheap and certain.
            if (!request.Exact && filter is not null && found.Count < Math.Min(request.K, _nodes.Count))
                found = _index.SearchExact(request.Vector, request.K, filter);

            var hits = new List<SearchHit>(found.Count);
            foreach (var neighbour in found)
            {
                var stored = _documents[neighbour.Node]!;
                hits.Add(new SearchHit(stored.Id, _index.Score(neighbour.Distance), stored.Text, stored.Metadata));
            }
            return hits;
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    public CollectionStats Stats()
    {
        _lock.EnterReadLock();
        try
        {
            var snapshot = new FileInfo(Path.Combine(_directory, SnapshotFile));
            return new CollectionStats(Name, _nodes.Count, Options.Dimensions, Options.Metric, _index.RemovedCount, _log.Length, snapshot.Exists ? snapshot.Length : 0);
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
                if (stored is not null) _nodes[stored.Id] = node;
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
        var documents = new List<Stored?>(_nodes.Count);
        _nodes.Clear();
        for (var node = 0; node < _documents.Count; node++)
        {
            if (_documents[node] is not { } stored) continue;
            _nodes[stored.Id] = fresh.Add(_index.VectorOf(node));
            documents.Add(stored);
        }
        _index = fresh;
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
    }

    private void Forget(string id)
    {
        if (!_nodes.Remove(id, out var node)) return;
        _index.Remove(node);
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

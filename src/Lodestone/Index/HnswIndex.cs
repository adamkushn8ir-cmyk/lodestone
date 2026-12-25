using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using Lodestone.Storage;

namespace Lodestone.Index;

public sealed record HnswOptions
{
    /// <summary>Links kept per node on the upper layers. The bottom layer keeps twice as many.</summary>
    public int M { get; init; } = 16;

    /// <summary>How many candidates are weighed up when a new node picks its links. Higher builds a better graph, more slowly.</summary>
    public int EfConstruction { get; init; } = 200;

    public int Seed { get; init; } = 42;

    public void Validate()
    {
        if (M is < 2 or > 128) throw new ArgumentOutOfRangeException(nameof(M), "M must be between 2 and 128.");
        if (EfConstruction < M) throw new ArgumentOutOfRangeException(nameof(EfConstruction), "EfConstruction must be at least M.");
    }
}

/// <summary>
/// A Hierarchical Navigable Small World graph. Every vector is a node linked to a few near
/// neighbours, and a thinning stack of upper layers holds long-range links. A search starts at the
/// top, takes long hops towards the query, and drops a layer each time it can get no closer, so it
/// looks at a few hundred vectors instead of all of them.
///
/// Searching is safe from many threads at once. Adding and removing are not: the caller makes sure
/// nothing else is using the index while it changes.
/// </summary>
public sealed class HnswIndex
{
    private const int ChunkShift = 12;
    private const int ChunkSize = 1 << ChunkShift;
    private const int ChunkMask = ChunkSize - 1;
    private const int MaximumLevel = 24;
    private const uint Magic = 0x57534E48; // "HNSW"
    private const int FormatVersion = 1;

    private readonly int _m;
    private readonly int _m0;
    private readonly int _efConstruction;
    private readonly int _seed;
    private readonly double _levelScale;
    private readonly int _slot0;
    private readonly int _slotUpper;

    // Vectors and bottom-layer links live in fixed-size chunks, so growing never copies what is already there.
    private readonly List<float[]> _vectors = [];
    private readonly List<int[]> _links0 = [];
    private int[]?[] _upperLinks = new int[ChunkSize][];
    private byte[] _levels = new byte[ChunkSize];
    private bool[] _removed = new bool[ChunkSize];
    private Random _random;
    private int _entryPoint = -1;
    private int _topLevel = -1;

    private readonly ConcurrentBag<Scratch> _scratch = [];

    public HnswIndex(int dimensions, Metric metric = Metric.Cosine, HnswOptions? options = null)
    {
        if (dimensions is < 1 or > 65_536) throw new ArgumentOutOfRangeException(nameof(dimensions), "Dimensions must be between 1 and 65,536.");
        Options = options ?? new HnswOptions();
        Options.Validate();
        Dimensions = dimensions;
        Metric = metric;
        _m = Options.M;
        _m0 = Options.M * 2;
        _efConstruction = Options.EfConstruction;
        _seed = Options.Seed;
        _levelScale = 1.0 / Math.Log(_m);
        _slot0 = _m0 + 1;
        _slotUpper = _m + 1;
        _random = new Random(_seed);
    }

    public int Dimensions { get; }
    public Metric Metric { get; }
    public HnswOptions Options { get; }

    /// <summary>Every node ever added, including removed ones, which stay in the graph as stepping stones.</summary>
    public int NodeCount { get; private set; }
    public int RemovedCount { get; private set; }
    public int LiveCount => NodeCount - RemovedCount;

    public ReadOnlySpan<float> VectorOf(int node) => _vectors[node >> ChunkShift].AsSpan((node & ChunkMask) * Dimensions, Dimensions);

    public bool IsRemoved(int node) => _removed[node];

    /// <summary>Adds a vector and returns the node number it was given. Numbers count up from zero and are never reused.</summary>
    public int Add(ReadOnlySpan<float> vector)
    {
        if (vector.Length != Dimensions) throw new ArgumentException($"Expected {Dimensions} numbers, got {vector.Length}.", nameof(vector));

        var node = NodeCount;
        var level = RandomLevel();
        Allocate(node, level);
        var stored = _vectors[node >> ChunkShift].AsSpan((node & ChunkMask) * Dimensions, Dimensions);
        vector.CopyTo(stored);
        if (Metric == Metric.Cosine) VectorMath.Normalize(stored);
        NodeCount++;

        if (_entryPoint < 0)
        {
            _entryPoint = node;
            _topLevel = level;
            return node;
        }

        var scratch = RentScratch();
        try
        {
            // Hop down through the layers above this node's own, keeping only the single closest.
            var current = _entryPoint;
            var currentDistance = Distance(stored, current);
            for (var layer = _topLevel; layer > level; layer--) Descend(stored, layer, ref current, ref currentDistance);

            var entries = scratch.Entries;
            entries.Clear();
            entries.Add(new Neighbor(current, currentDistance));

            for (var layer = Math.Min(level, _topLevel); layer >= 0; layer--)
            {
                SearchLayer(stored, entries, _efConstruction, layer, scratch, filter: null, liveOnly: false);
                var found = scratch.Found;
                found.Clear();
                scratch.Results.DrainClosestFirst(found);

                var chosen = scratch.Chosen;
                SelectDiverse(found, _m, chosen, scratch);
                var links = Links(node, layer);
                links[0] = chosen.Count;
                for (var index = 0; index < chosen.Count; index++) links[index + 1] = chosen[index].Node;

                foreach (var neighbour in chosen) Connect(neighbour.Node, node, neighbour.Distance, layer, scratch);

                entries.Clear();
                entries.AddRange(found);
            }
        }
        finally
        {
            _scratch.Add(scratch);
        }

        if (level > _topLevel)
        {
            _topLevel = level;
            _entryPoint = node;
        }
        return node;
    }

    /// <summary>
    /// Takes a node out of every future result. It stays in the graph, because other nodes are
    /// reached through it; rebuilding the index is what frees the space.
    /// </summary>
    public bool Remove(int node)
    {
        if ((uint)node >= (uint)NodeCount || _removed[node]) return false;
        _removed[node] = true;
        RemovedCount++;
        return true;
    }

    /// <summary>
    /// The <paramref name="k"/> nearest vectors, closest first.
    /// </summary>
    /// <param name="efSearch">How many candidates to keep in play. Higher is more accurate and slower.</param>
    /// <param name="filter">Only nodes this accepts can be returned.</param>
    public List<Neighbor> Search(ReadOnlySpan<float> query, int k, int efSearch = 64, Func<int, bool>? filter = null)
    {
        if (query.Length != Dimensions) throw new ArgumentException($"Expected {Dimensions} numbers, got {query.Length}.", nameof(query));
        if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), "k must be at least 1.");
        var results = new List<Neighbor>(k);
        if (_entryPoint < 0) return results;

        var scratch = RentScratch();
        try
        {
            var prepared = Prepare(query, scratch);
            var current = _entryPoint;
            var currentDistance = Distance(prepared, current);
            for (var layer = _topLevel; layer > 0; layer--) Descend(prepared, layer, ref current, ref currentDistance);

            scratch.Entries.Clear();
            scratch.Entries.Add(new Neighbor(current, currentDistance));
            SearchLayer(prepared, scratch.Entries, Math.Max(efSearch, k), 0, scratch, filter, liveOnly: true);

            while (scratch.Results.Count > k) scratch.Results.Pop();
            scratch.Results.DrainClosestFirst(results);
            return results;
        }
        finally
        {
            _scratch.Add(scratch);
        }
    }

    /// <summary>The true nearest vectors, found by comparing the query with every one. Slow, and the yardstick <see cref="Search"/> is measured against.</summary>
    public List<Neighbor> SearchExact(ReadOnlySpan<float> query, int k, Func<int, bool>? filter = null)
    {
        if (query.Length != Dimensions) throw new ArgumentException($"Expected {Dimensions} numbers, got {query.Length}.", nameof(query));
        if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), "k must be at least 1.");
        var results = new List<Neighbor>(k);
        var scratch = RentScratch();
        try
        {
            var prepared = Prepare(query, scratch);
            var best = scratch.Results;
            best.Clear();
            for (var node = 0; node < NodeCount; node++)
            {
                if (_removed[node] || (filter is not null && !filter(node))) continue;
                var distance = Distance(prepared, node);
                if (best.Count < k) best.Push(node, distance);
                else if (distance < best.Top.Distance)
                {
                    best.Pop();
                    best.Push(node, distance);
                }
            }
            best.DrainClosestFirst(results);
            return results;
        }
        finally
        {
            _scratch.Add(scratch);
        }
    }

    public float Score(float distance) => VectorMath.Score(Metric, distance);

    /// <summary>How far the query is from each of the nodes named, in the order they are named.</summary>
    public void Distances(ReadOnlySpan<float> query, ReadOnlySpan<int> nodes, Span<float> distances)
    {
        if (query.Length != Dimensions) throw new ArgumentException($"Expected {Dimensions} numbers, got {query.Length}.", nameof(query));
        var scratch = RentScratch();
        try
        {
            var prepared = Prepare(query, scratch);
            for (var index = 0; index < nodes.Length; index++) distances[index] = Distance(prepared, nodes[index]);
        }
        finally
        {
            _scratch.Add(scratch);
        }
    }

    private ReadOnlySpan<float> Prepare(ReadOnlySpan<float> query, Scratch scratch)
    {
        if (Metric != Metric.Cosine) return query;
        if (scratch.Query.Length != Dimensions) scratch.Query = new float[Dimensions];
        query.CopyTo(scratch.Query);
        VectorMath.Normalize(scratch.Query);
        return scratch.Query;
    }

    private float Distance(ReadOnlySpan<float> query, int node) => VectorMath.Distance(Metric, query, VectorOf(node));

    private void Descend(ReadOnlySpan<float> query, int layer, ref int current, ref float currentDistance)
    {
        for (var moved = true; moved;)
        {
            moved = false;
            var links = Links(current, layer);
            for (var index = 1; index <= links[0]; index++)
            {
                var distance = Distance(query, links[index]);
                if (distance < currentDistance)
                {
                    current = links[index];
                    currentDistance = distance;
                    moved = true;
                }
            }
        }
    }

    /// <summary>
    /// A best-first walk across one layer. Leaves up to <paramref name="ef"/> of the closest nodes
    /// it met in <c>scratch.Results</c>.
    /// </summary>
    private void SearchLayer(ReadOnlySpan<float> query, List<Neighbor> entries, int ef, int layer, Scratch scratch, Func<int, bool>? filter, bool liveOnly)
    {
        var candidates = scratch.Candidates;
        var results = scratch.Results;
        candidates.Clear();
        results.Clear();
        var visited = scratch.BeginVisit(NodeCount);
        var stamp = scratch.Stamp;

        foreach (var entry in entries)
        {
            if (visited[entry.Node] == stamp) continue;
            visited[entry.Node] = stamp;
            candidates.Push(entry.Node, entry.Distance);
            if (Accepts(entry.Node)) results.Push(entry.Node, entry.Distance);
        }

        while (candidates.Count > 0)
        {
            var closest = candidates.Pop();
            // Everything still waiting is further away than the worst result kept, so nothing better is left.
            if (results.Count >= ef && closest.Distance > results.Top.Distance) break;

            var links = Links(closest.Node, layer);
            for (var index = 1; index <= links[0]; index++)
            {
                var node = links[index];
                if (visited[node] == stamp) continue;
                visited[node] = stamp;

                var distance = Distance(query, node);
                if (results.Count >= ef && distance >= results.Top.Distance) continue;
                candidates.Push(node, distance);
                // A node that cannot be returned is still walked through to reach the ones behind it.
                if (!Accepts(node)) continue;
                results.Push(node, distance);
                if (results.Count > ef) results.Pop();
            }
        }

        bool Accepts(int node) => !liveOnly || (!_removed[node] && (filter is null || filter(node)));
    }

    /// <summary>
    /// Picks up to <paramref name="limit"/> links from candidates sorted closest first. A candidate is
    /// skipped when it is nearer to a link already chosen than to the node itself: that one is
    /// reachable through the other, and the link is better spent pointing somewhere new. Links that
    /// spread out in different directions are what keep the graph navigable across clusters.
    /// </summary>
    private void SelectDiverse(List<Neighbor> candidates, int limit, List<Neighbor> chosen, Scratch scratch)
    {
        chosen.Clear();
        var skipped = scratch.Skipped;
        skipped.Clear();

        foreach (var candidate in candidates)
        {
            if (chosen.Count >= limit) break;
            var vector = VectorOf(candidate.Node);
            var diverse = true;
            foreach (var kept in chosen)
            {
                if (VectorMath.Distance(Metric, vector, VectorOf(kept.Node)) < candidate.Distance)
                {
                    diverse = false;
                    break;
                }
            }
            if (diverse) chosen.Add(candidate);
            else skipped.Add(candidate);
        }

        // Spare slots go to the nearest of the skipped ones: a redundant link is still better than none.
        foreach (var candidate in skipped)
        {
            if (chosen.Count >= limit) break;
            chosen.Add(candidate);
        }
    }

    /// <summary>Adds a link from <paramref name="from"/> to <paramref name="to"/>, pruning if that leaves it with too many.</summary>
    private void Connect(int from, int to, float distance, int layer, Scratch scratch)
    {
        var links = Links(from, layer);
        var capacity = layer == 0 ? _m0 : _m;
        if (links[0] < capacity)
        {
            links[++links[0]] = to;
            return;
        }

        var vector = VectorOf(from);
        var all = scratch.Pruning;
        all.Clear();
        all.Add(new Neighbor(to, distance));
        for (var index = 1; index <= links[0]; index++) all.Add(new Neighbor(links[index], VectorMath.Distance(Metric, vector, VectorOf(links[index]))));
        all.Sort(static (a, b) => a.Distance.CompareTo(b.Distance));

        var kept = scratch.Kept;
        SelectDiverse(all, capacity, kept, scratch);
        links[0] = kept.Count;
        for (var index = 0; index < kept.Count; index++) links[index + 1] = kept[index].Node;
    }

    private Span<int> Links(int node, int layer) =>
        layer == 0
            ? _links0[node >> ChunkShift].AsSpan((node & ChunkMask) * _slot0, _slot0)
            : _upperLinks[node]!.AsSpan((layer - 1) * _slotUpper, _slotUpper);

    private int RandomLevel()
    {
        // Each layer up holds about 1/M of the layer below, so the top stays small.
        var level = (int)(-Math.Log(1.0 - _random.NextDouble()) * _levelScale);
        return Math.Min(level, MaximumLevel);
    }

    private void Allocate(int node, int level)
    {
        if ((node & ChunkMask) == 0 && node >> ChunkShift == _vectors.Count)
        {
            _vectors.Add(GC.AllocateUninitializedArray<float>(ChunkSize * Dimensions));
            _links0.Add(new int[ChunkSize * _slot0]);
        }
        if (node == _levels.Length)
        {
            Array.Resize(ref _levels, node * 2);
            Array.Resize(ref _removed, node * 2);
            Array.Resize(ref _upperLinks, node * 2);
        }
        _levels[node] = (byte)level;
        _upperLinks[node] = level > 0 ? new int[level * _slotUpper] : null;
    }

    private Scratch RentScratch() => _scratch.TryTake(out var scratch) ? scratch : new Scratch();

    /// <summary>Working memory for one search, reused so that searching allocates almost nothing.</summary>
    private sealed class Scratch
    {
        private int[] _visited = [];

        public readonly NeighborHeap Candidates = new(furthestOnTop: false);
        public readonly NeighborHeap Results = new(furthestOnTop: true);
        public readonly List<Neighbor> Entries = [];
        public readonly List<Neighbor> Found = [];
        public readonly List<Neighbor> Chosen = [];
        public readonly List<Neighbor> Skipped = [];
        public readonly List<Neighbor> Pruning = [];
        public readonly List<Neighbor> Kept = [];
        public float[] Query = [];
        public int Stamp;

        /// <summary>
        /// A node counts as visited when its entry equals the current stamp, so starting a new
        /// search is one increment and not a wipe of the whole array.
        /// </summary>
        public int[] BeginVisit(int nodes)
        {
            if (_visited.Length < nodes)
            {
                _visited = new int[Math.Max(nodes, _visited.Length * 2)];
                Stamp = 0;
            }
            if (++Stamp == int.MaxValue)
            {
                Array.Clear(_visited);
                Stamp = 1;
            }
            return _visited;
        }
    }

    /// <summary>Checks the graph is well formed. Used by the tests; an empty result means it is.</summary>
    internal IEnumerable<string> FindProblems()
    {
        for (var node = 0; node < NodeCount; node++)
        {
            for (var layer = 0; layer <= _levels[node]; layer++)
            {
                var links = Links(node, layer).ToArray();
                var count = links[0];
                if (count < 0 || count > (layer == 0 ? _m0 : _m)) yield return $"Node {node} has {count} links on layer {layer}.";
                var seen = new HashSet<int>();
                for (var index = 1; index <= count; index++)
                {
                    var target = links[index];
                    if (target < 0 || target >= NodeCount) yield return $"Node {node} links to {target}, which does not exist.";
                    else if (target == node) yield return $"Node {node} links to itself.";
                    else if (_levels[target] < layer) yield return $"Node {node} links to {target} on layer {layer}, above where that node lives.";
                    else if (!seen.Add(target)) yield return $"Node {node} links to {target} twice.";
                }
            }
        }
        if (NodeCount > 0 && _levels[_entryPoint] != _topLevel) yield return "The entry point is not on the top layer.";
    }

    // ---- Saving and loading -------------------------------------------------------------------

    public void Save(Stream stream)
    {
        var checksum = new ChecksumStream(stream, writing: true);
        using (var writer = new BinaryWriter(checksum, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(Magic);
            writer.Write(FormatVersion);
            writer.Write(Dimensions);
            writer.Write((int)Metric);
            writer.Write(_m);
            writer.Write(_efConstruction);
            writer.Write(_seed);
            writer.Write(NodeCount);
            writer.Write(RemovedCount);
            writer.Write(_entryPoint);
            writer.Write(_topLevel);
            writer.Write(_levels.AsSpan(0, NodeCount));
            writer.Write(MemoryMarshal.AsBytes(_removed.AsSpan(0, NodeCount)));

            for (var chunk = 0; chunk < _vectors.Count; chunk++)
            {
                var nodes = Math.Min(ChunkSize, NodeCount - chunk * ChunkSize);
                writer.Write(MemoryMarshal.AsBytes(_vectors[chunk].AsSpan(0, nodes * Dimensions)));
                writer.Write(MemoryMarshal.AsBytes(_links0[chunk].AsSpan(0, nodes * _slot0)));
            }
            for (var node = 0; node < NodeCount; node++)
            {
                if (_upperLinks[node] is { } upper) writer.Write(MemoryMarshal.AsBytes(upper.AsSpan()));
            }
        }
        Span<byte> trailer = stackalloc byte[4];
        BitConverter.TryWriteBytes(trailer, checksum.Checksum);
        stream.Write(trailer);
    }

    public static HnswIndex Load(Stream stream)
    {
        try
        {
            return Read(stream);
        }
        catch (EndOfStreamException)
        {
            throw new InvalidDataException("The index file is damaged: it ends early.");
        }
    }

    private static HnswIndex Read(Stream stream)
    {
        var checksum = new ChecksumStream(stream, writing: false);
        HnswIndex index;
        using (var reader = new BinaryReader(checksum, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            if (reader.ReadUInt32() != Magic) throw new InvalidDataException("This is not a Lodestone index.");
            var version = reader.ReadInt32();
            if (version != FormatVersion) throw new InvalidDataException($"This index is format {version}; this build reads format {FormatVersion}.");

            var dimensions = reader.ReadInt32();
            var metric = (Metric)reader.ReadInt32();
            var options = new HnswOptions { M = reader.ReadInt32(), EfConstruction = reader.ReadInt32(), Seed = reader.ReadInt32() };
            index = new HnswIndex(dimensions, metric, options);

            var nodes = reader.ReadInt32();
            index.RemovedCount = reader.ReadInt32();
            index._entryPoint = reader.ReadInt32();
            index._topLevel = reader.ReadInt32();
            if (nodes < 0 || index._entryPoint >= nodes) throw new InvalidDataException("The index header is damaged.");

            var capacity = Math.Max(ChunkSize, (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, nodes)));
            index._levels = new byte[capacity];
            index._removed = new bool[capacity];
            index._upperLinks = new int[capacity][];
            reader.BaseStream.ReadExactly(index._levels.AsSpan(0, nodes));
            reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(index._removed.AsSpan(0, nodes)));

            for (var start = 0; start < nodes; start += ChunkSize)
            {
                var count = Math.Min(ChunkSize, nodes - start);
                var vectors = GC.AllocateUninitializedArray<float>(ChunkSize * dimensions);
                var links = new int[ChunkSize * index._slot0];
                reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(vectors.AsSpan(0, count * dimensions)));
                reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(links.AsSpan(0, count * index._slot0)));
                index._vectors.Add(vectors);
                index._links0.Add(links);
            }
            for (var node = 0; node < nodes; node++)
            {
                if (index._levels[node] == 0) continue;
                var upper = new int[index._levels[node] * index._slotUpper];
                reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(upper.AsSpan()));
                index._upperLinks[node] = upper;
            }
            index.NodeCount = nodes;
            // Carry on drawing layers from a fresh stream, so a reloaded index does not repeat itself.
            index._random = new Random(unchecked(options.Seed * 31 + nodes));
        }

        Span<byte> trailer = stackalloc byte[4];
        stream.ReadExactly(trailer);
        if (BitConverter.ToUInt32(trailer) != checksum.Checksum) throw new InvalidDataException("The index file is damaged: its checksum does not match.");
        return index;
    }
}

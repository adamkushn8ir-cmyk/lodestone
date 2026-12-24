using System.Runtime.CompilerServices;

namespace Lodestone.Index;

/// <summary>One search result: a node, and how far it is from the query.</summary>
public readonly record struct Neighbor(int Node, float Distance);

/// <summary>
/// A binary heap of neighbours. As a min-heap the closest is on top (what to look at next); as a
/// max-heap the furthest is on top (what to throw out when a better one turns up).
/// </summary>
internal sealed class NeighborHeap(bool furthestOnTop)
{
    private Neighbor[] _items = new Neighbor[64];

    public int Count { get; private set; }
    public Neighbor Top => _items[0];

    public void Clear() => Count = 0;

    public void Push(int node, float distance)
    {
        if (Count == _items.Length) Array.Resize(ref _items, Count * 2);
        var index = Count++;
        var item = new Neighbor(node, distance);
        while (index > 0)
        {
            var parent = (index - 1) >> 1;
            if (!Above(item, _items[parent])) break;
            _items[index] = _items[parent];
            index = parent;
        }
        _items[index] = item;
    }

    public Neighbor Pop()
    {
        var top = _items[0];
        var last = _items[--Count];
        var index = 0;
        while (true)
        {
            var child = (index << 1) + 1;
            if (child >= Count) break;
            if (child + 1 < Count && Above(_items[child + 1], _items[child])) child++;
            if (!Above(_items[child], last)) break;
            _items[index] = _items[child];
            index = child;
        }
        _items[index] = last;
        return top;
    }

    /// <summary>Empties the heap into <paramref name="destination"/>, closest first.</summary>
    public void DrainClosestFirst(List<Neighbor> destination)
    {
        var start = destination.Count;
        while (Count > 0) destination.Add(Pop());
        if (furthestOnTop) destination.Reverse(start, destination.Count - start);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool Above(Neighbor a, Neighbor b) =>
        furthestOnTop
            ? a.Distance > b.Distance || (a.Distance == b.Distance && a.Node > b.Node)
            : a.Distance < b.Distance || (a.Distance == b.Distance && a.Node < b.Node);
}

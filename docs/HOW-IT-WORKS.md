[← Back](../README.md)

# How it works

## Meaning as a list of numbers

[`MiniLmEmbedder.cs`](../src/Lodestone.Embeddings/MiniLmEmbedder.cs)

An embedding model reads a piece of text and gives back a list of numbers, here 384 of them. It was trained so that texts meaning similar things get similar lists. "Why is the sky blue?" and "Sunlight is scattered by the air" share no words, but their lists point almost the same way.

So searching by meaning becomes a geometry question: of all the stored lists, which are closest to the question's?

The model runs on your machine. Text is never sent anywhere to be embedded.

## The slow way, which is always right

[`HnswIndex.SearchExact`](../src/Lodestone/Index/HnswIndex.cs)

Compare the question with every stored vector and keep the closest ten. It cannot miss, and its cost grows with every document added. It is kept as the yardstick: every claim about accuracy on this page is measured against it.

Comparing two vectors is one multiply-and-add per number, done a whole processor register at a time ([`VectorMath.cs`](../src/Lodestone/Index/VectorMath.cs)).

## The fast way: a graph you can walk

[`HnswIndex.cs`](../src/Lodestone/Index/HnswIndex.cs)

Think of every vector as a town, with roads to a handful of its nearest neighbours. To find the town nearest to some point, start anywhere, look at the towns you can drive to, move to whichever is closest to the point, and repeat. When no neighbour is closer than where you are, you have arrived.

That works, but from a bad start it takes many short hops. So there are motorways too:

- **Layer 0** has every vector, each linked to up to 32 near neighbours.
- **Layer 1** has about one in sixteen of them, linked to each other. These links are long.
- **Layer 2** has one in sixteen of those, and so on up.

A search starts at the top, takes a few long hops to get into the right region, drops down a layer, and takes shorter ones. By the bottom it is already close. It looks at a few hundred vectors however many are stored.

This is called HNSW: Hierarchical Navigable Small World.

### Keeping a shortlist

At the bottom layer the search does not follow one path. It keeps a shortlist of the best places found so far and explores from the most promising. The length of that shortlist is `efSearch`: longer is more accurate and slower. It is the one dial that trades speed for accuracy, and it can be turned per search.

### Choosing which roads to build

When a vector is added, it searches for its nearest neighbours and links to some of them. Linking to the very nearest sixteen sounds right and is not: in a tight cluster they would all be on one side, and the new vector would have no road out.

So a neighbour is skipped when it is closer to one already chosen than to the new vector. You can get to it through the other one, and the link is better spent pointing somewhere new. This one rule is what keeps the graph easy to cross.

## Removing

A removed vector stays in the graph, marked as removed. Roads run through it, and tearing it out would strand its neighbours. Searches walk through it and never return it.

When a fifth of the index is removed vectors, the next snapshot rebuilds it without them.

## Filters

A search can be limited to documents with certain labels. Vectors that fail the filter are still walked through, because the way to a matching one may lead past several that do not match. They are just not returned.

If very few documents match, the walk can come back short. Then the matching ones are simply compared one by one, which is quick precisely because there are few.

## Not losing data

[`VectorCollection.cs`](../src/Lodestone/Collections/VectorCollection.cs) · [`WriteAheadLog.cs`](../src/Lodestone/Storage/WriteAheadLog.cs)

A collection is three files:

| File | Holds |
|---|---|
| `snapshot.bin` | The whole index and every document, as of some moment |
| `log.bin` | Every change since then |
| `options.json` | What the collection was created with |

Every change is written to the log before it is applied in memory. Opening a collection loads the snapshot and replays the log.

Three things can go wrong, and each has a test:

- **The program dies mid-write.** Every log record carries its length and a checksum. A record cut short fails its checksum, reading stops there, and the half-written change is dropped. Everything before it is kept.
- **The program dies between saving a snapshot and emptying the log.** The log's changes are then in both places. Every change has a number, the snapshot remembers the last number it holds, and anything at or below it is skipped on replay.
- **A file is damaged on disk.** The snapshot has a checksum. A damaged one is refused with an error, not quietly loaded.

A snapshot is written under another name and swapped in when complete, so there is never a moment when the only copy is half written.

## Searching while writing

Any number of searches run at once. Writes take turns, and each holds the index for one document at a time, so a batch of a thousand never shuts searches out for the whole batch.

## What it does not do

- **It runs on one machine.** There is no sharding or replication.
- **Everything is held in memory.** A million vectors of 384 numbers need about 1.7 GB.
- **A plain dot product is supported but is not what the graph is best at.** Use cosine for text.

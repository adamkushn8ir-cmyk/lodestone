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

## Words as well as meaning

[`KeywordIndex.cs`](../src/Lodestone/Text/KeywordIndex.cs) · [`Words.cs`](../src/Lodestone/Text/Words.cs)

Meaning has a blind spot: anything that only means something if you already know it. An invoice number, a product code, a surname. The embedding model turns "INV-2041" into much the same numbers as any other code, so the nearest passages are other things that look like codes.

For that there is a second, much older kind of index. Every passage is cut into words. For each word there is a list of the passages that use it, and how many times. A search looks up the question's words and adds up a score for every passage on those lists.

The score is BM25, which is three sensible ideas in one formula:

- **A rare word counts for more.** "Iceberg" is in a handful of passages and says a lot. "Ship" is in hundreds and says little.
- **Repeats count, but less each time.** A passage that says "iceberg" five times is more about icebergs than one that says it once, though not five times more.
- **A long passage is marked down.** It has more chances to mention any word by accident.

Cutting text into words does three small things: lower case, drop the commonest English words, and fold plurals onto their singular so that "icebergs" is found by "iceberg".

The word lists are not saved to disk. They are rebuilt from the text when a collection is opened, which takes a moment and means a change to how words are cut never needs old files converting.

### Putting the two together

[`VectorCollection.Blend`](../src/Lodestone/Collections/VectorCollection.cs)

A search by both takes the best hundred by meaning and the best hundred by words. Every passage on either list is then given both scores, even if it only made one list: a passage found by its words is compared with the question's vector, and a passage found by meaning has its words looked up.

The two scores are put on scales that mean something on their own:

- **Meaning** is the cosine: 1 for the same direction, 0 for unrelated.
- **Words** is the BM25 score as a share of the most any passage could score for this question. A passage with every word of the question, several times over, gets close to 1. A passage with one common word out of five gets close to 0.

The answer is 0.7 of the first plus 0.3 of the second.

The fixed scales are the point. A simpler method merges the two lists by place: first is first, whatever the score. But "first by words" can be a passage that shares one ordinary word with the question, the best of a bad lot, and merging by place gives it as much say as the passage that is plainly first by meaning. With fixed scales a weak word match stays weak.

The README has the measurements, and how the 0.7 was chosen without looking at the questions it was measured with.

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
- **Everything is held in memory.** A million vectors of 384 numbers need about 1.7 GB, and the word lists for a million passages roughly 0.7 GB more.
- **A plain dot product is supported but is not what the graph is best at.** Use cosine for text.

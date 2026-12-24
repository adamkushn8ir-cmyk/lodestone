# Lodestone

[![Tests](https://github.com/adamkushn8ir-cmyk/lodestone/actions/workflows/tests.yml/badge.svg)](https://github.com/adamkushn8ir-cmyk/lodestone/actions/workflows/tests.yml)

**Search by meaning, not by matching words. A vector database built from the ground up in C#.**

<img src="docs/images/search.webp" alt="The Lodestone search page over 60,000 Wikipedia passages. "A shop where you buy medicine" brings back Pharmacy, "being afraid of spiders" brings back Arachnophobia, and "the ship that hit an iceberg" brings back Titanic, each in about a millisecond" width="100%">

That is 60,000 Wikipedia articles, searched as you type. The page on pharmacies never says "buy" or "medicine". It says "a shop where therapeutic drugs are sold", and it comes back first anyway.

Ordinary search finds the words you typed, so it needs you to guess the words the page used. Lodestone compares what the text means.

It is the piece that sits behind "chat with your documents": the part that decides which paragraphs an AI model gets to read.

## Fast, and you can check that it is right

59,000 Wikipedia passages, 384 numbers each, on one core of a two-core machine. Checking a question against every passage takes 6.4 ms. The index gets nearly the same answers in a fraction of that:

| `efSearch` | True top ten found | Time a search | Searches a second | Against checking every one |
|---:|---:|---:|---:|---:|
| 20 | 93.8% | 0.10 ms | 9,585 | 61× |
| 40 | 97.1% | 0.17 ms | 5,717 | 36× |
| 80 | 98.8% | 0.31 ms | 3,203 | 20× |
| 160 | 99.5% | 0.54 ms | 1,835 | 12× |
| 320 | 99.8% | 0.94 ms | 1,062 | 7× |

The server uses 64 unless a search asks for something else. 1,000 passages were held out of the index and used as the questions. Building the index took 38 seconds. Run it on your own collection:

```bash
dotnet run -c Release --project bench/Lodestone.Bench -- --collection data/wikipedia
```

Tick **Check against every one** on the search page and each search is also done the slow, certain way. The page shows both times and how many of the ten results agree.

<table>
<tr>
<td width="50%"><img src="docs/images/compare.webp" alt="The search page with Check against every one ticked. Found in 0.67 ms, every one 7.50 ms, same results 10 of 10"></td>
<td width="50%"><img src="docs/images/chart.webp" alt="A chart of accuracy against speed on 59,000 Wikipedia passages. At efSearch 10 the index finds 88% of the true nearest neighbours at 15,900 searches a second; at 80, 99% at 3,200; at 320, 99.8% at 1,100"></td>
</tr>
<tr>
<td><b>Checked live.</b> The same ten results, a fraction of the time.</td>
<td><b>One dial.</b> Turn <code>efSearch</code> up for accuracy, down for speed.</td>
</tr>
</table>

## How a search gets there

```mermaid
flowchart LR
    Q([Your question]) --> E[Embedding model<br>text → 384 numbers]
    E --> T[Top layer<br>a few long hops]
    T --> M[Middle layers<br>shorter hops]
    M --> B[Bottom layer<br>shortlist of the closest]
    B --> F{Filter?}
    F --> R([Ten nearest passages])
```

Every passage is a point. Each is linked to a few near neighbours, and a thinning stack of layers above holds long-range links. A search hops across the top to get into the right region, then drops down and closes in, looking at a few hundred points however many there are. [How it works](docs/HOW-IT-WORKS.md) explains it in plain words.

| Part | File |
|---|---|
| The graph index (HNSW), written from scratch | [`HnswIndex.cs`](src/Lodestone/Index/HnswIndex.cs) |
| Comparing vectors a processor register at a time | [`VectorMath.cs`](src/Lodestone/Index/VectorMath.cs) |
| Documents, filters, and many searches at once | [`VectorCollection.cs`](src/Lodestone/Collections/VectorCollection.cs) |
| The change log that survives a crash | [`WriteAheadLog.cs`](src/Lodestone/Storage/WriteAheadLog.cs) |
| Turning text into vectors, on your machine | [`MiniLmEmbedder.cs`](src/Lodestone.Embeddings/MiniLmEmbedder.cs) |
| The tokenizer the embedding model needs | [`WordPieceTokenizer.cs`](src/Lodestone.Embeddings/WordPieceTokenizer.cs) |
| The web API and search page | [`Program.cs`](src/Lodestone.Server/Program.cs) |

The core library has no dependencies at all. The embedding model is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), run locally with ONNX Runtime. Nothing you index or search for leaves your machine.

## Run it

You need the [.NET 10 SDK](https://dotnet.microsoft.com/download).

```bash
git clone https://github.com/adamkushn8ir-cmyk/lodestone.git
cd lodestone
dotnet run -c Release --project src/Lodestone.Server
```

Open <http://localhost:5070>. The first time text is embedded, the model (90 MB) is downloaded and checked.

### Put some text in

```bash
curl -X PUT http://localhost:5070/api/collections/notes

curl -X POST http://localhost:5070/api/collections/notes/documents -H "Content-Type: application/json" -d '{
  "documents": [
    { "id": "1", "text": "Courts open at 7am on weekdays.",                "metadata": { "topic": "hours" } },
    { "id": "2", "text": "Guests pay eighteen pounds an hour.",           "metadata": { "topic": "prices" } },
    { "id": "3", "text": "Junior lessons are on Saturday mornings.",      "metadata": { "topic": "coaching" } }
  ]
}'
```

### Search it

```bash
curl -X POST http://localhost:5070/api/collections/notes/search -H "Content-Type: application/json" \
  -d '{ "text": "how much does it cost for a visitor?", "k": 1 }'
```

The answer is document 2, though the question shares no word with it. Add `"filter": { "topic": "prices" }` to search only some documents, or `"vector": [...]` to bring your own embeddings.

### Try it on Wikipedia

The search page above is the first 60,000 articles from Simple English Wikipedia:

```bash
pip install pyarrow
python scripts/get-wikipedia.py passages.jsonl
dotnet run -c Release --project src/Lodestone.Server -- import wikipedia passages.jsonl --limit 60000
```

### Or use it as a library

```csharp
var index = new HnswIndex(dimensions: 384, Metric.Cosine);
foreach (var vector in vectors) index.Add(vector);

var nearest = index.Search(query, k: 10, efSearch: 64);
```

## Your data stays put

Every change is written to a log on disk before it counts. If the program is killed mid-write, the half-written change is dropped and everything before it is kept. Three ways of crashing each have a test that does it and checks nothing was lost.

## Tests

```bash
dotnet test
```

56 tests. Among them:

- the index finds at least 95% of the true nearest neighbours, measured against checking every vector
- the fast arithmetic agrees with the obvious arithmetic at every length
- a removed document is never returned, and its neighbours still are
- a filter that one document in fifty passes still finds the nearest of those
- many searches at once give the same answers as one at a time
- a log cut short by a crash loses only the write that was in progress
- a damaged file is refused, not quietly loaded
- the tokenizer and the vectors match the embedding model's own Python tooling

## Worth knowing

- **It runs on one machine and keeps everything in memory.** A million passages need about 1.7 GB for the vectors and the graph, plus their text.
- **Results are approximate by design.** That is the trade that makes it fast. Turn `efSearch` up, or pass `"exact": true`, when a miss matters.
- **Set `Lodestone__ApiKey`** before the server is reachable by anything you do not control.

The Wikipedia text is licensed CC BY-SA 4.0 and is downloaded by the script, not stored here.

[MIT licence](LICENSE.txt)

The typefaces are Figtree, Barlow Condensed and Geist Mono, each under the SIL Open Font License: [FONTS.txt](FONTS.txt).

---

<sub>More of my projects, all built to the same look: [FrontierForge](https://github.com/adamkushn8ir-cmyk/frontierforge) · [Nightshift](https://github.com/adamkushn8ir-cmyk/nightshift) · [Yardstick](https://github.com/adamkushn8ir-cmyk/yardstick) · [Offline Chatbot](https://github.com/adamkushn8ir-cmyk/offline-chatbot) · [Tidemark](https://github.com/adamkushn8ir-cmyk/tidemark) · [Baseline Studio](https://github.com/adamkushn8ir-cmyk/baseline-studio)</sub>

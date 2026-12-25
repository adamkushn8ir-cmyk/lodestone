# Lodestone

[![Tests](https://github.com/adamkushn8ir-cmyk/lodestone/actions/workflows/tests.yml/badge.svg)](https://github.com/adamkushn8ir-cmyk/lodestone/actions/workflows/tests.yml)

**Search by meaning, by exact words, or by both at once. A vector database built from the ground up in C#.**

<img src="docs/images/search.webp" alt="The Lodestone search page over 60,000 Wikipedia passages. A shop where you buy medicine brings back Pharmacy. Then RFC 2616: searching by both puts Hypertext Transfer Protocol first, switching to meaning alone offers ISO standards instead, and switching back to both brings the right page back" width="100%">

That is 60,000 Wikipedia articles, searched as you type. The page on pharmacies never says "buy" or "medicine". It says "a shop where therapeutic drugs are sold", and it comes back first anyway.

Ordinary search finds the words you typed, so it needs you to guess the words the page used. Lodestone compares what the text means.

Meaning alone has a blind spot, though, and the second search in the clip is it. "RFC 2616" is a code. It means nothing until you know it is the document that defines HTTP, so a search by meaning offers other things that look like codes. A search by words finds the one page that mentions it. Lodestone does both and blends them, and tells you which of the two found each result.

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
<td width="50%"><img src="docs/images/compare.webp" alt="The search page with Check against every one ticked. Found in 1.41 ms, every one 10.5 ms, same results 10 of 10"></td>
<td width="50%"><img src="docs/images/chart.webp" alt="A chart of accuracy against speed on 59,000 Wikipedia passages. At efSearch 10 the index finds 88% of the true nearest neighbours at 15,900 searches a second; at 80, 99% at 3,200; at 320, 99.8% at 1,100"></td>
</tr>
<tr>
<td><b>Checked live.</b> The same ten results, a fraction of the time.</td>
<td><b>One dial.</b> Turn <code>efSearch</code> up for accuracy, down for speed.</td>
</tr>
</table>

## Meaning and words together

<img src="docs/images/modes.webp" alt="The same search, RFC 2616, twice. By meaning alone the results are ISO 3166-1, International Standard Book Number and User Datagram Protocol. By both, Hypertext Transfer Protocol is first, marked as first by words and fourteenth by meaning" width="100%">

Each result says where it came in each ranking, and the question's words are marked in the text, so you can see why it is there.

Whether the blend is actually better is a thing to measure, not to assume. These are three public benchmarks, where people have marked which documents answer which question:

<table>
<tr>
<td width="50%"><img src="docs/images/quality.webp" alt="A bar chart of how often a right answer is in the top ten. Money questions: words 47%, meaning 65%, both 70%. Nutrition research: words 70%, meaning 69%, both 73%. Science claims: words 82%, meaning 79%, both 84%"></td>
<td width="50%">

| Benchmark | Words | Meaning | **Both** |
|---|---:|---:|---:|
| FiQA: money questions, 57,638 answers | 0.241 | 0.364 | **0.402** |
| NFCorpus: nutrition, 3,633 papers | 0.321 | 0.317 | **0.358** |
| SciFact: science claims, 5,183 abstracts | 0.673 | 0.645 | **0.708** |

nDCG@10, the usual score for these: a right answer counts for more the higher it is placed.

</td>
</tr>
</table>

Words win on one, meaning wins on another, and it is not obvious beforehand which. Both wins on all three.

The words column lands within a point of the published BM25 results for the same three benchmarks (0.236, 0.325 and 0.665, from [the paper that introduced them](https://arxiv.org/abs/2104.08663)). That is the check that the word search is built right before anything is claimed for the blend.

**How the blend works.** Each ranking gives its best hundred. Every document from either list is then given *both* scores, whether or not it made the other list:

- how alike the vectors are, from 0 to 1
- how much of the question's wording it has: its BM25 score as a share of the most any document could score for that question

The result is 0.7 of the first plus 0.3 of the second. Both are on a fixed scale, which matters. The common way to merge two rankings goes by place alone, so the best word match counts as a first place even when it is a poor match, the best of a bad lot. On the money questions that method scored 0.361, below meaning on its own.

**How 0.7 was chosen.** On the benchmarks' practice questions, which are a separate set. The test questions above were only ever used to measure. 0.6 and 0.7 came out level there, and 0.7 was taken.

```bash
pip install pyarrow
python scripts/get-benchmark.py scifact benchmarks/scifact
dotnet run -c Release --project bench/Lodestone.Bench -- quality benchmarks/scifact
```

## How a search gets there

```mermaid
flowchart LR
    Q([Your question]) --> E[Embedding model<br>text → 384 numbers]
    E --> T[Top layer<br>a few long hops]
    T --> M[Middle layers<br>shorter hops]
    M --> B[Bottom layer<br>shortlist of the closest]
    B --> F{Filter?}
    F --> N[Nearest by meaning]
    Q --> W[Cut into words] --> P[Lists of passages<br>that use each word] --> S[Best by words<br>BM25]
    N --> X[Blend]
    S --> X
    X --> R([Ten best passages])
```

Every passage is a point. Each is linked to a few near neighbours, and a thinning stack of layers above holds long-range links. A search hops across the top to get into the right region, then drops down and closes in, looking at a few hundred points however many there are. [How it works](docs/HOW-IT-WORKS.md) explains it in plain words.

| Part | File |
|---|---|
| The graph index (HNSW), written from scratch | [`HnswIndex.cs`](src/Lodestone/Index/HnswIndex.cs) |
| Comparing vectors a processor register at a time | [`VectorMath.cs`](src/Lodestone/Index/VectorMath.cs) |
| Finding passages by their words, ranked with BM25, written from scratch | [`KeywordIndex.cs`](src/Lodestone/Text/KeywordIndex.cs) |
| Documents, filters, the blend, and many searches at once | [`VectorCollection.cs`](src/Lodestone/Collections/VectorCollection.cs) |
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

Add `"mode": "both"` to go by words as well, or `"mode": "words"` for words alone, which never touches the embedding model. `"meaningWeight"` moves the balance: 1 is all meaning, 0 is all words.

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

var words = new KeywordIndex();
words.Add(0, "Guests pay eighteen pounds an hour.");
var matching = words.Search("guest price per hour", k: 10);
```

## Your data stays put

Every change is written to a log on disk before it counts. If the program is killed mid-write, the half-written change is dropped and everything before it is kept. Three ways of crashing each have a test that does it and checks nothing was lost.

## Tests

```bash
dotnet test
```

88 tests. Among them:

- the index finds at least 95% of the true nearest neighbours, measured against checking every vector
- the fast arithmetic agrees with the obvious arithmetic at every length
- a removed document is never returned, and its neighbours still are
- a filter that one document in fifty passes still finds the nearest of those
- a word score is the BM25 formula, worked out by hand in the test
- an exact code that meaning ranks last comes first when searching by both
- a document found only by meaning still gets credit for the words it has
- words stay searchable after reopening, after a change, and after removed documents are cleared out
- many searches at once give the same answers as one at a time
- a log cut short by a crash loses only the write that was in progress
- a damaged file is refused, not quietly loaded
- the tokenizer and the vectors match the embedding model's own Python tooling

## Worth knowing

- **It runs on one machine and keeps everything in memory.** A million passages need about 1.7 GB for the vectors and the graph and roughly 0.7 GB for the word lists, plus their text.
- **The word search is built for English.** It drops common English words and folds plurals onto their singular. Other languages still match on exact words.
- **Results are approximate by design.** That is the trade that makes it fast. Turn `efSearch` up, or pass `"exact": true`, when a miss matters.
- **Set `Lodestone__ApiKey`** before the server is reachable by anything you do not control.

The Wikipedia text is licensed CC BY-SA 4.0 and is downloaded by the script, not stored here.

[MIT licence](LICENSE.txt)

The typefaces are Figtree, Barlow Condensed and Geist Mono, each under the SIL Open Font License: [FONTS.txt](FONTS.txt).

---

<sub>More of my projects, all built to the same look: [FrontierForge](https://github.com/adamkushn8ir-cmyk/frontierforge) · [Nightshift](https://github.com/adamkushn8ir-cmyk/nightshift) · [Yardstick](https://github.com/adamkushn8ir-cmyk/yardstick) · [Offline Chatbot](https://github.com/adamkushn8ir-cmyk/offline-chatbot) · [Tidemark](https://github.com/adamkushn8ir-cmyk/tidemark) · [Baseline Studio](https://github.com/adamkushn8ir-cmyk/baseline-studio)</sub>

using Lodestone.Text;

namespace Lodestone.Tests;

public sealed class KeywordTests
{
    private static KeywordIndex Index(params string[] texts)
    {
        var index = new KeywordIndex();
        for (var node = 0; node < texts.Length; node++) index.Add(node, texts[node]);
        return index;
    }

    private static int[] Found(KeywordIndex index, string question, int k = 10) => [.. index.Search(question, k).Select(match => match.Node)];

    [Fact]
    public void Text_IsCutIntoLowerCaseWords_WithoutTheCommonOnes()
    {
        var words = Words.List("The RMS Titanic hit an iceberg in 1912, and it sank.");

        Assert.Equal(["rms", "titanic", "hit", "iceberg", "1912", "sank"], words);
    }

    [Theory]
    [InlineData("icebergs", "iceberg")]
    [InlineData("ponies", "pony")]
    [InlineData("boxes", "box")]
    [InlineData("matches", "match")]
    [InlineData("glasses", "glass")]
    [InlineData("glass", "glass")]
    [InlineData("virus", "virus")]
    [InlineData("basis", "basis")]
    [InlineData("gas", "gas")]
    public void Plurals_AreFoldedOntoTheSingular_AndOtherWordsAreLeftAlone(string written, string indexed)
    {
        Assert.Equal([indexed], Words.List(written));
    }

    [Fact]
    public void AWord_IsFoundWhereverItIsWritten_WhateverItsCaseOrNumber()
    {
        const string text = "Icebergs drift south. An ICEBERG sank the ship.";

        var spans = Words.Find(text, "iceberg ship");

        Assert.Equal(["Icebergs", "ICEBERG", "ship"], spans.Select(span => text.Substring(span.Start, span.Length)));
    }

    [Fact]
    public void ARareWord_CountsForMoreThanACommonOne()
    {
        var index = Index(
            "the harbour was busy with ships",
            "ships came and ships went from the harbour",
            "ships carried grain",
            "an iceberg drifted past the harbour");

        // "ships" is in three of the four; "iceberg" is in one. The one with the rare word wins.
        Assert.Equal(3, Found(index, "ships iceberg")[0]);
    }

    [Fact]
    public void RepeatingAWord_Helps_AndPaddingADocumentOut_Hurts()
    {
        var index = Index(
            "tennis",
            "tennis tennis",
            "tennis and a great many other things that have nothing to do with it at all, such as bread, rivers, trains and clouds");

        Assert.Equal([1, 0, 2], Found(index, "tennis"));
    }

    [Fact]
    public void TheScore_IsTheBm25Formula()
    {
        // Two documents of three and one words; "court" is in the first only, twice.
        var index = Index("clay court court", "grass");

        var score = index.Search("court", 1)[0].Score;

        const double k1 = 1.2, b = 0.75, count = 2, length = 3, average = 2;
        var rarity = Math.Log(1 + (2 - 1 + 0.5) / (1 + 0.5));
        var expected = rarity * count * (k1 + 1) / (count + k1 * (1 - b + b * length / average));
        Assert.Equal(expected, score, 5);
    }

    [Fact]
    public void AQuestionWithNoKnownWord_FindsNothing()
    {
        var index = Index("clay court", "grass court");

        Assert.Empty(Found(index, "the of and"));
        Assert.Empty(Found(index, "zebra"));
        Assert.Empty(Found(new KeywordIndex(), "court"));
    }

    [Fact]
    public void ARemovedDocument_IsNeverFound_AndStopsCountingTowardsHowRareAWordIs()
    {
        var index = Index("clay court", "grass court", "hard court", "indoor pool");
        var before = index.Search("court", 10)[0].Score;

        index.Remove(1, "grass court");
        index.Remove(2, "hard court");
        var after = index.Search("court", 10);

        Assert.Equal([0], after.Select(match => match.Node));
        Assert.Equal(2, index.Count);
        // With two of the three court documents gone, "court" is a rarer word and scores higher.
        Assert.True(after[0].Score > before);
    }

    [Fact]
    public void OnlyTheBestAreKept_InTheSameOrderEveryTime()
    {
        var index = Index([.. Enumerable.Range(0, 200).Select(number => number % 2 == 0 ? "court booking" : "court")]);

        var first = Found(index, "court", k: 5);

        // Every odd document scores the same. Ties go to the ones added first.
        Assert.Equal([1, 3, 5, 7, 9], first);
        Assert.Equal(first, Found(index, "court", k: 5));
    }

    [Fact]
    public void AFilter_LeavesOutDocumentsBeforeTheBestArePicked()
    {
        var index = Index("court one", "court two", "court three");

        var found = index.Search("court", 1, node => node == 2);

        Assert.Equal([2], found.Select(match => match.Node));
    }

    [Fact]
    public void ManySearchesAtOnce_GiveTheSameAnswersAsOneAtATime()
    {
        var random = new Random(3);
        string[] vocabulary = [.. Enumerable.Range(0, 300).Select(number => "word" + number)];
        var index = Index([.. Enumerable.Range(0, 2_000).Select(_ => string.Join(' ', Enumerable.Range(0, 12).Select(_ => vocabulary[random.Next(vocabulary.Length)])))]);
        string[] questions = [.. Enumerable.Range(0, 200).Select(_ => $"{vocabulary[random.Next(300)]} {vocabulary[random.Next(300)]} {vocabulary[random.Next(300)]}")];
        var expected = questions.Select(question => index.Search(question, 10)).ToArray();

        var actual = new List<WordMatch>[questions.Length];
        Parallel.For(0, questions.Length * 5, new ParallelOptions { MaxDegreeOfParallelism = 8 }, run => actual[run % questions.Length] = index.Search(questions[run % questions.Length], 10));

        for (var question = 0; question < questions.Length; question++) Assert.Equal(expected[question], actual[question]);
    }
}

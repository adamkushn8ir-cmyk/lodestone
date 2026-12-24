using Lodestone.Collections;

namespace Lodestone.Tests;

public sealed class DatabaseTests
{
    private static readonly CollectionOptions Options = new() { Dimensions = 4 };

    [Fact]
    public void Collections_CanBeCreatedListedReopenedAndDropped()
    {
        using var folder = new TemporaryFolder();
        using (var database = new Database(folder.Path))
        {
            database.Create("notes", Options).Upsert([new Document("a", [1, 0, 0, 0], "first")]);
            database.Create("books", Options);
            Assert.Throws<InvalidOperationException>(() => database.Create("notes", Options));
        }

        using var reopened = new Database(folder.Path);

        Assert.Equal(["books", "notes"], reopened.List());
        Assert.Equal("first", reopened.Find("notes")!.Get("a")!.Text);
        Assert.Same(reopened.Find("notes"), reopened.Find("notes"));
        Assert.Null(reopened.Find("missing"));
        Assert.True(reopened.Drop("notes"));
        Assert.False(reopened.Drop("notes"));
        Assert.Equal(["books"], reopened.List());
    }

    [Theory]
    [InlineData("../escape")]
    [InlineData("has space")]
    [InlineData("UPPER")]
    [InlineData("")]
    [InlineData("-leading-hyphen")]
    public void ANameThatCouldNotBeAFolder_IsRefused(string name)
    {
        using var folder = new TemporaryFolder();
        using var database = new Database(folder.Sub("data"));

        Assert.Throws<ArgumentException>(() => database.Create(name, Options));
        Assert.Null(database.Find(name));
        Assert.False(database.Drop(name));
        Assert.Equal(["data"], Directory.GetFileSystemEntries(folder.Path).Select(Path.GetFileName));
    }
}

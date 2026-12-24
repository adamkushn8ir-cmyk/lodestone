using System.Collections.Concurrent;
using System.Text.RegularExpressions;

namespace Lodestone.Collections;

/// <summary>A folder of collections, each in a sub-folder named after it.</summary>
public sealed partial class Database : IDisposable
{
    private readonly ConcurrentDictionary<string, Lazy<VectorCollection>> _open = new(StringComparer.Ordinal);
    private readonly Lock _changes = new();

    public Database(string directory)
    {
        Root = Path.GetFullPath(directory);
        Directory.CreateDirectory(Root);
    }

    public string Root { get; }

    // Names become folder names, so they are kept to characters that are safe on every file system.
    [GeneratedRegex("^[a-z0-9][a-z0-9_-]{0,62}$")]
    private static partial Regex ValidName();

    public IReadOnlyList<string> List() =>
        [.. Directory.EnumerateDirectories(Root)
            .Where(directory => File.Exists(Path.Combine(directory, "options.json")))
            .Select(directory => Path.GetFileName(directory)!)
            .Order(StringComparer.Ordinal)];

    public VectorCollection Create(string name, CollectionOptions options)
    {
        CheckName(name);
        lock (_changes)
        {
            var collection = VectorCollection.Create(name, Path.Combine(Root, name), options);
            _open[name] = new Lazy<VectorCollection>(collection);
            return collection;
        }
    }

    /// <summary>The collection, or null if there is none by that name.</summary>
    public VectorCollection? Find(string name)
    {
        if (!ValidName().IsMatch(name)) return null;
        if (_open.TryGetValue(name, out var open)) return open.Value;
        lock (_changes)
        {
            var directory = Path.Combine(Root, name);
            if (!File.Exists(Path.Combine(directory, "options.json"))) return null;
            return _open.GetOrAdd(name, _ => new Lazy<VectorCollection>(() => VectorCollection.Open(name, directory))).Value;
        }
    }

    public bool Drop(string name)
    {
        if (!ValidName().IsMatch(name)) return false;
        lock (_changes)
        {
            if (_open.TryRemove(name, out var open) && open.IsValueCreated) open.Value.Dispose();
            var directory = Path.Combine(Root, name);
            if (!Directory.Exists(directory)) return false;
            Directory.Delete(directory, recursive: true);
            return true;
        }
    }

    private static void CheckName(string name)
    {
        if (!ValidName().IsMatch(name))
            throw new ArgumentException("A collection name is 1 to 63 lower-case letters, digits, hyphens or underscores, starting with a letter or digit.");
    }

    public void Dispose()
    {
        foreach (var open in _open.Values)
        {
            if (open.IsValueCreated) open.Value.Dispose();
        }
        _open.Clear();
    }
}

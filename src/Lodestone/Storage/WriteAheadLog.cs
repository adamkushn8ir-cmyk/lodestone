using System.Buffers.Binary;

namespace Lodestone.Storage;

/// <summary>
/// Every change is appended here before it is applied in memory. If the program dies, reading the
/// log back replays whatever happened since the last snapshot.
///
/// Each record is framed as: length, checksum, then the bytes. A record cut short by a crash fails
/// its checksum, and reading stops there, so a half-written change is dropped and never half-applied.
/// </summary>
public sealed class WriteAheadLog : IDisposable
{
    private const int HeaderSize = 8;
    private const int MaximumRecordSize = 256 * 1024 * 1024;

    private readonly FileStream _stream;
    private readonly bool _syncEveryWrite;

    private WriteAheadLog(FileStream stream, bool syncEveryWrite)
    {
        _stream = stream;
        _syncEveryWrite = syncEveryWrite;
    }

    public long Length => _stream.Length;

    /// <summary>
    /// Opens the log, hands every intact record to <paramref name="replay"/>, and cuts off anything
    /// damaged at the end so new records follow straight on from the last good one.
    /// </summary>
    public static WriteAheadLog Open(string path, bool syncEveryWrite, Action<ReadOnlyMemory<byte>> replay)
    {
        var stream = new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read, 1 << 16);
        try
        {
            var header = new byte[HeaderSize];
            long good = 0;
            while (true)
            {
                if (stream.ReadAtLeast(header, HeaderSize, throwOnEndOfStream: false) < HeaderSize) break;
                var length = BinaryPrimitives.ReadInt32LittleEndian(header);
                var checksum = BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(4));
                if (length is < 0 or > MaximumRecordSize || stream.Position + length > stream.Length) break;

                var record = new byte[length];
                stream.ReadExactly(record);
                if (Crc32.Of(record) != checksum) break;
                replay(record);
                good = stream.Position;
            }
            stream.SetLength(good);
            stream.Position = good;
            return new WriteAheadLog(stream, syncEveryWrite);
        }
        catch
        {
            stream.Dispose();
            throw;
        }
    }

    public void Append(ReadOnlySpan<byte> record)
    {
        Span<byte> header = stackalloc byte[HeaderSize];
        BinaryPrimitives.WriteInt32LittleEndian(header, record.Length);
        BinaryPrimitives.WriteUInt32LittleEndian(header[4..], Crc32.Of(record));
        _stream.Write(header);
        _stream.Write(record);
    }

    /// <summary>Hands what has been appended to the operating system, and to the disk itself if asked.</summary>
    public void Commit() => _stream.Flush(flushToDisk: _syncEveryWrite);

    /// <summary>Empties the log. Called once a snapshot holds everything that was in it.</summary>
    public void Reset()
    {
        _stream.SetLength(0);
        _stream.Position = 0;
        _stream.Flush(flushToDisk: true);
    }

    public void Dispose()
    {
        _stream.Flush(flushToDisk: true);
        _stream.Dispose();
    }
}

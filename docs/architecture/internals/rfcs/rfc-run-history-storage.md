# RFC: How run history is stored, and how it grows

**Status:** Proposed (not implemented). It changes what is written to a user's disk and how long it stays there, so the defaults need a maintainer's decision first.

## The problem

Every finished query writes one JSON file, `$BATCHER_HOME/logs/<query_id>.json`, and the oldest files are deleted once there are more than 200 (`observability.event_log_max_files`). The dashboard lists runs by opening and parsing every one of those files.

That was sized for one person debugging one query. It fails for a deployment in four ways.

1. **A busy pipeline erases the others.** The limit counts runs across every pipeline. One query in a loop uses up all 200 places, and the only record of a weekly job goes with them. With 5,000 pipelines, at least 4,800 of them have no run to open.
2. **Raising the limit makes everything slow.** Listing runs costs a file open and a full parse per run, although a list row needs about 800 bytes of a document that can be 90 KB. In an unbenchmarked laptop trial, 20,000 saved runs took about 25 seconds to load.
3. **The limit is in files, not bytes.** Two hundred runs can be 1 MB or 19 MB, and nobody can state how much disk history will use.
4. **A run that is killed leaves nothing.** The file is written at the end, so an out-of-memory kill, which is the run somebody most wants to see, has no record at all.

A smaller fifth: the file name holds a time, a process id and a counter, but no host. Two machines sharing one `$BATCHER_HOME` can in principle write the same name.

## What was measured

Sizes only, from real event-log files. "Simple" is 66 runs of short filter, join and group-by queries. "TPC-H" is all 22 queries, five runs each, at scale factor 0.01, which left 112 files.

| Per run | Simple | TPC-H |
|---|---|---|
| Document, median | 5.3 KB | 20.2 KB |
| Document, mean | 5.3 KB | 32.1 KB |
| Document, largest | 7.5 KB | 93.8 KB |
| Disk space used, mean | 7.5 KB | 33.7 KB |
| Each document compressed alone (zstd) | 1.7 KB | 4.5 KB |
| All documents compressed together (zstd) | 0.3 KB | 1.0 KB |
| What a list row needs, mean | 0.8 KB | 0.8 KB |
| List rows compressed together | 0.07 KB | 0.07 KB |

Two results drive the design. The list needs 3% to 15% of what is stored, so it should not have to read the rest. Compressing runs together takes about a fifth of the space of compressing each one alone, because runs of one pipeline repeat the same plan. Both samples repeat the same few queries, so they flatter the last point. A workload where every plan is different will land nearer the "alone" row.

## How Spark and Ray do it

From the Spark 4.3 [monitoring](https://spark.apache.org/docs/latest/monitoring.html) and [configuration](https://spark.apache.org/docs/latest/configuration.html) pages, and Ray's [logging](https://docs.ray.io/en/latest/ray-observability/user-guides/configure-logging.html), [metrics](https://docs.ray.io/en/latest/cluster/metrics.html) and [event export](https://docs.ray.io/en/latest/ray-observability/user-guides/ray-event-export.html) pages.

| | Spark | Ray | Batcher today | Proposed |
|---|---|---|---|---|
| Unit on disk | An event log per application, which can roll at 128 MB | A log folder per cluster session | A file per run | A pair of files per process per day |
| Finished runs in the UI | The history server replays the log | Task events are held in memory | Parses every file | Reads a small index |
| Fast listing | Optional local store, limited to 10 GB | Not documented | None | The index is the store |
| Growth limit | Age and count (7 days, no count limit), but the cleaner is off by default | 512 MB and 5 backups per rotated log. A limit on sessions is not documented | 200 files | Bytes and age, on by default |
| Compaction | Lossy, and off by default | Not documented | None | Keeps the newest runs of every pipeline |
| Survives the process | Yes | Logs, until the machine reboots. Task events, no | Yes, except killed runs | Yes, including killed runs |

Worth taking from Spark: append-only logs, rolling by size, a separate store for listing, and a cleaner that works by age. Worth avoiding: its cleaner is off unless somebody turns it on, and opening an application means replaying its log.

Worth taking from Ray: a folder per session that is easy to find and delete. Worth avoiding: task history that disappears with the process holding it.

## Proposal

Split each run into a small **index line**, kept for a long time, and a full **document**, kept for less. Append both to files that one process owns.

```text
$BATCHER_HOME/
  pipelines.json                          names, tags, notes, stars (unchanged)
  history/
    VERSION
    2026-12-27/
      host1-4211-091502.index.jsonl       one line per run, about 0.8 KB
      host1-4211-091502.detail.jsonl      the full documents, in the same order
    2026-12-26/
      host1-3990-080011.index.jsonl.zst   sealed: compressed, never written again
      host1-3990-080011.detail.zst
    kept/                                 the newest runs of quiet pipelines
```

**One writer per file.** The name holds the host, the process id and the start time, so writers never share a file and need no lock, including on a shared filesystem.

**The document is appended first, then its index line**, which records the file, offset and length. A line therefore never points at bytes that are missing. A crash can only leave a torn last line, and readers skip it.

**Sealing.** A file is sealed at 64 MB, when the day changes, or when the process exits. Documents are compressed in blocks of about 1 MB, so opening one run reads one block. Compression uses `pyarrow`, which is already a dependency. Files left by a process that died are sealed by whichever Batcher process next cleans up, behind an exclusive marker file so that only one does it.

**Listing reads index files only.** Sealed ones never change, so each is parsed once per dashboard session, newest day first.

### Limits

| Limit | Proposed default | Why |
|---|---|---|
| Documents | 1 GB or 30 days, whichever comes first | About 30,000 uncompressed TPC-H documents, and several times that once sealed |
| Index | 180 days, inside the same 1 GB | 100,000 runs are about 80 MB before sealing and 7 MB after |
| Every pipeline | Its newest 5 runs and its last failure are always kept | A weekly job survives a busy neighbour |

Limits delete whole files, which is cheap. Before a file goes, the runs protected by the last row are copied to `kept/`. That is the only rewriting the design does. Past its floor, `kept/` itself is limited to 20,000 pipelines, the number `pipelines.json` already holds.

When a document has expired and its index line has not, the run page still shows duration, rows, status, warnings and error, and says that the plan has been removed.

### Runs that never finish

Writing an index line when a run starts makes a killed run visible: a start with no end, from a process that is gone, is shown as **Interrupted**. It also lets one dashboard show runs in progress in other processes. It adds a write to the start of every query, so it is a separate phase, and it goes on by default only if a benchmark shows no regression on small queries.

## Compatibility

- `bt.query_history()` keeps its columns and reads both layouts. `profile_path` is the exception: it names a file that holds one run, and in the new layout there is none. It would be null for new runs, with `bt.query_profile(query_id)` returning the document. That is new public API and a visible change.
- Existing `logs/*.json` files are read where they are. They are never converted or deleted by the new code.
- `event_log_max_files` keeps working for the old layout, and is deprecated through the migration registry.
- Scripts that read `logs/*.json` directly stop seeing new runs. `observability.event_log_format = "files"` keeps the old layout for them.

## Alternatives

- **A database file (SQLite).** One file and real queries. Its write-ahead mode does not work across machines on a network filesystem, and many short processes would contend for one write lock on the query path.
- **Parquet for sealed files.** Batcher could query its own history directly. It suits the index well and the nested documents badly. It can replace the sealed index format later without changing anything else.
- **Keep one file per run and add an index beside it.** The smallest change, and it fixes listing. It keeps the per-file overhead, gives up compressing runs together, and leaves the index and the files able to disagree.

## Phases

1. **Read and write the new layout**, off by default, with both layouts readable. Tests: a torn last line, two processes writing at once, a kill between the document and its index line, a document read back byte for byte, a file from a later version.
2. **Limits and `kept/`.** Tests: bytes and age are respected, a quiet pipeline outlives a busy one, and two processes cleaning up at once lose nothing.
3. **On by default**, after a benchmark on the usual cluster shows per-query overhead no worse than today's.
4. **Start lines**, behind the same benchmark.

Object stores have no append, so a history kept in S3 would upload sealed files only. That is not part of this proposal.

## Decisions needed

1. The default limits: 1 GB in total, 30 days for documents and 180 days for the index.
2. Whether `profile_path` may become null for new runs.
3. Whether the new layout becomes the default in the release that adds it, or one release later.

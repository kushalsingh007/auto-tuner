# Existing Baseline RocksDB Parameters — Metadata Store

**This is the baseline Auto-Tuner must beat.** Every tuned configuration is compared
against metadata store running with the settings below under the same workload. A
candidate counts as better only if it beats this baseline by more than
`noise_k * stdev` across repeated baseline runs.

Line numbers refer to `/opt/auto-tuner/rocksdb-trace` (branch
`rocksdb-trace`, base `e5eb6dc9`). For exact RocksDB `6.4.6` / `6.7.3` version
and `toolchain` patch details, see `docs/rocksdb-patches.md`.

## How metadata store Applies Tunables

- All tunables are set **once at DB open** from gflags inside
  `PrepareDBOptions()`. metadata store never calls `SetOptions()` or
  `SetDBOptions()`.
- There is **no rate limiter, no `WriteBufferManager`, and no
  `SstFileManager`**.
- Background thread pools are set on `Env::Default()`, so they are
  **process-wide** (`4 HIGH` flush + `4 LOW` compaction threads) and shared by
  every open `DataStore` and `AttributeStore`.

## Overrides (Main DataStore)

| Knob name | Category | metadata store override value | RocksDB 6.4.6 default | Where set | Impact note |
|---|---|---|---|---|---|
| `write_buffer_size` | memtable | 16 MiB (`rocksdb_write_buffer_size_bytes`) | 64 MiB | `utils.cc:397` | More frequent flushes and L0 files; lower RAM per DB |
| `max_write_buffer_number` | memtable | 2 (`rocksdb_max_write_buffer_number`) | 2 | `utils.cc:399` | Writes stall immediately if 1 flush falls behind |
| Block cache | cache | 32 MB `NewLRUCache` **per DB** (`rocksdb_block_cache_size_mb`) | 8 MB | `utils.cc:490` | Unshared per bucket; total RAM scales with open DBs |
| `cache_index_and_filter_blocks` | cache | `false` | `false` | `utils.cc:497` | Index/filter blocks pinned only up to `max_open_files` |
| Block size | cache | 32 KiB (`rocksdb_block_size_bytes`) | 4 KiB | `utils.cc:479` | Smaller index, higher read amp per point lookup |
| Bloom filter | filter | 4 bits/key, **block-based** (`use_block_based_bloom_filter=true`) | Disabled | `utils.cc:481` | ~15% FP rate per block; 10-bit full filter is ~1%/SST |
| WAL | WAL | Disabled (`rocksdb_use_wal=false`, `sync=false`) | Enabled | `data_store.cc:674-685` | `commit=false` RPCs ACK from RAM; `commit=true` RPCs queue in `enqueue_commit` (`15s` batch window, `slave.cc:3082`) and only ACK after `rocks_db_->Flush()` persists an L0 `.sst` (force-flushing under-full memtables) |
| `level0_file_num_compaction_trigger` | compaction | 8 files | 4 files | `utils.cc:425` | Later L0 compaction; higher L0 read fan-out |
| `level0_slowdown_writes_trigger` | compaction | 20 | 20 | `utils.cc:471` | Matches default |
| `level0_stop_writes_trigger` | compaction | 36 | 36 | `utils.cc:475` | Matches default |
| `target_file_size_base` | compaction | 16 MiB | 64 MiB | `utils.cc:441` | Smaller SST files; more open files |
| `target_file_size_multiplier` | compaction | 2 | 1 | `utils.cc:446` | File size doubles each level |
| `max_bytes_for_level_base` | compaction | 128 MiB | 256 MiB | `utils.cc:461` | Smaller L1 (~8 L1 files at 16 MiB) |
| `max_bytes_for_level_multiplier` | compaction | 8 | 10 | `utils.cc:463` | Lower per-level space amp, slightly more levels |
| `max_background_jobs` | compaction | 4 | 2 | `utils.cc:415` | Capped by process-wide `Env::Default()` pools |
| `compaction_readahead_size` | compaction | 2 MiB | 0 | `utils.cc:512` | Sequential read-ahead during compaction |
| `compression_per_level` | misc | LZ4 on all 7 levels | Empty | `utils.cc:383` | All levels >= 0 use LZ4 |
| `max_open_files` | misc | 128 | -1 (unlimited) | `utils.cc:402` | Table-cache evictions once bucket > ~2 GB |
| `stats_dump_period_sec` | misc | 300 | 600 | `utils.cc:357` | Dumps stats to `LOG` every 5 minutes |
| Scan `ReadOptions` | misc | `fill_cache=false`, `readahead_size=1–4 MiB` | `fill_cache=true`, `0` | `data_store.cc:909` | Scans bypass block cache |

## AttributeStore Differences (`metadata_store/db/attribute_store.cc`)

| Knob name | Category | Override value | RocksDB 6.4.6 default | Where set | Impact note |
|---|---|---|---|---|---|
| Bloom filter | filter | 3 bits/key, full filter (`whole_key_filtering=false`) | Disabled | `attribute_store.cc:236` | Paired with 71-byte capped prefix extractor |
| Block cache | cache | 256 MB per DB | 8 MB | `attribute_store.cc:248` | Unshared 256 MB cache per attribute DB |
| `cache_index_and_filter_blocks` / `pin_l0` | cache | `true` / `true` | `false` / `false` | `attribute_store.cc:254` | Index/filter blocks cached with high priority |

`ReplicaMetadataStore` (`<bucket>/meta`) runs almost entirely at RocksDB
defaults.

## High-Impact Knobs Left at Upstream Defaults

| Knob name | Category | Default in use | Impact note |
|---|---|---|---|
| `bytes_per_sync` / `wal_bytes_per_sync` | misc | 0 | Bursty OS writeback on HDDs |
| `level_compaction_dynamic_level_bytes` | compaction | `false` | See `docs/rocksdb-patches.md` (`MaxFileSizeForLevel` patch) |
| `max_subcompactions` | compaction | 1 | L0->L1 compactions run single-threaded |
| `db_write_buffer_size` / `WriteBufferManager` | memtable | 0 / none | No cross-bucket memtable RAM cap |
| `min_write_buffer_number_to_merge` | memtable | 1 | Every memtable flushes individually |
| `soft` / `hard_pending_compaction_bytes_limit` | compaction | 64 GiB / 256 GiB | Stalls engage only after deep backlog |
| `format_version` / partitioned filters | misc | 2 / binary index | `partition_filters` unwired in `AttributeStore::Open()` |
| Direct I/O | misc | Off | Relies on OS page cache |

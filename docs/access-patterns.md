# metadata store RocksDB Access Patterns, Dynamic Production Workloads, and RocksDB-Aware Optimization Design

**Date:** 2026-12-10  
**Target Service:** the storage platform metadata store (`/opt/auto-tuner/main/metadata_store`)  
**Exact RocksDB Source Verified:** `/opt/auto-tuner/rocksdb-6.4.6` (`v6.4.6` tag `e3169e3ea8762d2f34880742106858a23c8dc8b7` + the storage platform `toolchain` patch stack on branch `rocksdb-6.4.6-patched`)  
**Companion Optimizer Repo:** `/opt/auto-tuner/auto-tuner`

---

## 1. Purpose & Problem Statement

Tuning RocksDB for metadata store as a black-box function `f(knobs) -> write_throughput` over a single synthetic benchmark phase fails in production for three code-proven reasons:

1. **Production metadata store workloads are multi-modal and concurrent, whereas `metadata_store_bench` runs one isolated phase at a time.** On a live cluster, backup ingestion (`AddDocumentsOp` read-modify-write), interactive search hydration (`GetDocumentsOp` point reads), folder/S3 browse (`ScanDocumentsOp` prefix scans), snapshot expiry (`UpdateDocumentsOp` full-prefix scan + rewrite/delete), post-split key pruning (`PruneKeysOp` every 30 minutes), and node/disk rebuilds (`SyncReplicaOp`) overlap simultaneously on the same `storage_daemon` process and shared `rocksdb::Env::Default()` background thread pools.
2. **RocksDB `v6.4.6`'s built-in `StartTrace` / `Replayer` drops `Iterator::Next()`.** Verified in `rocksdb-6.4.6/trace_replay/trace_replay.cc:239-255`: `StartTrace()` records `Write`, `Get`, `IteratorSeek`, and `IteratorSeekForPrev`, never `Iterator::Next()`. During `Replayer::Replay()`, every `kTraceIteratorSeek` executes `NewIterator -> Seek(key) -> delete single_iter`. Because the metadata store's sorted RMW (`lookup_iterator_->Next()`), `ScanDocuments`, and `UpdateDocuments` / `PruneKeysOp` perform thousands of `Next()` calls per `Seek()`, naive `6.4.6` trace replay drops the vast majority of sequential SST block reads and merge-iterator CPU work.
3. **Every incremental backup write in metadata store is coupled to a synchronous Read-Modify-Write (RMW) and conditional Lucene RPC.** Without modeling how `CrackedFileDocument` merges interact with L0 file count, Bloom filters, index/filter block pinning, and compaction debt, optimizing ingest throughput alone degrades RMW lookup latency and search/browse SLOs.

This document establishes the exact, source-verified behavior of metadata store and the storage platform's patched RocksDB `6.4.6` as the foundation for:
- **Track 1:** Designing a RocksDB-aware, multi-workload `auto-tuner` (scoring, baseline checkpoint isolation, diagnostic telemetry, and search strategies).
- **Track 2:** Breaking or mitigating the metadata store's synchronous Read-Modify-Write bottleneck.

---

## 2. Exact RocksDB Version & the storage platform Patch Stack

From `main/toolchain/main/packages.ini:996-1014` and `toolchain/main/packages/rocksdb/rocksdb.build`:

- **On-Prem Deployment (`//:rocksdb`):** Upstream `facebook/rocksdb` **`v6.4.6`** (`sha256: 540bbf9369a31e0891fcb4056a36ffa439c59fc179aa0b1f46e3478417f97643`), built with Snappy, LZ4, ZSTD, Zlib, BZip2, `PORTABLE=ON`, `FORCE_SSE42=ON`, `-DUSE_CUSTOM_CRC32`, and `WITH_JEMALLOC=OFF`.
- **Cloud / DMaaS Deployment (`ROCKSDB_CLOUD`):** `rockset/rocksdb-cloud` **`v6.7.3`** (`toolchain/main/packages/rocksdb-cloud/rocksdb-cloud.build`) with 5 cloud patches (AWS STS AssumeRole, configurable `obsolete_file_deletion_delay_secs`, `CopyCloudObject` slash fix, Azure `CloudEnvImpl` exposure, `CLOUDMANIFEST` init fix, and `JobExecutor` use-after-free drain in `~AwsEnv()`).

### Runtime-Relevant Patches in `rocksdb-6.4.6-patched`

1. **`MaxFileSizeForLevel()` Revert (`options/cf_options.cc:94-103`, `rocksdb-6.4.6.patch`):**
   - Reverts upstream PR `#3229` (RocksDB issue `#6350`). Even if `level_compaction_dynamic_level_bytes` were enabled, the storage platform's build ignores `base_level` and always returns `cf_options.max_file_size[level]`. Target SST sizes strictly follow `target_file_size_base * (target_file_size_multiplier ^ (L - 1))`.
2. **Tool Libraries Stripped from `librocksdb.so` (`0001-Don-t-compile-tool-libraries.patch`):**
   - Removes `tools/db_bench_tool.cc`, `tools/trace_analyzer_tool.cc`, and `tools/block_cache_trace_analyzer.cc` from `CMakeLists.txt` (and `rocksdb.build:99` asserts `db_bench` symbols do not exist in `librocksdb.so`) to prevent gflag collisions with the storage platform `main`. Any cluster trace-replay or benchmark binary must link its own `Replayer` / custom driver alongside `DocKeyComparator`.
3. **Flush-to-MANIFEST Ordering & Checkpoint Export Barrier (`db/db_impl/db_impl_compaction_flush.cc`, `db/flush_job.cc`, `db/memtable_list.cc`, `utilities/checkpoint/checkpoint_impl.cc`):**
   - Adds `FlushReason::kExportTrigger` and ensures `WaitForFlushMemTables()` and `OnFlushCompleted()` wait until all flushed memtables are committed to `MANIFEST` (`#5892`, `#8046`). Safe to rely on `rocksdb::Checkpoint::Create()` for fast hard-linked pre-experiment snapshots.
4. **`AutoRollLogger::LogHeader` Memory-Growth Fix (`logging/auto_roll_logger.cc:225-235`):**
   - `#if 0`s out `headers_.push_back(data)` (`ENG-38768`), preventing unbounded header retention in RAM across option changes or bucket shuffles.
5. **Batched `MANIFEST` Recovery (`db/db_impl/db_impl_open.cc:1015-1039`) & InternalKey SST Ingestion (`db/external_sst_file_ingestion_job.cc`, `db/import_column_family_job.cc`):**
   - Batches `LogAndApply()` across column families during WAL recovery (`#5856`) and compares `InternalKey` bounds via `sstableKeyCompare` so range tombstones do not trigger false overlap errors (`#5649`, `#6663`).

---

## 3. metadata store Storage Topology, Schema & Hidden Source-Level Findings

### 3.1 Multi-DB-Per-Bucket Process Architecture (`metadata_store/db/utils.cc:302-316`)

A single `storage_daemon` slave hosts **many index bucket replicas** across disks on a node. Each open bucket replica instantiates **up to three separate `rocksdb::DB` instances** (each using only the default column family):

1. **`<bucket>/rocksdb` (`DataStore` — `metadata_store/db/data_store.cc`, `utils.cc:350-516`):**
   - Primary document store.
   - **Key format (`comparator_function_registry.cc:25-90`):** `<object_id>/<full_path>` for files/VMs/NAS (e.g., `902001//home/user/file.txt`), or `<object_id>//<folder_id>/<email_key>/0` for O365/Exchange mailboxes.
   - **Value format (`utils.cc:209-300`, `metadata.proto:14-26`):** `<varint32 metadata_size> + <serialized DataStoreRowMetadata proto> + <serialized CrackedFileDocument proto>`.
   - **Defaults (`utils.cc:29-162`):** `write_buffer_size = 16 MB`, `max_write_buffer_number = 2`, `level0_file_num_compaction_trigger = 8`, `level0_slowdown_writes_trigger = 20`, `level0_stop_writes_trigger = 36`, `target_file_size_base = 16 MB`, `target_file_size_multiplier = 2`, `max_bytes_for_level_base = 128 MB`, `max_bytes_for_level_multiplier = 8`, `compression = LZ4` (all levels >= 0), `block_size = 32 KB`, **`block_cache = 32 MB` per `DataStore` instance** (unshared LRU cache per bucket!), `max_open_files = 128`, `compaction_readahead_size = 2 MB`, `bloom_filter = 4 bits/key` (`use_block_based_bloom_filter = true`), `cache_index_and_filter_blocks = false`.

2. **`<bucket>/attributes` (`AttributeStore` — `metadata_store/db/attribute_store.cc:46-376`):**
   - Secondary index for content hashes / extended attributes (e.g., `SHA256:<64-hex-chars>...` -> document reference).
   - **Defaults:** `prefix_extractor = NewCappedPrefixTransform(71)`, `whole_key_filtering = false`, `write_buffer_size = 16 MB`, `max_write_buffer_number = 2`, **`block_cache = 256 MB` per `AttributeStore` instance**, `bloom_bits_per_key = 3` (`block_based = false` full-table filter), `cache_index_and_filter_blocks = true` (high priority + `pin_l0_filter_and_index_blocks_in_cache = true`), `num_mutations_per_batch = 80,000`.

3. **`<bucket>/meta` (`ReplicaMetadataStore` — `metadata_store/db/replica_metadata_store.cc:131-170`):**
   - Tiny metadata DB with stock RocksDB 6.4.6 defaults (`write_buffer_size = 64 MB`), storing 5 keys (`INDEX_SCHEMA`, `SYNC_REPLICA_COOKIE`, `PRUNE_KEYS_COOKIE`, `BUCKET_INCARNATION_ID`, `INDEX_INCARNATION_ID`).

### 3.2 Five Critical Source-Level Findings That Directly Impact Performance

1. **Process-Wide Thread-Pool Contention (`utils.cc:406-412`, `attribute_store.cc:340-345`):**
   - Every `DataStore` and `AttributeStore` calls `options.env->SetBackgroundThreads(4, HIGH)` and `SetBackgroundThreads(4, LOW)` on **`rocksdb::Env::Default()`**. Even if 24 bucket replicas are open on a node (each with `max_background_jobs = 4`), the entire `storage_daemon` process shares **only 4 flush threads and 4 compaction threads total**! Furthermore, raising `max_background_jobs` via `SetDBOptions()` above `8` (`4 + 4`) has zero effect unless `Env::SetBackgroundThreads` is raised too.
2. **`DocKeyComparator::FindShortestSeparator` Is a No-Op (`comparator_function_registry.cc:116-117`):**
   - Both `FindShortestSeparator` and `FindShortSuccessor` have empty bodies `{}`. Consequently, RocksDB's `BlockBasedTableBuilder` cannot shorten index separator keys between 32 KB data blocks—every index entry stores a full path key (often 100–300 bytes), inflating SST index blocks. Combined with `cache_index_and_filter_blocks = false` and `max_open_files = 128` (`~2 GB` at 16 MB SSTs), buckets larger than a few GB constantly evict and re-read SST index and Bloom blocks from disk.
3. **4-Bit Block-Based Bloom Filters on `DataStore` (`utils.cc:129-142`):**
   - `rocksdb_bloom_filter_num_bits_per_key = 4` (~15% false-positive rate!) with `use_block_based_bloom_filter = true`. During point `get_row()`, a negative lookup in an SST must binary-search the index block to locate the candidate data block and then suffers a ~15% false-positive disk read on each overlapping L0 SST + each level! (The comment at `utils.cc:140` avoided full filters citing "rocksdb version greater than 6.6", though RocksDB `6.4.6` already supports full filters and `AttributeStore` uses `block_based = false` on the exact same `6.4.6` library.)
4. **Unwired / Mismatched Gflags in `AttributeStore` (`attribute_store.cc:53-147, 220-370`):**
   - `store_partition_index_filters` is defined `true` at line `144` **but never referenced anywhere in `AttributeStore::Open()`** (`index_type` remains single-level binary search, `partition_filters` remains `false`).
   - `metadata_store_attribute_store_bloom_bits_per_key` comment at line `60` says *"raised above default (~10)"* while setting the value to **`3`** (~24% false-positive rate!).
   - `AttributeStore::Open()` comment at line `55` mentions a *"hash based skip-list memtable"*, and line `242` says *"Use a 4 KB block size"*, while the code leaves `memtable_factory` as standard `SkipListFactory` and sets `block_size = 32 KB`.
5. **Zero Live `SetOptions` / `SetDBOptions` Hooks in metadata store Today:**
   - The metadata store reads RocksDB flags only inside `PrepareDBOptions()` (`utils.cc:350`) and `AttributeStore::Open()` (`attribute_store.cc:210`) when opening a bucket. Furthermore, RocksDB `6.4.6` splits runtime-mutable knobs across two different C++ APIs (`options_helper.cc:1405, 1781`):
     - `DB::SetOptions(cf, map)` for CF knobs (`write_buffer_size`, `max_write_buffer_number`, `level0_file_num_compaction_trigger`, `level0_slowdown_writes_trigger`, `level0_stop_writes_trigger`, `target_file_size_base`, `max_bytes_for_level_base`, `max_compaction_bytes`).
     - `DB::SetDBOptions(map)` for DB knobs (`max_background_jobs`, `compaction_readahead_size`, `max_open_files`, `bytes_per_sync`, `delayed_write_rate`).
     - `BlockBasedTableOptions` (`block_size`, `block_cache`, `bloom_bits`, `use_block_based_bloom_filter`, `cache_index_and_filter_blocks`) are **immutable** at runtime and require reopen/restart + compaction to rewrite SSTs.

---

## 4. Complete Catalog of metadata store Access Patterns

### Pattern 1: Sorted Batch Add / Incremental Merge (`AddDocumentsOp` — Primary Ingest Path)
- **Code Path:** `slave/ops/add_documents_op.cc:449-539` -> `DataStore::Writer::AddDocument()` (`db/data_store.cc:1488-1748`) -> `CFileDocMergeFunction()` (`registry/merge_function_registry.cc:316-660`).
- **Mechanics:**
  1. `AddDocumentsOp` sorts all incoming documents in the RPC batch in-memory using `DocKeyComparator` (`add_documents_op.cc:459-465`).
  2. Opens a `DataStore::Writer` with `lower_bound = document_vector.front()->id()`.
  3. Because `FLAGS_rocksdb_enable_iterator_lookup` is `true`, `Writer` creates **one** `rocksdb::Iterator` (`fill_cache = true`, `verify_checksums`) and calls `lookup_iterator_->Seek(*lower_bound_)` (`data_store.cc:1488-1495`).
  4. For each document in sorted order, `Writer` steps `lookup_iterator_->Next()` until `Compare(iter->key(), id) >= 0`:
     - **Hit (`diff == 0`):** Copies value slice, calls `DeserializeDBRow`, parses `CrackedFileDocument`, runs `CFileDocMergeFunction` (inserting/updating `file_versions` ranges or removing `instance_id_to_be_removed`).
       - If `Error::kNotUpdated`: skips both RocksDB and Lucene!
       - If `Error::kIndexableFieldsChanged`: sends `IndexDocument()` to **LuceneServer** AND queues `WriteBatch::Put(SliceParts)` to RocksDB.
       - If `Error::kNoError` (version range updated, indexable metadata unchanged): **skips Lucene**, queues `WriteBatch::Put(SliceParts)` to RocksDB!
       - If `Error::kDeleteExisting` (all versions removed): queues `DeleteDocuments` to Lucene AND `WriteBatch::Delete` to RocksDB.
       - If `Error::kForceIndex`: queues Lucene `IndexDocument` only (`should_add_to_rocksdb = false`).
     - **Miss (`diff > 0` or `!Valid()`):** Calls `merge_function(nullptr, ...)`, sends `IndexDocument()` to Lucene (unless `index_in_lucene == false`), and queues `WriteBatch::Put(SliceParts)` to RocksDB.
  5. **Commit & Client-ACK Pipeline (`data_store.cc:674-720, 788-806, 2297-2335`, `slave.cc:292-302, 3052-3086`, `index_handle.cc:989-1056`):** Every `20,000` mutations (`metadata_store_rocksdb_num_mutations_per_batch`) or `8 MB` (`metadata_store_rocksdb_batch_size_bytes`), `FlushAsync()` dispatches `CommitWork` to `disk_cr_`, executing Lucene RPCs + `db->Write(write_options, write_batch)` with **`disableWAL = true` and `sync = false`** (`FLAGS_rocksdb_use_wal = false`, `FLAGS_rocksdb_always_write_sync = false`).
     - **Intermediate streaming RPCs (`arg->commit() == false`):** `writer->Flush(false)` waits only for in-memory MemTable insertion and **ACKs the client from RAM** (safe because upstream backup_service has not advanced its session checkpoint yet).
     - **Durable commit barrier (`arg->commit() == true`):** When `metadata_store_allow_delayed_commit = true` (default, `15s` window via `store_delayed_commit_interval_secs`), `Slave::InsertOrUpdateDocuments` parks the client's RPC `done_cb` in `enqueue_commit` **without replying yet**, batches concurrent waiters across up to `15s`, runs `DataStore.commit()` -> `CommitLuceneServer()` + `CommitRocksDB()` (**`rocks_db_->Flush(options)`**, writing and syncing a durable L0 `.sst` + `MANIFEST`), and **only then invokes `done_cb` to ACK the clients** (`ReplicaMetadataStore` separately keeps WAL enabled with `write_options.sync = true`).
- **Key Ordering Caveat (`comparator_function_registry.cc:38-56`):** Because `DocKeyComparator` groups *immediate* children of a directory rather than full depth-first subtrees, a batch touching scattered subdirectories still spans wide key ranges across SSTs during `lookup_iterator_->Next()`.

### Pattern 2: Unsorted Point Read-Modify-Write (Attributes, Tags & Conditional Deletes)
- **Code Paths:**
  - `DataStore::Writer::InsertDocumentAttribute()` (`data_store.cc:1751-1817`)
  - `DataStore::Writer::DeleteDocument()` when `deletion_function` is registered (`data_store.cc:1819-1915`)
  - `DataStore::Writer::ExtractAndIndexDocumentAttributes()` when `cleanup_attributes_on_replication` is set (`data_store.cc:1917-1992`)
  - `AddDocument()` fallback when `lower_bound == nullptr` (`data_store.cc:1600`)
- **Mechanics:** Executes synchronous single-key `owner_->GetRow(id)` -> `rocks_db_->Get(fill_cache=true)` per document, merges/modifies the protobuf, and writes to `DataStore`'s `WriteBatch` (plus `AttributeStore`'s 80k-mutation `WriteBatch` for attribute keys).
- **RocksDB Bottleneck:** Every single-key `Get()` probes active memtable -> immutable memtables -> **every overlapping L0 SST** (up to 8 before compaction trigger, up to 20–36 under load!) -> L1..Ln, suffering 15% per-block false positives on 4-bit block-based Bloom filters.

### Pattern 3: Interactive Search Hydration (`GetDocumentsOp`)
- **Code Path:** `DataStore::SearchDocuments()` (`data_store.cc:1273-1303`) queries **LuceneServer** first to resolve matching `doc_id`s; then client/slave invokes `GetDocumentsOp` (`slave/ops/get_documents_op.cc:448-482`) -> loop of single-key `DataStore::GetDocument()` -> `rocks_db_->Get(fill_cache=true)`.
- **Mechanics:** Serial `for` loop calling single-key `Get()` (`get_documents_op.cc:449` notes an older comment assuming `Get` and `MultiGet` perform similarly, though RocksDB `6.4.6` already has batched `MultiGet` over `BlockBasedTable`!). Optionally runs a `TransformFunction` (e.g., `kCFileDocHashSearchTransformFunction`) to filter/project versions.
- **SLO Sensitivity:** Directly user-facing (UI file/email search, hash search, restore browse). Tail latency (P95/P99) degrades sharply when L0 SST count grows or compactions evict SST index/data blocks.

### Pattern 4: Prefix Browse & Subtree-Skip Range Scans (`ScanDocumentsOp`)
- **Code Path:** `DataStore::ScanDocuments()` (`db/data_store.cc:895-1004`), `registry/scan_function_registry.cc`.
- **Mechanics:**
  - Opens `NewIterator` with **`fill_cache = false`** and **`readahead_size = 4 MB`** (`FLAGS_metadata_store_rocksdb_read_ahead_bytes`).
  - Calls `iter->Seek(cookie_or_prefix)`, loops `DeserializeDBRow(iter->value())` -> `scan_cb(...)` -> `iter->Next()` until prefix ends or `max_time_for_processing_usecs` expires (returning pagination `cookie`).
  - Supports `ScanCBError::kSeekTo` (`data_store.cc:976-979`): calls `iter->Seek(*seek_key_hint)` to jump over irrelevant directory subtrees (e.g. S3/NAS non-recursive directory listing).
- **RocksDB Bottleneck:** Because `DataStore` sets **no `prefix_extractor`**, every `Seek()` must position sub-iterators across **all L0 SSTs + 1 SST per level L1..Ln** via binary search on un-shortened index blocks (`FindShortestSeparator == no-op`).

### Pattern 5: Background Prefix Scan-and-Rewrite / GC (`UpdateDocumentsOp` & `PruneKeysOp`)
- **Code Paths:** `DataStore::UpdateDocuments()` (`data_store.cc:1006-1241`), `slave/ops/prune_keys_op.cc:85-260`, `registry/update_function_registry.cc:67-74`.
- **Seven Registered Workloads Sharing This Engine:**
  1. `kCFileDocDeleteVersionsFunction` — Snapshot expiry / retention GC (scans object prefix, strips expired `job_instance_id`s from `CrackedFileDocument`, deletes orphaned `AttributeStore` keys, and either `Put`s the shrunken row or `Delete`s the key if `file_versions` becomes empty).
  2. `kPruneKeyFunction` (`PruneKeysOp`) — Scheduled every **30 minutes** (`metadata_store_prune_keys_reschedule_interval_secs = 1800`), scanning the entire bucket (`key_prefix = ""`) in 15-minute checkpointed slices (`PRUNE_KEYS_COOKIE` in `ReplicaMetadataStore`) to delete keys that hashed to another bucket after resharding.
  3. `kCFileDocReplicateVersionsFunction`, `kCFileDocApplyDeltaFunction`, `kCFileDocUpdateFolderNameFunction`, `kCFileDocReindexFunction`, `kCFileDocGCTagsFunction`.
- **Mechanics:** Simultaneous **`NewIterator(fill_cache=false, readahead=4MB)` sequential read** + **`DataStore::Writer` batched `Put`/`Delete` writes** into the active memtable, followed by `writer->Flush(sync)` (`rocks_db_->Flush()`).
- **LSM Impact:** Creates heavy read+write amplification simultaneously and injects **point tombstones** across SSTs, which slow down subsequent `ScanDocuments` and `lookup_iterator_->Next()` calls until compacted to the bottommost level!

### Pattern 6: Replica Sync, Bucket Migration & Cloud Clone (`SyncReplicaOp` / `CloneRocksdbOp`)
- **Code Paths:** `slave/ops/sync_replica_op.cc:44-120`, `slave/ops/replicate_documents_op.cc`, `slave/ops/clone_rocksdb_op.cc`.
- **Mechanics:**
  - Source replica sets `read_only_ = true` (`data_store.cc:1305`), scans via `ScanDocuments` (`fill_cache = false`), and streams `5,000`-doc / `4 MB` batches (`ReplicateDocumentsArg`) to destination replicas, flushing destinations every `50,000` scanned docs.
  - Destination replica ingests batches (optionally running inline `ExtractAndIndexDocumentAttributes`, triggering RMW against destination if `cleanup_attributes_on_replication` is enabled).

---

## 5. Why Single-Workload Traces Mislead Tuning (Dynamic Interference Analysis)

On a production node, the 6 patterns above interfere through four shared bottlenecks:

1. **Shared `Env::Default()` Background Pools (`4 HIGH` flush + `4 LOW` compaction threads across ALL buckets & `AttributeStore`s):**
   - A `SyncReplicaOp` destination burst or `UpdateDocumentsOp` snapshot-expiry wave on Bucket A saturates the 4 LOW compaction threads, starving L0->L1 compaction on Bucket B. Bucket B's L0 count climbs from 8 toward 20 (`slowdown`), causing Bucket B's `AddDocumentsOp` writes to stall AND multiplying point-read fan-out for `GetDocumentsOp` searches!
2. **Explicit `rocks_db_->Flush()` Calls (`DataStore.commit` at end of `Writer::Flush(sync)`):**
   - Unlike pure `db_bench` workloads that only flush when `write_buffer_size` fills, metadata store explicitly calls `rocks_db_->Flush()` on sync commits (`data_store.cc:632`, `1209`, `2223`)! If `Commit()` is called frequently on small batches, it sprays **tiny L0 SST files** (well below `write_buffer_size = 16 MB`), hitting `level0_file_num_compaction_trigger = 8` prematurely even with a 128 MB `write_buffer_size`!
3. **Tombstone Poisoning of Prefix Iterators:**
   - After `DeleteDocumentsOp`, `PruneKeysOp`, or `kCFileDocDeleteVersionsFunction` deletes thousands of keys under an `object_id/` prefix, `ScanDocumentsOp` and sorted `AddDocumentsOp` (`lookup_iterator_->Next()`) must step over dead internal tombstone keys until compaction drops them at bottommost level (`CompactionFilter` / `max_sequential_skip_in_iterations = 8` re-seeks).
4. **Per-Bucket Unshared Cache Multiplication vs. OS Page Cache:**
   - Because each `DataStore` allocates its own `NewLRUCache(block_cache_size_mb)` (`utils.cc:490`) and each `AttributeStore` allocates `256 MB` (`attribute_store.cc:248`), multiplying `write_buffer_size` or `block_cache_size_mb` by 4x multiplies memory **times N open buckets per node**, stealing OS page cache needed by **LuceneServer** (JVM mmap'd inverted indexes on the same node!) and by `fill_cache=false` 4 MB readahead scans.

---

## 6. Design Implications for `auto-tuner`

To make `auto-tuner` genuinely **RocksDB-aware and workload-faithful**, `ClusterBenchmarkRunner`, `Objective`, and `Strategy` need five upgrades:

### 6.1 Fix the Workload / Replay Fidelity Gap
Instead of replaying a single-phase RocksDB `6.4.6` trace (which drops `Iterator::Next()`), `BenchmarkRunner` should support a **Multi-Phase / Mixed metadata store Workload Suite** (or an enhanced trace replayer that records/replays scan lengths `(Seek, num_nexts)` alongside `Get` and `WriteBatch`):
- **Phase Mix:** Concurrent background **Ingest/RMW** (`AddDocuments` 80–90% modify + 10–20% new) + periodic **Search Hydration** (`Get` bursts) + **Prefix Browse** (`Seek + Next` scans) + **Expiry/Prune** (`Delete` + rewrite wave).
- **Clean State Reset Per Trial:** Before *every* baseline run and *every* candidate turn, restore an identical pre-populated LSM state via **`rocksdb::Checkpoint`** (hard-linked SSTs, instantaneous, zero copy cost) so Run 1 and Run 20 see the exact same key count, SST layout, and RMW hit ratio.

### 6.2 RocksDB-Aware Constrained Composite Objective
Replace single-scalar `Objective.score()` with **Guardrails + Weighted Relative Gain**:
- **Hard Guardrails (reject trial if violated):**
  - Estimated per-node memory across `B` active buckets (`B * (write_buffer_size * max_write_buffer_number + block_cache_bytes + pinned_index_filter_bytes) <= node_rocksdb_ram_cap_bytes`) so LuceneServer is never starved.
  - `p99_get_latency_us <= max_p99_get_slo` (protects interactive search).
  - `write_stall_ratio = stall_micros / wall_micros <= max_stall_ratio` (e.g. `< 5%`).
- **Composite Score:** Weighted normalized improvement over baseline across:
  - Ingest/RMW throughput (`docs/sec`),
  - Point `Get` P95/P99 latency,
  - Prefix scan throughput (`scanned_docs/sec`),
  - Write Amplification (`(flush_bytes + compact_write_bytes) / user_write_bytes`).

### 6.3 Rich RocksDB Diagnostic Telemetry Per Turn
`BenchmarkRunner.run()` should capture `before` and `after` snapshots from `DataStoreUtils::FetchRocksDbStats()` (`metadata_store/db/data_store_utils.cc:20-99`) plus `rocksdb.cfstats` / `rocksdb.num-files-at-level*` and store them on `Trial`:
- **Workload Mix Ratios:** `keys_read : keys_written : (db_seek + db_next)`.
- **LSM Hit Breakdown:** `memtable_hit_pct`, `l0_hit_pct`, `l1_hit_pct`, `l2plus_hit_pct`.
- **Filter & Index Health:** `bloom_useful_per_miss`, `bloom_false_positive_rate`, `filter_cache_miss_rate`.
- **Stall & Compaction Attribution:** `write_stall_micros`, `flush_time_p99`, `compaction_time_total`, `l0_file_count_peak`, `pending_compaction_bytes_peak`, `write_amp`, and tiny-flush detection (`avg_l0_sst_bytes << write_buffer_size` due to explicit `Commit()` flushes).

### 6.4 Corrected Knob Taxonomy (`apply_via` & Coupled Groups)
Update `SearchSpace` to reflect actual metadata store + RocksDB `6.4.6` mechanics:
- **`set_cf_options` (live via `DB::SetOptions`, if wired, or gflag):** `write_buffer_size`, `max_write_buffer_number`, `level0_file_num_compaction_trigger`, `level0_slowdown_writes_trigger`, `level0_stop_writes_trigger`, `target_file_size_base`, `target_file_size_multiplier`, `max_bytes_for_level_base`, `max_bytes_for_level_multiplier`.
- **`set_db_options` + `Env` pool (live via `DB::SetDBOptions` + `Env::SetBackgroundThreads`, or gflag):** `max_background_jobs`, `num_high_priority_background_threads`, `num_low_priority_background_threads`, `compaction_readahead_size`, `max_open_files`.
- **`table_options_restart` (immutable in 6.4.6 — requires reopen + compaction):** `block_size`, `block_cache_size_mb` (ideally **one shared `rocksdb::Cache` across all buckets on the node** instead of per-bucket 32 MB caches!), `bloom_filter_num_bits_per_key` (`10` bits), `use_block_based_bloom_filter` (`false` = full filter!), `cache_index_and_filter_blocks` (`true`), `cache_index_and_filter_blocks_with_high_priority` (`true`).

### 6.5 RocksDB-Aware Search Strategies (Beyond Blind Hill-Climbing)
1. **Diagnostic / LLM-Guided Coordinate Search (Recommended Primary Strategy):**
   - Deterministically computes a `BottleneckSummary` after each run (e.g., *L0 Read Fan-Out*, *Bloom False-Positive / Unpinned Filter Thrash*, *Flush Stall*, *L0 Compaction Backlog Stall*, or *Explicit-Commit Tiny-L0 Syndrome*).
   - Uses an LLM reasoner (or deterministic rule fallback when offline) grounded in this metadata-store/6.4.6 architecture profile to propose coordinated 1–2 knob moves targeting the active bottleneck while respecting coupled invariants (e.g. `max_bytes_for_level_base ~= 8..10 * target_file_size_base`, and `HIGH + LOW >= max_background_jobs`).
2. **Two-Stage Stratified Search (Restart Knobs -> Live Knobs):**
   - Stage 1 (coarse, 4–6 trials): Lock in structural `BlockBasedTableOptions` & process-wide `Env` thread pools (e.g., 10-bit full Bloom + shared block cache + thread pool sizing).
   - Stage 2 (fine, 10–15 trials): Tune live CF/DB memtable & compaction triggers without SST format churn.
3. **Bayesian / Latin-Hypercube + Local Refinement (or Simulated Annealing):**
   - Explores non-linear trade-offs (e.g., lowering `level0_file_num_compaction_trigger` helps `GetRow` RMW latency at the cost of higher L0->L1 write amp).

---

## 7. Breaking the metadata store's Read-Modify-Write (RMW) Dependency

### Why RMW Exists Today (`data_store.cc:1566-1742`, `merge_function_registry.cc:316-660`)
Each key (`<object_id>/<path>`) stores one monolithic `CrackedFileDocument` containing all snapshot `file_versions[]` and tags. On every incremental backup batch, `AddDocument` reads the existing row to:
1. Merge the new snapshot's `file_versions(0)` into `existing_cfile_doc.file_versions` (or extend an open `[lower, -1)` job-instance range).
2. Decide whether **indexable search fields** (filename, mailbox folder, Gmail labels, SharePoint list, tags) changed—avoiding redundant Lucene `IndexDocument()` calls when only `mtime`/`size`/version-range changed!
3. Populate per-op `DocumentStats` (`kNewDocument`, `kUpdateDocument`, `kUpdateSearchIndex`, `kNotUpdated`) returned to backup_service.

### Four Concrete Engineering Tiers (From Zero-Schema Quick Wins to Full RMW Elimination)

#### Tier 1: Keep RMW Semantics, Eliminate Wasted Read I/O (Immediate, Zero Schema/RPC Change)
1. **Switch `DataStore` from 4-bit Block-Based Bloom to 10-bit Full-Table Bloom + Pinned High-Priority Index/Filters** (`utils.cc:130-156`): drops Bloom false positives from ~15%/block to ~1%/SST and avoids index binary search on negative lookups.
2. **Share One Node-Wide `rocksdb::Cache` Across All `DataStore` & `AttributeStore` Instances:** eliminates memory fragmentation across idle vs. hot buckets.
3. **Implement `DocKeyComparator::FindShortestSeparator`** (safe prefix-preserving separator on `(parent_dir, filename)`): shrinks SST index blocks significantly.
4. **Replace Serial `Get()` Loops with Batched `rocks_db_->MultiGet()`** in `GetDocumentsOp` (`get_documents_op.cc:448`) and `InsertDocumentAttribute`: leverages RocksDB `6.4.6` batched table/filter lookups and CPU cache prefetching.
5. **Fix the Unwired `AttributeStore` Flags** (`attribute_store.cc:58, 144`): raise `bloom_bits_per_key` from `3` to `10` and wire `partition_filters = true` + `index_type = kTwoLevelIndexSearch`.

#### Tier 2: Scoped `rocksdb::MergeOperator` (`FullMergeV2` + `PartialMergeMulti`) for Version Appends & Snapshot Deletes
- **How it breaks RMW:** Instead of reading the old `CrackedFileDocument` during `AddDocument`, serialize a compact `CFileVersionDeltaOperand` via **`write_batch_->Merge(key_slice, delta_slice)`** — **zero `Get()` and zero `lookup_iterator_` reads during backup ingest!** RocksDB `6.4.6` (`include/rocksdb/merge_operator.h:129`) stacks operands in memtable/L0 and executes `CFileDocMergeFunction` lazily during background L0->L1/L2 compaction (`FullMergeV2` / `PartialMergeMulti`).
- **How to handle the metadata store's 3 synchronous side-effects:**
  1. *Lucene indexing:* backup_service's SnapDiff / Backup walker **already knows** whether a file is newly created, renamed/metadata-changed, or data-only modified! Pass an explicit `should_index_in_lucene` hint on the incoming `Document` so newly created / metadata-changed items index into Lucene immediately without reading RocksDB.
  2. *`DocumentStats`:* Derive `kNewDocument` vs `kUpdateDocument` from backup_service's SnapDiff change type rather than RocksDB pre-read.
  3. *Synchronous Tag validation (`kTagOpOnNonExistentDocument`):* Keep the existing `get_row()` RMW path **only** for rare user Tag add/remove RPCs (`merge_arg->tags_to_be_added_vec_size() > 0`), while 99.9% of backup ingest & snapshot-delete traffic uses blind `Merge()`!
- **Read-path guard:** Set `max_successive_merges` (e.g. `16`) if hot keys receive frequent point `Get()`s between compactions.

#### Tier 3: Append-Only Versioned Key Decomposition (`<doc_id>\0<inv_instance_id>`)
- **How it breaks RMW:** Split the monolithic `CrackedFileDocument` into:
  - A lightweight head/search record (updated only when searchable metadata changes), and
  - Immutable per-snapshot version records keyed by `<object_id>/<path>\0<UINT64_MAX - job_instance_id>` written via **blind `WriteBatch::Put()`**.
- **Snapshot Expiry / GC:** Instead of `UpdateDocumentsOp` reading, deserializing, rewriting, and re-putting millions of protobufs on every expired snapshot, register a **`rocksdb::CompactionFilter`** (which knows the valid `job_instance_id` set from `job_runs`) to drop expired version keys **for free during normal background compaction**!

#### Tier 4: Async RocksDB WAL -> LuceneServer CDC (Outbox Pattern)
- **How it removes dual-store coupling:** Commit `WriteBatch` to RocksDB first, and tail RocksDB's WAL via `GetUpdatesSince()` (`TransactionLogIterator`, checkpointed in `ReplicaMetadataStore`) to batch-index searchable mutations into LuceneServer asynchronously—eliminating Lucene JVM GC backpressure on RocksDB writers and retiring the `kForceIndex` RMW repair path (`merge_function_registry.cc:568`).

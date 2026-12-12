# Auto-Tuner: Post-MVP Optimizations & Engineering Backlog (`OPTIMIZATIONS.md`)

Prioritized backlog organized by agent module in `optimizer_agent/`, plus
storage-engine improvements in metadata store. Pull items one at a time as
observability metrics from `P0` runs identify the active bottleneck.

---

## 1. Orchestration & Control Loop (`optimizer_agent/orchestrator.py`)

- [ ] **Two-Stage Stratified Loop (Coarse Restart Knobs -> Fine Live Knobs):**
  Separate expensive structural/table-format parameters (Bloom filter format,
  block size, cache pinning) into a short Stage 1 sweep, followed by fine
  tuning of memtable and compaction thresholds in Stage 2.

- [ ] **Session Resume From Checkpoints (`--resume <run_id>`):**
  Resume an interrupted cluster session directly from its persisted `LangGraph`
  SQLite checkpoint and `artifacts/runs/*.jsonl` log without repeating baseline
  calibration runs.

---

## 2. Context & Trace Fidelity (`optimizer_agent/rocksdb_trace_profiler.py`)

- [ ] **Close RocksDB `6.4.6` `Iterator::Next()` Gap via `MuxTraceWriter`:**
  - *Problem:* Stock RocksDB `6.4.6` (and upstream `11.x`) `StartTrace()` logs
    `Seek()` and `SeekForPrev()` but drops all subsequent `Iterator::Next()`
    steps and `ReadOptions` (`fill_cache`, `readahead_size`).
  - *Fix (zero changes to `toolchain` RocksDB):* Wrap `FileTraceWriter` in a
    mutex-guarded `rocksdb::TraceWriter` subclass inside
    `rocksdb-trace/metadata_store/db/data_store.cc`. Emit one compact custom record
    (`type = 100`: `[seek_key, num_nexts, fill_cache, readahead_bytes]`) when
    an iterator finishes scanning in `ScanDocuments()`, `UpdateDocuments()`, or
    `DataStore::Writer`'s `lookup_iterator_`.

- [ ] **Time-Windowed / Phase-Segmented Trace Summaries:**
  Slice long traces into time windows so bursty ingest phases, idle windows,
  and scan waves are visible separately instead of averaged into one number.

---

## 3. Reasoning & Domain Knowledge (`optimizer_agent/reasoner.py`)

- [ ] **Refine Domain Knowledge Card (`configs/domain_knowledge.md`):**
  - `P0` injects a concise architecture card (`configs/domain_knowledge.md`)
    into `reasoner.py`'s prompt so the LLM knows workload-specific RocksDB
    mechanics (per-bucket caches, 4-bit block-based Bloom filters, shared 4+4
    `Env` threads, and patched static `MaxFileSizeForLevel` sizing).
  - After each cluster tuning campaign, audit `bad` or refuted rationales in
    Langfuse and distill empirical lessons back into `domain_knowledge.md`
    (keeping it compact and token-efficient, or splitting into workload-scoped
    sections as `AttributeStore` and cloud vaults are added).

- [ ] **Deterministic RocksDB Bottleneck Pre-Classifier:**
  Translate raw run deltas into explicit bottleneck tags (*Write Stall*,
  *L0 Read Fan-Out*, *Bloom False-Positive Misses*, *High Write Amp*,
  *Explicit-Commit Tiny-L0*) before prompting the LLM so candidate selection
  targets causal knobs first.

- [ ] **Correlated Multi-Knob Moves:**
  Allow stepping coupled parameter pairs together (for example, switching
  `use_block_based_bloom_filter=false` while raising `bloom_bits_per_key=10`,
  or scaling `max_bytes_for_level_base` alongside `write_buffer_size`) once
  single-knob attribution baselines are established.

- [ ] **Unbundled Mid-Run Intervention Tools (`agent_tools.py`):**
  Promote individual `BenchmarkRunner` methods (`wait_for_settle`,
  `run_workload`, live `SetOptions`) into standalone LLM tools if multi-phase
  runs under one restart are needed.

- [ ] **Simulated Annealing / Warm-Start Strategy:**
  Add probabilistic uphill/downhill acceptance in `optimizer_agent/strategies`
  only if single-step hill climbing demonstrably gets stuck in local optima.

---

## 4. Single-Trial Benchmark Execution (`optimizer_agent/benchmark_runner.py`)

- [ ] **Standalone C++ Replayer (`rocksdb_trace_replayer`) + Checkpoints:**
  Build a fast (~1s compile) single-file C++17 binary linked directly against
  `toolchain7` `librocksdb.so.6.4.6` to screen candidate configs in seconds
  before running full multi-node cluster benchmarks:
  1. *Comparator parity:* Embed the metadata store's exact 35-line `DocKeyComparator`
     (`Name() == "DocKeyComparator"`, splitting keys on the last `/`) so the
     binary can open real metadata store SSTs and build identical SST layouts.
  2. *Base DB seeding (`--mode=seed`):* Replay `WriteBatch` records once into a
     base directory, then flush and compact to create a realistic multi-level
     LSM tree on disk.
  3. *Zero-copy trial isolation (`rocksdb::Checkpoint`):* Before every baseline
     or candidate run, call `rocksdb::Checkpoint::Create()` to hard-link the
     base SST files into a fresh scratch directory in milliseconds. Every trial
     starts from the exact same LSM state (preventing state drift across runs).
  4. *Replay & settle (`--mode=replay`):* Open the scratch DB with candidate
     `PrepareDBOptions` overrides, stream the 13-byte `.trace` records via
     `rocksdb::NewFileTraceReader` (`WriteBatch`, `Get`, `Seek`, plus custom
     `type = 100` `Next()` loops), poll compaction properties until settled,
     and emit a single JSON line of throughput, P99 latencies, ticker deltas,
     and write amplification.

- [ ] **Mixed, Incremental & Migration Modes in `ClusterBenchmarkRunner`:**
  Support `bench_incremental` (`--modified_docs_pct=90`) alongside
  concurrent Search (`GetDocumentsOp`), Prefix Scan, and **Migration / Post-Split
  Prune** scenarios:
  - During `kMigrateKeys` (bucket shuffle), all buckets of that index are marked
    `read_only=true` (`start_buckets_shuffle_copy_op.h:7`), so the migrating
    replicas take zero client writes—throughput directly determines how fast the
    index exits `read_only`, while competing with **other indices** on the same
    `storage_daemon` node for the shared 4 HIGH + 4 LOW `Env::Default()` pools.
  - During `SYNC_REPLICA` (single-bucket rebuild), only that bucket is
    `read_only=true` (`sync_replica_op.cc:311`) with 1 source replica streaming
    to a fresh destination; other live buckets on the same slave still serve
    client traffic over the shared `Env` pools and disks.
  - **After** shuffle completes and buckets return to read-write
    (`!bucket_handle->read_only()`, `prune_keys_op.cc:126`), `PruneKeysOp` runs
    concurrently with live traffic on the **same replica**.

- [ ] **Live `SetOptions()` / `SetDBOptions()` Endpoint in the metadata store:**
  Expose an admin hook in metadata store to apply mutable CF/DB options online and
  eliminate rolling restarts for mutable parameters.

---

## 5. Telemetry, Logs & Guardrails (`scoring.py`, `search_space.py`)

- [ ] **Parse Periodic RocksDB `LOG` Statistics & Compaction Tables:**
  - metadata store already sets `options.statistics = rocksdb::CreateDBStatistics()`
    with `stats_dump_period_sec = 300` (`metadata_store/db/utils.cc:356-357`). Every
    5 minutes (and on close/compaction summaries), RocksDB writes full ticker
    counts, latency histograms, per-level Write Amplification (`W-Amp`),
    `CompMergeCPU(sec)`, and stall counts directly into `<bucket>/rocksdb/LOG`.
  - Add a parser in `ClusterBenchmarkRunner.collect_diagnostics()` to diff the
    `STATISTICS` and `Compaction Stats` blocks in `<bucket>/rocksdb/LOG` (plus
    `/varz`) before and after each workload window. This yields memtable/L0/L1+
    hit ratios, Bloom useful vs. false-positive counts, `WRITE_STALL` micros,
    pending compaction debt, and compaction CPU with zero C++ changes.

- [ ] **Expand `configs/search_space.json`:**
  Add `rocksdb_use_block_based_bloom_filter` (`true` -> `false`),
  `rocksdb_cache_index_and_filter_blocks`,
  `rocksdb_block_size_bytes`,
  `rocksdb_max_open_files`, and `Env` HIGH/LOW thread-pool flags.

---

## 6. Human Review, Reporting & Langfuse (`optimizer_agent/run_logger.py`)

- [ ] **Human-Reviewable Run Comparison & Decision Explorer (CLI + Canvas UI):**
  Build `python -m optimizer_agent.report <artifacts/runs/*.jsonl>` (and an
  interactive Canvas view) so an engineer can audit an entire tuning campaign
  at a glance:
  - Baseline mean, `stdev`, and `noise_k * stdev` threshold;
  - Turn-by-turn table showing knob diff, LLM thought/rationale, binary
    `good`/`bad` reasoning verdict, write/read throughput, P99 latencies, node
    RSS MB, CPU %, composite score, and `kept`/`reverted` status;
  - Direct links to each turn's Langfuse trace span for inspecting full prompts
    and tool outputs;
  - Side-by-side comparison across `--profile write`, `--profile read`,
    `--profile balanced`, and `--no-llm` hill-climbing runs.

- [ ] **Fine-Grained Sub-Turn Progress Events:**
  Emit separate `candidate_proposed`, `benchmark_started`, and `turn_completed`
  events if live dashboards need sub-turn status while a benchmark is running.

---

## 7. metadata store C++ Engine & Breaking RMW (`/opt/auto-tuner/main`)

- [ ] **Shared Node-Wide `rocksdb::Cache` (Dynamic Hot/Idle Bucket Pooling):**
  - *Clarification:* Sharded buckets have completely disjoint keyspaces and
    never share cached data blocks (RocksDB prefixes cache keys with a unique
    per-SST ID anyway).
  - *Why sharing one `NewLRUCache` per node helps:* Today `utils.cc:490`
    allocates a separate `32 MB` cache per `DataStore` (and `256 MB` per
    `AttributeStore`). If a node hosts 24 open buckets where 2 buckets are
    actively serving heavy backups/searches and 22 buckets sit idle, the 22
    idle buckets lock up cold cache quota while the 2 hot buckets thrash inside
    tiny `32 MB` islands. Worse, raising `block_cache_size_mb` to `128 MB`
    risks `24 x 128 MB = 3 GB` worst-case RAM growth as bucket counts scale.
    Sharing a single node-wide `NewLRUCache(N MB)` lets 100% of cache capacity
    flow dynamically to whichever buckets are active while enforcing one hard
    node-wide RAM ceiling regardless of open bucket count.

- [ ] **Implement `DocKeyComparator::FindShortestSeparator`:**
  - *Location:* `metadata_store/registry/comparator_function_registry.cc:116`.
  - *What this is:* Each RocksDB SST file is divided into `32 KB` data blocks
    and stores an Index Block with one separator key per data block so `Get()`
    and `Seek()` can binary-search which block holds a target key. If Block 1
    ends at `902001//corp/docs/2026/budget_final_v1.xlsx` and Block 2 starts at
    `902001//corp/docs/2026/forecast_q4.xlsx`, the index only needs a short key
    between them, such as `902001//corp/docs/2026/c`.
  - *Current bug:* `DocKeyComparator` compares `(parent_dir_before_last_slash,
    filename_after_last_slash)` and leaves `FindShortestSeparator` and
    `FindShortSuccessor` as empty `{}` no-ops. As a result, every 32 KB block's
    index entry stores the entire un-shortened file path (often 150 to 400
    bytes), inflating SST index blocks 3x to 5x in RAM and disk I/O.
  - *Safe fix:* When adjacent block boundary keys share the same `parent_dir`
    prefix, shorten the `filename` suffix using standard bytewise separator
    logic; when `parent_dir` differs and neither is a prefix of the other,
    shorten `parent_dir` and append `/` so `ParseKey()` preserves its `/`
    invariant.

- [ ] **Fix Unwired `AttributeStore` Flags (`attribute_store.cc:58, 144`):**
  Wire `FLAGS_store_partition_index_filters`
  (`kTwoLevelIndexSearch` + `partition_filters=true`) in
  `AttributeStore::Open()`, and raise `bloom_bits_per_key` from `3` (~24% FP)
  to `10` (~1% FP).

- [ ] **Batched `rocks_db_->MultiGet()`:**
  Replace serial single-key `Get()` loops in `GetDocumentsOp`
  (`get_documents_op.cc:448`) and `InsertDocumentAttribute`.

- [ ] **Break Backup Ingest RMW via Scoped `rocksdb::MergeOperator`:**
  Use blind `write_batch_->Merge()` (`FullMergeV2`) for document version
  appends/deletes (passing `should_index_in_lucene` and `DocumentStats` hints
  from backup SnapDiff, keeping synchronous `get_row()` only for rare Tag ops).

- [ ] **Schema v2 Append-Only Versioned Keys + `CompactionFilter` + WAL CDC:**
  Long-term elimination of monolithic `CrackedFileDocument` rewrites on both
  ingest and snapshot expiry.

- [ ] **Migration, Replica Sync & Post-Split Prune Optimizations (`SyncReplicaOp` / `ReplicateDocumentsOp` / `PruneKeysOp`):**
  - *`SYNC_REPLICA` vs `kMigrateKeys` Traffic Isolation & Write Pattern:*
    Neither `SYNC_REPLICA` nor `kMigrateKeys` receives concurrent client writes
    on the migrating replica itself (`sync_replica_op.cc:311` enforces
    `bucket_handle->read_only()`, and `kMigrateKeys` marks all buckets of that
    index `read_only`, `start_buckets_shuffle_copy_op.h:7`). However:
    1. **Shrinking the `read_only` window (`kMigrateKeys`) & cross-bucket `Env`
       starvation (`SYNC_REPLICA`):** `ReplicateDocumentsOp` calls
       `AddDocument(..., merge_function=nullptr)` (blind `Put`s), flushing every
       20k mutations / 8 MB plus a full `Flush(sync=true)` L0 barrier every 50k
       scanned docs (`sync_replica_op.cc:584`). With `max_write_buffer_number=2`
       and `16 MiB` memtables, destination buckets stall on flushes/L0 and tie up
       the process-wide 4+4 `Env::Default()` threads needed by **other live
       buckets/indices** on the same slave.
    2. **Zero-compaction bulk load for `SYNC_REPLICA`:** Because `SYNC_REPLICA`
       streams from **1 read-only source replica** in sorted key order into a
       **brand-new empty destination replica**, destination can write directly
       via `rocksdb::SstFileWriter` + `IngestExternalFile()` (or physical
       checkpoint copy), bypassing MemTable, Flush, and L0->L1 compaction
       entirely. (By contrast, during `kMigrateKeys` shuffle, surviving
       destination buckets already hold pre-existing keys and may receive flows
       from multiple source buckets, so `IngestExternalFile` cannot skip overlap
       checks.)
  - *Hidden Unsorted RMW in `kMigrateKeys` Attribute Cleanup (`data_store.cc:2025-2078`):*
    During `kMigrateKeys` into a non-empty surviving bucket (or retried
    `SYNC_REPLICA`), if `FLAGS_store_cleanup_attributes_on_replication` is
    enabled, `ReplicateDocumentsOp` opens `DataStore::Writer` with
    `lower_bound=nullptr` (`replicate_documents_op.cc:207`) even though each
    `SyncReplicaOp` RPC batch arrives sorted by `DocKeyComparator`—causing
    `ExtractAndIndexDocumentAttributes()` to do synchronous single-key
    `GetRow(id)` point lookups per doc instead of a sorted `lookup_iterator_`
    (or `MultiGet`).
  - *Same-Replica Live Contention in Post-Unlock `PruneKeysOp` (`prune_keys_op.cc:125-260`):*
    `PruneKeysOp` explicitly skips `read_only` buckets (`prune_keys_op.cc:126`)
    and **only starts after migration finishes and the bucket flips back to
    read-write**! Once live client writes/reads resume on that replica,
    `PruneKeysOp` scans the entire bucket every 30m, reads/purges attributes,
    writes `WriteBatch::Delete` point tombstones into MemTables, and calls
    `Flush(sync=true)` every 15m—directly competing on the **same replica** and
    poisoning `ScanDocuments` / `lookup_iterator_->Next()` until tombstones
    compact to the bottommost level. Dropping non-owned shard hashes inside a
    `rocksdb::CompactionFilter` eliminates this post-unlock tombstone storm.

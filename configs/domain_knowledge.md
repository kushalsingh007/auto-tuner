# metadata store RocksDB 6.4.6 Domain Knowledge Card

Key architecture rules for choosing RocksDB parameter moves in the metadata store:

1. **Per-Bucket Memory Multiplication:**
   - Each node hosts multiple open bucket replicas (`open_datastores`).
   - `rocksdb_write_buffer_size_bytes` (default `16 MiB` x `2`
     memtables) and `rocksdb_block_cache_size_mb` (default `32 MB`
     unshared LRU cache) are allocated **per open bucket**, not per node.
   - Raising memtable or block-cache sizes multiplies RSS across all open
     buckets and competes for RAM with the co-located `search_index_jvm` JVM.

2. **Bloom Filters & Read-Modify-Write (RMW) Lookups:**
   - Default Bloom filter uses `4` bits/key (`~15%` false-positive rate) in
     deprecated block-based mode after binary-searching unshortened path keys
     in `32 KiB` SST blocks.
   - Workloads with high `unseen_key_gets` or `rmw_gets` benefit directly from
     increasing `rocksdb_bloom_filter_num_bits_per_key` (`8` or
     `10` bits) and sizing `block_cache_size_mb` to reduce negative-read I/O.

3. **Write Path, Explicit Commit Flushes & L0 Coupling:**
   - `rocksdb_use_wal` is `false` (`disableWAL=true`, `sync=false`).
     Streaming batches (`commit=false`) ACK from RAM; `commit=true` RPCs queue in
     `enqueue_commit` (`store_delayed_commit_interval_secs=15`) and only
     ACK **after** `DataStore.commit()` calls `rocks_db_->Flush()` (writing an
     L0 `.sst` + `MANIFEST`).
   - Because `Commit()` force-flushes MemTables every ~15s even if under-full,
     raising `write_buffer_size` (`16 MiB` default) only cuts L0 flush count when
     a bucket ingests `>16 MiB` within one commit window; under trickle/moderate
     commits it wastes per-bucket RAM while still spraying small L0 SSTs.
   - Default `level0_file_num_compaction_trigger` is `8`. Raising it (`12`) can
     absorb write bursts, but increases L0 file fan-out on point `Get` and RMW
     lookups. Lowering it (`4` or `6`) speeds up point reads at higher write
     amplification.
   - Keep `max_bytes_for_level_base` roughly `8x` to `10x`
     `target_file_size_base_bytes` (patched `6.4.6` uses static per-level file
     sizing).
   - Background threads (`Env::Default()`) are shared process-wide; raising
     `max_background_jobs` helps drain flush/compaction backlogs at higher CPU.

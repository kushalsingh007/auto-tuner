# RocksDB Patches Applied in Toolchain2 (`v6.4.6` & Cloud `v6.7.3`)

Exact patch inventory verified from `toolchain/main/packages.ini:996-1014` and
applied locally on `/opt/auto-tuner/rocksdb-6.4.6` (branch
`rocksdb-6.4.6-patched`; run `git diff v6.4.6..rocksdb-6.4.6-patched` to view
the full 41-file source diff).

---

## 1. On-Premises RocksDB (`v6.4.6` — `//:rocksdb`)

Upstream base: `facebook/rocksdb` tag `v6.4.6` (`e3169e3ea8`), built via
`toolchain/main/packages/rocksdb/rocksdb.build` with Snappy, LZ4, ZSTD, Zlib,
BZip2, `PORTABLE=ON`, `FORCE_SSE42=ON`, `-DUSE_CUSTOM_CRC32`, and
`WITH_JEMALLOC=OFF`.

### Applied Patches

1. **`0001-Don-t-compile-tool-libraries.patch`** (`CMakeLists.txt`):
   - Removes `tools/db_bench_tool.cc`, `tools/trace_analyzer_tool.cc`, and
     `tools/block_cache_trace_analyzer.cc` from `librocksdb.so` (and asserts
     `db_bench` is absent from the shared library) to prevent gflag symbol
     collisions with `main`.
2. **`rocksdb-6.4.6.patch`** (core runtime behavior changes):
   - **`MaxFileSizeForLevel` scaling revert (`options/cf_options.cc:94-112`):**
     Reverts upstream PR `#3229` (RocksDB issue `#6350`) with `#if 0`. Always
     returns `cf_options.max_file_size[level]` instead of indexing
     `level - base_level`, even if `level_compaction_dynamic_level_bytes=true`.
   - **Flush-to-MANIFEST barrier & `FlushReason::kExportTrigger`
     (`db/db_impl/db_impl_compaction_flush.cc`, `db/flush_job.cc`,
     `db/memtable_list.cc`, `utilities/checkpoint/checkpoint_impl.cc`):**
     Fixes `#5892` (`OnFlushCompleted` firing before MANIFEST write) and `#8046`
     (`WaitForFlushMemTables` returning before all immutable memtables commit
     during `Checkpoint::ExportColumnFamily`).
   - **`AutoRollLogger::LogHeader` memory-leak guard
     (`logging/auto_roll_logger.cc:225-235`):** `#if 0` disables
     `headers_.push_back(data)` (`ENG-38768`) so repeated option dumps or
     replica shuffles do not accumulate unbounded header strings in RAM or
     exceed `max_log_file_size`.
   - **Batched MANIFEST commit during WAL recovery
     (`db/db_impl/db_impl_open.cc:1015-1039`):** Batches `VersionEdit`s across
     column families into a single `versions_->LogAndApply()` call (`#5856`).
   - **InternalKey comparison for SST ingestion & CF import
     (`db/external_sst_file_ingestion_job.cc`,
     `db/import_column_family_job.cc`):** Uses `sstableKeyCompare` on
     `smallest_internal_key` / `largest_internal_key` rather than `user_key` so
     range tombstones do not trigger false overlap errors (`#5649`, `#6663`).
   - **Zero-byte encrypted WAL recovery fix (`env/env_encryption.cc`):**
     Short-circuits zero-length WAL files before reading encryption prefixes
     (`#7924`).
   - **Custom SSE4.2 `crc32q` toggle (`include/rocksdb/options.h`,
     `util/crc32c.cc`):** Adds `DBOptions::use_custom_fastcrc` (default `true`).
3. **`0001-Fallback-to-custom-crc32-when-the-flag-is-set.patch`**
   (`util/crc32c.cc`): Routes `crc32c_3way` through `Fast_CRC32` when
   `enable_custom_crc32_` is enabled alongside PCLMUL builds.
4. **`cstdint.patch`, `metadata_gcc14.patch`, and `<cstdint>` header injects:**
   GCC 14 / GCC 15 C++ standard library fixes (`include/rocksdb/metadata.h`
   struct declaration ordering and missing `<cstdint>` includes).

---

## 2. Cloud / DMaaS RocksDB (`rocksdb-cloud v6.7.3`)

Used only when `//:dmaas-aws-deployment` (`ROCKSDB_CLOUD`) is selected in Bazel
(`toolchain/main/packages/rocksdb-cloud/rocksdb-cloud.build`):

1. **`rocksdb-cloud-6.7.3.patch`:** Configurable `AWS_SDK` build path, AWS STS
   `AssumeRole` temporary credentials, and configurable
   `obsolete_file_deletion_delay_secs` on `CloudEnvOptions`.
2. **`rocksdb-cloud-6.7.3-p01_copy_cloud_object.patch`:** Missing `/` separator
   fix in `CopyCloudObjects`.
3. **`rocksdb-cloud-6.7.3-p02_azure_integration.patch`:** Exposes `CloudEnvImpl`
   for metadata store Azure integration.
4. **`rocksdb-cloud-6.7.3-p03_cloudmanifest_init_fix.patch`:** Fixes corruption
   from inconsistent `CLOUDMANIFEST` initialization.
5. **`rocksdb-cloud-6.7.3-p04_jobexecutor_race_fix.patch`:** Fixes a
   use-after-free race in `detail::JobExecutor` and drains `doDeleteFile()`
   callbacks in `~AwsEnv()` (`ENG-622574`).

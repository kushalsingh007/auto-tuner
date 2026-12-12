"""Binary RocksDB 6.4 query-trace reader and workload profiler.

Purpose:
  Streams binary RocksDB `.trace` files captured by `rocksdb::DB::StartTrace()`
  (distinct from Langfuse/LLM execution traces) and summarizes them into a
  compact JSON dictionary (`WorkloadProfile.summary()`) that fits inside an LLM
  prompt. Classifies operations into WriteBatches (puts, deletes, merges, range
  deletes), cold/unseen point `Get`s, repeat `Get`s, Read-Modify-Write
  (`Get`-before-`Put`) pairs, and iterator `Seek`s.

Binary record framing (RocksDB trace format 0.1):
  `[8-byte uint64 timestamp_us][1-byte trace_type][4-byte uint32 len][payload]`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

TRACE_MAGIC = b"feedcafedeadbeef"
RECORD_HEADER = struct.Struct("<QBI")
_IO_BUFFER_BYTES = 4 * 1024 * 1024

TRACE_BEGIN = 1
TRACE_END = 2
TRACE_WRITE = 3
TRACE_GET = 4
TRACE_ITERATOR_SEEK = 5
TRACE_ITERATOR_SEEK_FOR_PREV = 6

# WriteBatch entry tags from RocksDB 6.4.6 `db/dbformat.h` (`ValueType`).
_TAG_DELETION = 0x0
_TAG_VALUE = 0x1
_TAG_MERGE = 0x2
_TAG_LOG_DATA = 0x3
_TAG_CF_DELETION = 0x4
_TAG_CF_VALUE = 0x5
_TAG_CF_MERGE = 0x6
_TAG_SINGLE_DELETION = 0x7
_TAG_CF_SINGLE_DELETION = 0x8
_TAG_NOOP = 0xD
_TAG_CF_RANGE_DELETION = 0xE
_TAG_RANGE_DELETION = 0xF
_TAG_CF_BLOB_INDEX = 0x10
_TAG_BLOB_INDEX = 0x11

_CF_TAG_TO_BASE = {
    _TAG_CF_VALUE: _TAG_VALUE,
    _TAG_CF_DELETION: _TAG_DELETION,
    _TAG_CF_MERGE: _TAG_MERGE,
    _TAG_CF_SINGLE_DELETION: _TAG_SINGLE_DELETION,
    _TAG_CF_RANGE_DELETION: _TAG_RANGE_DELETION,
    _TAG_CF_BLOB_INDEX: _TAG_BLOB_INDEX,
}


class TraceFormatError(ValueError):
    """Raised when a `.trace` file lacks valid RocksDB framing or magic."""


@dataclass(frozen=True)
class TraceRecord:
    """One raw record decoded from a RocksDB `.trace` stream."""

    ts_micros: int
    type: int
    payload: bytes


@dataclass
class SizeStats:
    """Incremental count, sum, and maximum byte-size accumulator."""

    count: int = 0
    total: int = 0
    max: int = 0

    def add(self, size: int) -> None:
        """Records one observed byte length."""
        self.count += 1
        self.total += size
        if size > self.max:
            self.max = size

    @property
    def mean(self) -> float:
        """Arithmetic mean of recorded sizes (`0.0` if empty)."""
        return self.total / self.count if self.count else 0.0


@dataclass
class WorkloadProfile:
    """Aggregated operation and size statistics for a single `.trace` file."""

    path: str
    header: str = ""
    records: int = 0
    first_ts: int = 0
    last_ts: int = 0
    writes: int = 0
    gets: int = 0
    seeks: int = 0
    prev_seeks: int = 0
    other: int = 0
    puts: int = 0
    deletes: int = 0
    merges: int = 0
    range_deletes: int = 0
    unseen_key_gets: int = 0
    known_key_gets: int = 0
    rmw_gets: int = 0
    unique_read_keys: int = 0
    unique_write_keys: int = 0
    unique_key_prefixes: int = 0
    key_tracking_capped: bool = False
    write_batch_bytes: SizeStats = field(default_factory=SizeStats)
    batch_entries: SizeStats = field(default_factory=SizeStats)
    put_key_bytes: SizeStats = field(default_factory=SizeStats)
    put_value_bytes: SizeStats = field(default_factory=SizeStats)
    read_key_bytes: SizeStats = field(default_factory=SizeStats)
    truncated: bool = False

    @property
    def duration_secs(self) -> float:
        """Elapsed wall time between first and last traced operation."""
        return (
            (self.last_ts - self.first_ts) / 1e6
            if self.last_ts > self.first_ts
            else 0.0
        )

    @property
    def write_ops(self) -> int:
        """Total individual key mutations across all traced WriteBatches."""
        return self.puts + self.deletes + self.merges + self.range_deletes

    @property
    def total_reads(self) -> int:
        """Total point `Get` plus iterator `Seek` / `SeekForPrev` calls."""
        return self.gets + self.seeks + self.prev_seeks

    def rate(self, count: int) -> float:
        """Computes operations/sec over `duration_secs`."""
        return count / self.duration_secs if self.duration_secs else 0.0

    def summary(self) -> dict[str, Any]:
        """Returns a compact JSON-serializable workload summary dictionary."""
        reads = self.total_reads
        total_write_ops = self.write_ops
        return {
            "path": self.path,
            "header": self.header,
            "duration_secs": round(self.duration_secs, 1),
            "records": self.records,
            "write_batches": self.writes,
            "write_ops": total_write_ops,
            "gets": self.gets,
            "seeks": self.seeks,
            "prev_seeks": self.prev_seeks,
            "read_write_ratio": (
                round(reads / total_write_ops, 3) if total_write_ops else None
            ),
            "reads_per_write_batch": (
                round(reads / self.writes, 3) if self.writes else None
            ),
            "write_batches_per_sec": round(self.rate(self.writes), 1),
            "write_ops_per_sec": round(self.rate(total_write_ops), 1),
            "point_reads_per_sec": round(self.rate(self.gets), 1),
            "seeks_per_sec": round(self.rate(self.seeks + self.prev_seeks), 1),
            "ingest_mb_per_sec": round(
                self.rate(self.write_batch_bytes.total) / 1e6, 2
            ),
            "puts": self.puts,
            "deletes": self.deletes,
            "merges": self.merges,
            "range_deletes": self.range_deletes,
            "unseen_key_gets": self.unseen_key_gets,
            "known_key_gets": self.known_key_gets,
            "rmw_gets": self.rmw_gets,
            "unique_read_keys": self.unique_read_keys,
            "unique_write_keys": self.unique_write_keys,
            "unique_key_prefixes": self.unique_key_prefixes,
            "key_tracking_capped": self.key_tracking_capped,
            "mean_batch_entries": round(self.batch_entries.mean, 1),
            "mean_batch_kb": round(self.write_batch_bytes.mean / 1024, 1),
            "mean_key_bytes": round(self.put_key_bytes.mean, 1),
            "mean_value_bytes": round(self.put_value_bytes.mean, 1),
            "max_value_bytes": self.put_value_bytes.max,
            "mean_read_key_bytes": round(self.read_key_bytes.mean, 1),
            "truncated": self.truncated,
        }

    def to_dict(self) -> dict[str, Any]:
        """Returns the full nested dataclass dictionary."""
        return asdict(self)


@dataclass
class _KeyTracker:
    """Bounded 64-bit hash tracker classifying cold Gets vs. RMW Gets."""

    max_keys: int = 5_000_000
    read_keys: set[int] = field(default_factory=set)
    written_keys: set[int] = field(default_factory=set)
    pending_unseen_gets: set[int] = field(default_factory=set)
    prefixes: set[int] = field(default_factory=set)
    capped: bool = False

    def _hash64(self, raw_bytes: bytes) -> int:
        digest = hashlib.blake2b(raw_bytes, digest_size=8).digest()
        return int.from_bytes(digest, "little")

    def _record_prefix(self, key: bytes) -> None:
        if self.capped:
            return
        slash_idx = key.rfind(b"/")
        prefix = key[:slash_idx] if slash_idx > 0 else key
        self.prefixes.add(self._hash64(prefix))

    def on_get(self, profile: WorkloadProfile, key: bytes) -> None:
        key_hash = self._hash64(key)
        if key_hash in self.written_keys:
            profile.known_key_gets += 1
        else:
            profile.unseen_key_gets += 1
            if not self.capped:
                self.pending_unseen_gets.add(key_hash)
        if not self.capped:
            self.read_keys.add(key_hash)
            self._record_prefix(key)
            if len(self.read_keys) + len(self.written_keys) > self.max_keys:
                self.capped = True

    def on_write_key(self, profile: WorkloadProfile, key: bytes) -> None:
        key_hash = self._hash64(key)
        if key_hash in self.pending_unseen_gets:
            self.pending_unseen_gets.discard(key_hash)
            profile.rmw_gets += 1
        if not self.capped:
            self.written_keys.add(key_hash)
            self._record_prefix(key)
            if len(self.read_keys) + len(self.written_keys) > self.max_keys:
                self.capped = True

    def finalize(self, profile: WorkloadProfile) -> None:
        profile.unique_read_keys = len(self.read_keys)
        profile.unique_write_keys = len(self.written_keys)
        profile.unique_key_prefixes = len(self.prefixes)
        profile.key_tracking_capped = self.capped


def _iter_records_internal(
    stream: BinaryIO,
    partial_flag: list[bool] | None = None,
) -> Iterator[TraceRecord]:
    while True:
        head = stream.read(RECORD_HEADER.size)
        if not head:
            return
        if len(head) < RECORD_HEADER.size:
            if partial_flag is not None:
                partial_flag.append(True)
            return
        ts_micros, rtype, length = RECORD_HEADER.unpack(head)
        payload = stream.read(length)
        if len(payload) < length:
            if partial_flag is not None:
                partial_flag.append(True)
            return
        yield TraceRecord(ts_micros, rtype, payload)


def iter_records(stream: BinaryIO) -> Iterator[TraceRecord]:
    """Yields `TraceRecord`s until EOF, stopping cleanly on truncated tail."""
    return _iter_records_internal(stream)


def _decode_varint32(buf: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    buf_len = len(buf)
    while True:
        if pos >= buf_len:
            raise TraceFormatError("truncated varint")
        byte_val = buf[pos]
        pos += 1
        result |= (byte_val & 0x7F) << shift
        if not (byte_val & 0x80):
            return result, pos
        shift += 7
        if shift > 28:
            raise TraceFormatError("varint32 too long")


def _decode_slice_bounds(buf: bytes, pos: int) -> tuple[int, int, int]:
    length, start = _decode_varint32(buf, pos)
    end = start + length
    if end > len(buf):
        raise TraceFormatError("truncated slice")
    return length, start, end


def _decode_write_batch(
    profile: WorkloadProfile,
    rep: bytes,
    tracker: _KeyTracker,
) -> None:
    profile.write_batch_bytes.add(len(rep))
    if len(rep) < 12:
        return
    (entry_count,) = struct.unpack_from("<I", rep, 8)
    profile.batch_entries.add(entry_count)
    pos = 12
    rep_len = len(rep)
    try:
        while pos < rep_len:
            tag = rep[pos]
            pos += 1
            if tag == _TAG_NOOP:
                continue
            if tag in _CF_TAG_TO_BASE:
                _, pos = _decode_varint32(rep, pos)
                tag = _CF_TAG_TO_BASE[tag]
            if tag in (_TAG_VALUE, _TAG_MERGE, _TAG_BLOB_INDEX):
                key_len, key_start, key_end = _decode_slice_bounds(rep, pos)
                val_len, _, pos = _decode_slice_bounds(rep, key_end)
                tracker.on_write_key(profile, rep[key_start:key_end])
                if tag in (_TAG_VALUE, _TAG_BLOB_INDEX):
                    profile.puts += 1
                    profile.put_key_bytes.add(key_len)
                    profile.put_value_bytes.add(val_len)
                else:
                    profile.merges += 1
            elif tag in (_TAG_DELETION, _TAG_SINGLE_DELETION):
                _, key_start, pos = _decode_slice_bounds(rep, pos)
                tracker.on_write_key(profile, rep[key_start:pos])
                profile.deletes += 1
            elif tag == _TAG_RANGE_DELETION:
                _, _, key_end = _decode_slice_bounds(rep, pos)
                _, _, pos = _decode_slice_bounds(rep, key_end)
                profile.range_deletes += 1
            elif tag == _TAG_LOG_DATA:
                _, _, pos = _decode_slice_bounds(rep, pos)
            else:
                # Transaction markers (XID) or WAL-only tags end decoding.
                return
    except TraceFormatError:
        return


def _decode_cf_and_key(payload: bytes) -> bytes | None:
    if len(payload) < 4:
        return None
    try:
        _, start, end = _decode_slice_bounds(payload, 4)
    except TraceFormatError:
        return None
    return payload[start:end]


def profile_trace(
    path: str | Path,
    max_records: int | None = None,
    max_tracked_keys: int = 5_000_000,
) -> WorkloadProfile:
    """Streams one `.trace` file and returns its `WorkloadProfile`.

    Args:
        path: Path to a binary RocksDB `.trace` file.
        max_records: Optional cap on records read (`None` reads full file).
        max_tracked_keys: Maximum hashed keys tracked in memory for RMW stats.

    Returns:
        Populated `WorkloadProfile`.

    Raises:
        TraceFormatError: If the trace header lacks `TRACE_MAGIC`.
    """
    profile = WorkloadProfile(path=str(path))
    tracker = _KeyTracker(max_keys=max_tracked_keys)
    partial: list[bool] = []
    limit = max_records if (max_records and max_records > 0) else None

    with open(path, "rb", buffering=_IO_BUFFER_BYTES) as stream:
        records = _iter_records_internal(stream, partial_flag=partial)
        first = next(records, None)
        if first is None:
            if partial:
                profile.truncated = True
            return profile
        if not first.payload.startswith(TRACE_MAGIC):
            raise TraceFormatError(f"{path}: missing trace magic")
        profile.header = first.payload.decode(errors="replace").strip()

        for rec in records:
            if rec.type == TRACE_END:
                break
            profile.records += 1
            if not profile.first_ts:
                profile.first_ts = rec.ts_micros
            profile.last_ts = rec.ts_micros
            if rec.type == TRACE_WRITE:
                profile.writes += 1
                _decode_write_batch(profile, rec.payload, tracker)
            elif rec.type == TRACE_GET:
                profile.gets += 1
                key = _decode_cf_and_key(rec.payload)
                if key is not None:
                    profile.read_key_bytes.add(len(key))
                    tracker.on_get(profile, key)
            elif rec.type == TRACE_ITERATOR_SEEK:
                profile.seeks += 1
                key = _decode_cf_and_key(rec.payload)
                if key is not None:
                    profile.read_key_bytes.add(len(key))
            elif rec.type == TRACE_ITERATOR_SEEK_FOR_PREV:
                profile.prev_seeks += 1
                key = _decode_cf_and_key(rec.payload)
                if key is not None:
                    profile.read_key_bytes.add(len(key))
            else:
                profile.other += 1
            if limit and profile.records >= limit:
                profile.truncated = True
                break

    if partial:
        profile.truncated = True
    tracker.finalize(profile)
    return profile


def find_traces(root: str | Path) -> list[Path]:
    """Recursively lists all `.trace` files under `root` in sorted order."""
    return sorted(Path(root).rglob("*.trace"))


def _merge_size_stats(stats_list: list[SizeStats]) -> SizeStats:
    merged = SizeStats()
    for item in stats_list:
        merged.count += item.count
        merged.total += item.total
        if item.max > merged.max:
            merged.max = item.max
    return merged


def aggregate(profiles: list[WorkloadProfile]) -> dict[str, Any]:
    """Combines multiple per-replica `WorkloadProfile`s into cluster totals."""
    if not profiles:
        return {}
    summaries = [prof.summary() for prof in profiles]
    total_keys = (
        "records",
        "write_batches",
        "write_ops",
        "gets",
        "seeks",
        "prev_seeks",
        "puts",
        "deletes",
        "merges",
        "range_deletes",
        "unseen_key_gets",
        "known_key_gets",
        "rmw_gets",
    )
    totals = {key: sum(s[key] for s in summaries) for key in total_keys}

    batch_bytes = _merge_size_stats([p.write_batch_bytes for p in profiles])
    batch_entries = _merge_size_stats([p.batch_entries for p in profiles])
    put_keys = _merge_size_stats([p.put_key_bytes for p in profiles])
    put_vals = _merge_size_stats([p.put_value_bytes for p in profiles])
    read_keys = _merge_size_stats([p.read_key_bytes for p in profiles])

    reads = totals["gets"] + totals["seeks"] + totals["prev_seeks"]
    write_ops = totals["write_ops"]
    write_batches = totals["write_batches"]
    num_replicas = len(summaries)

    return {
        "replica_traces": len(profiles),
        "header": profiles[0].header,
        "totals": totals,
        "mean_duration_secs": round(
            sum(s["duration_secs"] for s in summaries) / num_replicas, 1
        ),
        "mean_ingest_mb_per_sec_per_replica": round(
            sum(s["ingest_mb_per_sec"] for s in summaries) / num_replicas, 2
        ),
        "mean_write_batches_per_sec_per_replica": round(
            sum(s["write_batches_per_sec"] for s in summaries) / num_replicas,
            1,
        ),
        "mean_write_ops_per_sec_per_replica": round(
            sum(s["write_ops_per_sec"] for s in summaries) / num_replicas, 1
        ),
        "mean_point_reads_per_sec_per_replica": round(
            sum(s["point_reads_per_sec"] for s in summaries) / num_replicas, 1
        ),
        "mean_seeks_per_sec_per_replica": round(
            sum(s["seeks_per_sec"] for s in summaries) / num_replicas, 1
        ),
        "mean_batch_entries": round(batch_entries.mean, 1),
        "mean_batch_kb": round(batch_bytes.mean / 1024, 1),
        "mean_key_bytes": round(put_keys.mean, 1),
        "mean_value_bytes": round(put_vals.mean, 1),
        "max_value_bytes": put_vals.max,
        "mean_read_key_bytes": round(read_keys.mean, 1),
        "read_write_ratio": (
            round(reads / write_ops, 3) if write_ops else None
        ),
        "reads_per_write_batch": (
            round(reads / write_batches, 3) if write_batches else None
        ),
        "any_truncated": any(p.truncated for p in profiles),
    }


def summarize_trace_path(
    trace_path: str | Path,
    max_records: int = 0,
    max_files: int = 0,
) -> dict[str, Any]:
    """Summarizes either a single `.trace` file or a directory of `.trace`s."""
    target = Path(trace_path)
    limit = max_records if max_records > 0 else None
    if target.is_file():
        return profile_trace(target, max_records=limit).summary()
    files = find_traces(target)
    if not files:
        raise SystemExit(f"no .trace files under {trace_path}")
    if max_files > 0:
        files = files[:max_files]
    return aggregate([profile_trace(f, max_records=limit) for f in files])


def main() -> None:
    """Standalone CLI for inspecting a `.trace` file or trace folder."""
    parser = argparse.ArgumentParser(
        description="Profile RocksDB 6.4 query trace files."
    )
    parser.add_argument(
        "trace",
        help="Path to a .trace file or directory of .trace files",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Max records per file (0 = read full file)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Max .trace files when given a directory (0 = all files)",
    )
    args = parser.parse_args()
    out = summarize_trace_path(args.trace, args.max_records, args.max_files)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

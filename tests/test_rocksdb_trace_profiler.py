"""Unit tests for rocksdb_trace_profiler.py binary reader and summarizer."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from optimizer_agent import rocksdb_trace_profiler


def _varint(val: int) -> bytes:
    out = bytearray()
    while val >= 0x80:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.append(val)
    return bytes(out)


def _lp_slice(data: bytes) -> bytes:
    return _varint(len(data)) + data


def _encode_record(ts_micros: int, rtype: int, payload: bytes) -> bytes:
    return (
        rocksdb_trace_profiler.RECORD_HEADER.pack(
            ts_micros, rtype, len(payload)
        )
        + payload
    )


def _header_record(ts_micros: int = 1_000_000) -> bytes:
    header = (
        rocksdb_trace_profiler.TRACE_MAGIC
        + b"\tTrace Version: 0.1\tRocksDB Version: 6.4"
        + b"\tFormat: Timestamp OpType Payload\n"
    )
    return _encode_record(ts_micros, rocksdb_trace_profiler.TRACE_BEGIN, header)


def _get_record(ts_micros: int, key: bytes, cf_id: int = 0) -> bytes:
    return _encode_record(
        ts_micros,
        rocksdb_trace_profiler.TRACE_GET,
        struct.pack("<I", cf_id) + _lp_slice(key),
    )


def _seek_record(
    ts_micros: int,
    key: bytes,
    cf_id: int = 0,
    prev: bool = False,
) -> bytes:
    rtype = (
        rocksdb_trace_profiler.TRACE_ITERATOR_SEEK_FOR_PREV
        if prev
        else rocksdb_trace_profiler.TRACE_ITERATOR_SEEK
    )
    return _encode_record(
        ts_micros, rtype, struct.pack("<I", cf_id) + _lp_slice(key)
    )


def _write_batch_record(
    ts_micros: int,
    ops: list[bytes],
    count: int | None = None,
    seq: int = 1,
) -> bytes:
    actual_count = len(ops) if count is None else count
    rep = struct.pack("<QI", seq, actual_count) + b"".join(ops)
    return _encode_record(ts_micros, rocksdb_trace_profiler.TRACE_WRITE, rep)


def _op_put(key: bytes, val: bytes, cf_id: int | None = None) -> bytes:
    if cf_id is None:
        return b"\x01" + _lp_slice(key) + _lp_slice(val)
    return b"\x05" + _varint(cf_id) + _lp_slice(key) + _lp_slice(val)


def _op_delete(key: bytes, cf_id: int | None = None) -> bytes:
    if cf_id is None:
        return b"\x00" + _lp_slice(key)
    return b"\x04" + _varint(cf_id) + _lp_slice(key)


def _op_merge(key: bytes, val: bytes) -> bytes:
    return b"\x02" + _lp_slice(key) + _lp_slice(val)


def _op_range_delete(start: bytes, end: bytes) -> bytes:
    return b"\x0f" + _lp_slice(start) + _lp_slice(end)


def test_read_write_ratio_uses_write_ops_not_batches(tmp_path: Path) -> None:
    """Batched Puts inside one WriteBatch must use write_ops for ratio."""
    trace_file = tmp_path / "rmw.trace"
    ops = []
    chunks = [_header_record(1_000_000)]
    for i in range(100):
        key = f"/dir/file_{i}".encode()
        chunks.append(_get_record(1_000_000 + i * 1000, key))
        ops.append(_op_put(key, b"v" * 58))
    chunks.append(_write_batch_record(2_000_000, ops))
    chunks.append(
        _encode_record(2_000_000, rocksdb_trace_profiler.TRACE_END, b"")
    )
    trace_file.write_bytes(b"".join(chunks))

    summary = rocksdb_trace_profiler.profile_trace(trace_file).summary()
    assert summary["write_batches"] == 1
    assert summary["write_ops"] == 100
    assert summary["gets"] == 100
    assert summary["read_write_ratio"] == 1.0
    assert summary["reads_per_write_batch"] == 100.0
    assert summary["write_ops_per_sec"] == 100.0
    assert summary["point_reads_per_sec"] == 100.0


def test_rmw_and_key_locality_classification(tmp_path: Path) -> None:
    """Distinguishes cold Gets, repeat Gets, RMW Gets, and key prefixes."""
    trace_file = tmp_path / "locality.trace"
    chunks = [
        _header_record(1_000_000),
        _get_record(1_100_000, b"dirA/file1"),
        _get_record(1_200_000, b"dirA/missing"),
        _write_batch_record(
            1_500_000,
            [
                _op_put(b"dirA/file1", b"payload1"),
                _op_put(b"dirB/file3", b"payload3"),
            ],
        ),
        _get_record(1_800_000, b"dirA/file1"),
        _get_record(2_000_000, b"dirB/file3"),
    ]
    trace_file.write_bytes(b"".join(chunks))

    summary = rocksdb_trace_profiler.profile_trace(trace_file).summary()
    assert summary["gets"] == 4
    assert summary["unseen_key_gets"] == 2
    assert summary["known_key_gets"] == 2
    assert summary["rmw_gets"] == 1
    assert summary["unique_read_keys"] == 3
    assert summary["unique_write_keys"] == 2
    assert summary["unique_key_prefixes"] == 2


def test_write_batch_handles_noop_cf_ops_and_prev_seeks(tmp_path: Path) -> None:
    """A kTypeNoop (0x0D) tag has 0 payload bytes and must not abort."""
    trace_file = tmp_path / "batch_tags.trace"
    noop_and_ops = [
        b"\x0d",
        _op_put(b"p/k1", b"val1", cf_id=2),
        _op_delete(b"p/k2", cf_id=2),
        _op_merge(b"p/k3", b"delta"),
        _op_range_delete(b"p/a", b"p/z"),
    ]
    chunks = [
        _header_record(1_000_000),
        _write_batch_record(1_500_000, noop_and_ops, count=4),
        _seek_record(1_600_000, b"p/k1", prev=False),
        _seek_record(1_700_000, b"p/k3", prev=True),
    ]
    trace_file.write_bytes(b"".join(chunks))

    summary = rocksdb_trace_profiler.profile_trace(trace_file).summary()
    assert summary["puts"] == 1
    assert summary["deletes"] == 1
    assert summary["merges"] == 1
    assert summary["range_deletes"] == 1
    assert summary["write_ops"] == 4
    assert summary["seeks"] == 1
    assert summary["prev_seeks"] == 1
    assert summary["seeks_per_sec"] == pytest.approx(2 / 0.2, rel=1e-2)


def test_partial_trailing_record_sets_truncated_flag(tmp_path: Path) -> None:
    """Partial final record at max_trace_file_size sets truncated=True."""
    trace_file = tmp_path / "cut.trace"
    valid = _header_record(1_000_000) + _get_record(2_000_000, b"dir/k1")
    partial = _get_record(3_000_000, b"dir/truncated_key")[:-5]
    trace_file.write_bytes(valid + partial)

    prof = rocksdb_trace_profiler.profile_trace(trace_file)
    assert prof.gets == 1
    assert prof.truncated is True


def test_aggregate_weights_means_by_counts_and_includes_range_deletes(
    tmp_path: Path,
) -> None:
    t1 = tmp_path / "r1.trace"
    t2 = tmp_path / "r2.trace"

    ops1 = [_op_put(f"d/k{i}".encode(), b"x" * 10) for i in range(100)]
    t1.write_bytes(
        _header_record(1_000_000) + _write_batch_record(2_000_000, ops1)
    )

    ops2 = [_op_put(b"d/big", b"y" * 1010), _op_range_delete(b"d/a", b"d/b")]
    t2.write_bytes(
        _header_record(1_000_000) + _write_batch_record(2_000_000, ops2)
    )

    agg = rocksdb_trace_profiler.aggregate(
        [
            rocksdb_trace_profiler.profile_trace(t1),
            rocksdb_trace_profiler.profile_trace(t2),
        ]
    )
    assert agg["totals"]["puts"] == 101
    assert agg["totals"]["range_deletes"] == 1
    assert agg["totals"]["write_ops"] == 102
    assert agg["mean_value_bytes"] == pytest.approx(2010 / 101, abs=0.1)


def test_summarize_trace_path_aggregates_directory(tmp_path: Path) -> None:
    sub1 = tmp_path / "bucket_0"
    sub2 = tmp_path / "bucket_1"
    sub1.mkdir()
    sub2.mkdir()
    (sub1 / "1.trace").write_bytes(
        _header_record(1_000_000) + _get_record(2_000_000, b"a/1")
    )
    (sub2 / "2.trace").write_bytes(
        _header_record(1_000_000) + _get_record(2_000_000, b"b/2")
    )

    out = rocksdb_trace_profiler.summarize_trace_path(tmp_path, max_records=0)
    assert out["replica_traces"] == 2
    assert out["totals"]["gets"] == 2


def test_missing_magic_raises_trace_format_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.trace"
    bad.write_bytes(
        _encode_record(
            1_000_000,
            rocksdb_trace_profiler.TRACE_BEGIN,
            b"not_rocksdb_magic",
        )
    )
    with pytest.raises(rocksdb_trace_profiler.TraceFormatError, match="magic"):
        rocksdb_trace_profiler.profile_trace(bad)

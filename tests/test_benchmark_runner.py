"""Unit tests for MockBenchmarkRunner and ClusterBenchmarkRunner."""

from __future__ import annotations

import pytest

from optimizer_agent import benchmark_runner


class FakeNodeAccess:
    """Scripted SSH double recording commands and returning canned outputs."""

    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[tuple[str, str, bool]] = []

    def run(
        self,
        ip: str,
        script: str,
        timeout: int = 600,
        as_service_user: bool = True,
    ) -> str:
        self.calls.append((ip, script, as_service_user))
        return self.handler(ip, script)


def test_mock_runner_tracks_config_and_emits_full_metrics() -> None:
    runner = benchmark_runner.MockBenchmarkRunner(seed=7)
    info = runner.preflight()
    assert info["mode"] == "mock"

    cfg = {
        "rocksdb_write_buffer_size_bytes": "33554432",
        "rocksdb_block_cache_size_mb": "64",
    }
    res = runner.run(cfg, run_id="turn-1")
    assert res.settled is True
    assert runner.last_applied_config == cfg
    for key in (
        "write_throughput",
        "read_throughput",
        "write_latency_p99_ms",
        "read_latency_p99_ms",
        "store_rss_mb",
        "store_cpu_pct",
        "open_datastores",
    ):
        assert key in res.metrics

    base_cfg = {"rocksdb_write_buffer_size_bytes": "16777216"}
    runner.restore(base_cfg)
    assert runner.last_applied_config == base_cfg


def test_cluster_preflight_clears_trace_dir_and_checks_disk() -> None:
    def handler(ip: str, script: str) -> str:
        if "df -BG" in script:
            return "45G\n6"
        if "/flagz" in script:
            return (
                "--rocksdb_trace_dir=/var/lib/storage/data/logs/traces"
            )
        if "update_gflags" in script:
            return '{"status":"ok"}'
        return ""

    fake = FakeNodeAccess(handler)
    cluster_runner = benchmark_runner.ClusterBenchmarkRunner(
        node_ip="10.0.0.6",
        trace_path="/traces",
        nodes=("10.0.0.6", "10.0.0.7"),
        access=fake,  # type: ignore[arg-type]
    )
    out = cluster_runner.preflight()
    assert out["trace_dir_cleared"] is True
    assert any("update_gflags" in s and '""' in s for _, s, _ in fake.calls)


def test_cluster_apply_and_verify_detects_flagz_mismatch() -> None:
    def handler(ip: str, script: str) -> str:
        if "update_gflags" in script:
            return '{"status":"ok"}'
        if "storage_daemon.sh stop" in script:
            return "STARTED_OK"
        if "/flagz" in script:
            return "--rocksdb_max_write_buffer_number=2\n"
        return ""

    fake = FakeNodeAccess(handler)
    cluster_runner = benchmark_runner.ClusterBenchmarkRunner(
        node_ip="10.0.0.6",
        trace_path="/traces",
        nodes=("10.0.0.6",),
        restart_wait_secs=0,
        access=fake,  # type: ignore[arg-type]
    )
    with pytest.raises(benchmark_runner.BenchmarkError, match="flagz mismatch"):
        cluster_runner.apply_and_verify(
            {"rocksdb_max_write_buffer_number": "4"}
        )


def test_cluster_apply_skips_restart_when_flagz_already_matches() -> None:
    def handler(ip: str, script: str) -> str:
        if "update_gflags" in script:
            return '{"status":"ok"}'
        if "/flagz" in script:
            return (
                "--rocksdb_max_write_buffer_number=2\n"
                "--rocksdb_trace_dir=\n"
            )
        return ""

    fake = FakeNodeAccess(handler)
    cluster_runner = benchmark_runner.ClusterBenchmarkRunner(
        node_ip="10.0.0.6",
        trace_path="/traces",
        nodes=("10.0.0.6", "10.0.0.7"),
        restart_wait_secs=0,
        access=fake,  # type: ignore[arg-type]
    )
    cluster_runner.apply_and_verify(
        {"rocksdb_max_write_buffer_number": "2"}
    )
    assert not any("storage_daemon.sh stop" in s for _, s, _ in fake.calls)


def test_cluster_run_workload_fails_fast_on_early_unit_exit() -> None:
    def handler(ip: str, script: str) -> str:
        if "systemctl is-active" in script:
            return "failed"
        if "tail -n 20" in script:
            return "FATAL: view creation failed"
        return ""

    fake = FakeNodeAccess(handler)
    cluster_runner = benchmark_runner.ClusterBenchmarkRunner(
        node_ip="10.0.0.6",
        trace_path="/traces",
        nodes=("10.0.0.6",),
        duration_secs=900,
        poll_interval_secs=0,
        access=fake,  # type: ignore[arg-type]
    )
    with pytest.raises(
        benchmark_runner.BenchmarkError, match="FATAL: view creation"
    ):
        cluster_runner.run_workload("turn-2")


def test_estimate_histogram_quantile_interpolates_bounds() -> None:
    deltas = {
        "m_count": 17940.0,
        "m_bucket{le=250}": 14005.0,
        "m_bucket{le=500}": 17621.0,
        "m_bucket{le=1000}": 17875.0,
        "m_bucket{le=+Inf}": 17940.0,
    }
    p99 = benchmark_runner.estimate_histogram_quantile(deltas, "m", 0.99)
    assert 500.0 < p99 < 1000.0
    assert p99 == pytest.approx(774.803, rel=1e-3)

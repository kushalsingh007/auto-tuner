"""Single-trial benchmark execution (`BenchmarkRunner` implementations).

Purpose:
  Executes **one benchmark trial for a single RocksDB configuration** and
  returns measured throughput, latency, memory, and CPU metrics (`RunResult`):
    - `MockBenchmarkRunner`: fast deterministic simulator used with `--mock`
      for local loop verification and unit tests.
    - `ClusterBenchmarkRunner`: applies gflags via ConfigAPI, rolling-restarts
      `storage_daemon`, verifies `/flagz`, waits for replicas to settle, runs
      the benchmark unit, and scrapes `/metrics` + `/varz` + RSS/CPU across the
      4-node cluster.

How `benchmark_runner.py` differs from `orchestrator.py`:
  `benchmark_runner.py` runs **a single experiment** for one config and knows
  nothing about multi-turn history, search strategies, or LLM prompts.
  `orchestrator.py` owns the **outer multi-turn LangGraph loop** (`1..N` turns)
  and calls `BenchmarkRunner.run()` once per baseline or candidate trial.
"""

from __future__ import annotations

import json
import logging
import os
import random
import shlex
import time
from abc import ABC, abstractmethod

from optimizer_agent import scoring, search_space, ssh_runner

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


def _env_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(name, "")
    if not raw.strip():
        return default
    return tuple(part.strip() for part in raw.split(",") if part.strip())


# Cluster topology and paths are env-configurable placeholders for public use.
CLUSTER_ID = _env_int("CLUSTER_ID", 0)
NODES = _env_csv(
    "CLUSTER_NODES",
    ("192.0.2.1", "192.0.2.2", "192.0.2.3", "192.0.2.4"),
)
SERVICE_BIN_DIR = os.environ.get("SERVICE_BIN_DIR", "/opt/storage/bin")
SERVICE_NAME = os.environ.get("SERVICE_NAME", "metadata_store")
SERVICE_USER = os.environ.get("SERVICE_USER", "storage")
LOG_DIR = os.environ.get("CLUSTER_LOG_DIR", "/var/lib/storage/data/logs")
CONFIG_API_BASE_URL = os.environ.get(
    "CONFIG_API_BASE_URL",
    "https://localhost:23464/config/v1/cluster",
)
CONFIG_API_CERT = os.environ.get(
    "CONFIG_API_CERT",
    "/etc/config_api/tls/client.crt",
)
CONFIG_API_KEY = os.environ.get(
    "CONFIG_API_KEY",
    "/etc/config_api/tls/client.key",
)
CONFIG_API_CURL_CMD = (
    f"curl -sk --cert {CONFIG_API_CERT} --key {CONFIG_API_KEY}"
)
BENCH_LD_LIBRARY_PATH = os.environ.get(
    "BENCH_LD_LIBRARY_PATH",
    "/opt/storage/lib:/usr/local/lib",
)
BENCH_BIN = os.environ.get("BENCH_BIN", "/opt/storage/bin/bench_runner")
PROMETHEUS_METRIC_PREFIXES = (
    "store_num_docs_successfully_added_total",
    "store_add_documents_op_latency_msecs",
    "store_num_get_documents_op_request",
    "store_get_documents_op_latency_msecs",
    "store_semaphore_wait_time_msecs",
    "store_num_open_datastores",
)


class BenchmarkError(RuntimeError):
    """Raised when cluster setup, flag verification, or benchmark run fails."""


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Sums matching metrics series across labels (keeping `le` buckets)."""
    totals: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if not line.startswith(PROMETHEUS_METRIC_PREFIXES):
            continue
        try:
            name_and_labels, raw_val = line.rsplit(" ", 1)
            value = float(raw_val)
        except ValueError:
            continue
        metric_name = name_and_labels.split("{", 1)[0]
        if metric_name.endswith("_bucket") and 'le="' in name_and_labels:
            le_bound = name_and_labels.split('le="', 1)[1].split('"', 1)[0]
            metric_name += f"{{le={le_bound}}}"
        totals[metric_name] = totals.get(metric_name, 0.0) + value
    return totals


def parse_flagz_output(text: str) -> dict[str, str]:
    """Parses `--flag_name=value` lines returned by a node's `/flagz` page."""
    flags: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("--") or "=" not in line:
            continue
        name, remainder = line[2:].split("=", 1)
        value = remainder.split(" ", 1)[0].strip()
        flags[name.strip()] = value
    return flags


def _subtract_counters(
    after: dict[str, float],
    before: dict[str, float],
) -> dict[str, float]:
    return {key: after.get(key, 0.0) - before.get(key, 0.0) for key in after}


def estimate_histogram_quantile(
    counter_deltas: dict[str, float],
    metric_base_name: str,
    quantile: float,
) -> float:
    """Interpolates `quantile` (`0..1`) from metrics `_bucket` deltas."""
    buckets: list[tuple[float, float]] = []
    prefix = metric_base_name + "_bucket{le="
    for key, cumulative_count in counter_deltas.items():
        if key.startswith(prefix):
            le_text = key.split("{le=", 1)[1].rstrip("}")
            upper_bound = float("inf") if le_text == "+Inf" else float(le_text)
            buckets.append((upper_bound, cumulative_count))
    buckets.sort()
    total_count = counter_deltas.get(metric_base_name + "_count", 0.0)
    if not buckets or total_count <= 0.0:
        return 0.0

    target_rank = quantile * total_count
    prev_bound, prev_count = 0.0, 0.0
    for upper_bound, cumulative_count in buckets:
        if cumulative_count >= target_rank:
            if upper_bound == float("inf"):
                return prev_bound
            bucket_count = max(cumulative_count - prev_count, 1e-9)
            fraction = (target_rank - prev_count) / bucket_count
            return prev_bound + fraction * (upper_bound - prev_bound)
        prev_bound, prev_count = upper_bound, cumulative_count
    return prev_bound


class BenchmarkRunner(ABC):
    """Interface for running a single RocksDB config benchmark and rollback."""

    last_applied_config: search_space.Config | None = None

    def preflight(self) -> dict[str, object]:
        """Checks environment readiness before baseline runs start."""
        return {"status": "ok"}

    def apply_and_verify(self, config: search_space.Config) -> None:
        """Applies `config` and verifies active flags match."""
        self.last_applied_config = dict(config)

    def wait_for_settle(self) -> tuple[bool, str]:
        """Waits for shard replicas and compactions to stabilize."""
        return True, "settled"

    def run_workload(
        self,
        run_id: str,
        workload_mode: str = "add",
    ) -> float:
        """Runs the benchmark workload and returns elapsed wall seconds."""
        return 0.0

    def collect_diagnostics(
        self,
        node_ip: str | None = None,
    ) -> dict[str, object]:
        """Returns read-only service, memory, CPU, and shard diagnostics."""
        return {}

    def restore(self, config: search_space.Config) -> None:
        """Re-applies `config` on teardown if the last trial was reverted."""
        self.apply_and_verify(config)
        self.wait_for_settle()

    @abstractmethod
    def run(
        self,
        config: search_space.Config,
        run_id: str,
        workload_mode: str = "add",
    ) -> scoring.RunResult:
        """Executes one complete trial and returns its `RunResult`."""


class MockBenchmarkRunner(BenchmarkRunner):
    """Simulated RocksDB performance model for fast `--mock` local runs.

    Captures realistic trade-offs (larger memtables/caches improve throughput
    while raising RSS; Bloom bits help reads; background jobs raise CPU) plus
    small Gaussian jitter so the full optimization loop can be tested offline.
    """

    def __init__(self, seed: int = 0, open_datastores: int = 12) -> None:
        """Initializes the simulator with a deterministic RNG `seed`."""
        self.rng = random.Random(seed)
        self.open_datastores = open_datastores
        self.restored_configs: list[search_space.Config] = []

    def preflight(self) -> dict[str, object]:
        """Returns simulated healthy cluster capacity."""
        return {
            "mode": "mock",
            "free_log_disk_gb": 120,
            "open_datastores": self.open_datastores,
        }

    def collect_diagnostics(
        self,
        node_ip: str | None = None,
    ) -> dict[str, object]:
        """Returns simulated live shard and memory diagnostics."""
        active_cfg = self.last_applied_config or {}
        per_bucket_mb = scoring.estimate_bucket_memory_mb(active_cfg)
        return {
            "mode": "mock",
            "node": node_ip or "mock-node-1",
            "open_datastores": self.open_datastores,
            "estimated_rocksdb_mem_mb": round(
                self.open_datastores * per_bucket_mb, 1
            ),
        }

    def restore(self, config: search_space.Config) -> None:
        """Records restoration of `config` in mock state."""
        self.last_applied_config = dict(config)
        self.restored_configs.append(dict(config))

    def run(
        self,
        config: search_space.Config,
        run_id: str,
        workload_mode: str = "add",
    ) -> scoring.RunResult:
        """Simulates one benchmark run for `config` with reproducible jitter."""
        self.apply_and_verify(config)
        write_buffer_mb = float(
            config.get("rocksdb_write_buffer_size_bytes", 16777216)
        ) / (1024.0 * 1024.0)
        max_write_buffers = float(
            config.get("rocksdb_max_write_buffer_number", 2)
        )
        l0_compaction_trigger = float(
            config.get(
                "rocksdb_level0_file_num_compaction_trigger", 8
            )
        )
        background_jobs = float(
            config.get("rocksdb_max_background_jobs", 4)
        )
        block_cache_mb = float(
            config.get("rocksdb_block_cache_size_mb", 32)
        )
        bloom_bits = float(
            config.get("rocksdb_bloom_filter_num_bits_per_key", 4)
        )

        write_throughput = (
            12000.0
            + 90.0 * min(write_buffer_mb, 64.0)
            + 450.0 * (max_write_buffers - 2.0)
            + 380.0 * (background_jobs - 4.0)
            + 120.0 * (l0_compaction_trigger - 8.0)
            + 160.0 * (bloom_bits - 4.0)
            + self.rng.gauss(0.0, 45.0)
        )
        read_throughput = (
            8000.0
            + 45.0 * min(block_cache_mb, 128.0)
            + 320.0 * (bloom_bits - 4.0)
            - 180.0 * (l0_compaction_trigger - 8.0)
            + self.rng.gauss(0.0, 35.0)
        )
        write_p99_ms = max(
            5.0,
            24.0
            - 0.8 * (background_jobs - 4.0)
            - 0.05 * write_buffer_mb
            + self.rng.gauss(0.0, 0.3),
        )
        read_p99_ms = max(
            2.0,
            14.0
            - 0.45 * (bloom_bits - 4.0)
            + 0.55 * (l0_compaction_trigger - 8.0)
            + self.rng.gauss(0.0, 0.2),
        )
        per_bucket_mb = (
            (write_buffer_mb * max_write_buffers)
            + block_cache_mb
            + 0.5 * bloom_bits
        )
        rss_mb = 900.0 + self.open_datastores * per_bucket_mb
        cpu_pct = min(
            99.0, 38.0 + 4.5 * background_jobs + self.rng.gauss(0.0, 0.8)
        )

        return scoring.RunResult(
            run_id=run_id,
            metrics={
                "write_throughput": round(write_throughput, 2),
                "read_throughput": round(read_throughput, 2),
                "write_latency_avg_ms": round(write_p99_ms * 0.35, 2),
                "write_latency_p99_ms": round(write_p99_ms, 2),
                "read_latency_avg_ms": round(read_p99_ms * 0.4, 2),
                "read_latency_p99_ms": round(read_p99_ms, 2),
                "store_rss_mb": round(rss_mb, 1),
                "store_cpu_pct": round(cpu_pct, 1),
                "open_datastores": float(self.open_datastores),
                "apply_restart_sec": 0.01,
                "settle_sec": 0.01,
                "workload_sec": 0.02,
                "scrape_sec": 0.01,
            },
            settled=True,
            notes=["MOCK: simulated RocksDB response surface"],
        )


class ClusterBenchmarkRunner(BenchmarkRunner):
    """Runs verified single-trial gflag benchmarks on the 4-node cluster."""

    def __init__(
        self,
        node_ip: str,
        trace_path: str,
        nodes: tuple[str, ...] = NODES,
        duration_secs: int = 900,
        settle_secs: int = 120,
        settle_timeout_secs: int = 1800,
        poll_interval_secs: int = 10,
        restart_wait_secs: int = 20,
        min_free_log_gb: int = 10,
        bench_views: int = 4,
        bench_max_docs: int = 25_000_000,
        first_entity_id: int | None = None,
        access: ssh_runner.NodeAccess | None = None,
    ) -> None:
        """Initializes cluster node addresses and benchmark timing bounds."""
        self.driver = node_ip
        self.trace_path = trace_path
        self.nodes = nodes
        self.duration_secs = duration_secs
        self.settle_secs = settle_secs
        self.settle_timeout_secs = settle_timeout_secs
        self.poll_interval_secs = poll_interval_secs
        self.restart_wait_secs = restart_wait_secs
        self.min_free_log_gb = min_free_log_gb
        self.bench_views = bench_views
        self.bench_max_docs = bench_max_docs
        default_entity = 1_000_000 + (int(time.time()) % 800_000)
        self.next_entity_id = (
            first_entity_id if first_entity_id is not None else default_entity
        )
        self.access = access or ssh_runner.NodeAccess()

    def preflight(self) -> dict[str, object]:
        """Checks free log-disk space, stops stale units, clears trace dir."""
        self.access.run(
            self.driver,
            "sudo systemctl stop 'autotuner_agent_*' 'loadbench_*' "
            "2>/dev/null || true",
            as_service_user=False,
        )
        node_status: dict[str, dict[str, int]] = {}
        for ip in self.nodes:
            raw = self.access.run(
                ip,
                f"df -BG --output=avail {LOG_DIR} | tail -n 1; "
                "curl -s --max-time 10 http://localhost:26000/varz "
                "| grep -o 'bucket_id:' | wc -l || true",
            )
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            free_gb = int(lines[0].rstrip("Gg")) if lines else 0
            replica_count = int(lines[1]) if len(lines) > 1 else 0
            if free_gb < self.min_free_log_gb:
                raise BenchmarkError(
                    f"{ip}: {LOG_DIR} has {free_gb}G free "
                    f"(< {self.min_free_log_gb}G)"
                )
            node_status[ip] = {
                "free_log_gb": free_gb,
                "replicas": replica_count,
            }

        flagz_text = self.access.run(
            self.driver,
            "curl -s --max-time 10 http://localhost:26000/flagz",
        )
        active_trace_dir = parse_flagz_output(flagz_text).get(
            "rocksdb_trace_dir", ""
        )
        trace_dir_cleared = False
        if active_trace_dir:
            self._push_gflags_to_config_api({"rocksdb_trace_dir": ""})
            trace_dir_cleared = True

        return {"nodes": node_status, "trace_dir_cleared": trace_dir_cleared}

    def _push_gflags_to_config_api(self, flags: dict[str, str]) -> None:
        gflag_entries = [
            {"name": name, "value": val, "reason": "auto-tuner"}
            for name, val in flags.items()
        ]
        request_body = json.dumps(
            {
                "clusterId": CLUSTER_ID,
                "serviceName": SERVICE_NAME,
                "gflags": gflag_entries,
            }
        )
        response = self.access.run(
            self.driver,
            f"{CONFIG_API_CURL_CMD} -X POST -H 'Content-Type: application/json' "
            f"-d {shlex.quote(request_body)} {CONFIG_API_BASE_URL}/update_gflags",
        )
        if "errorCode" in response:
            raise BenchmarkError(f"ConfigAPI rejected gflags: {response}")

    def _node_matches_flags(self, ip: str, desired: dict[str, str]) -> bool:
        """Returns True when `ip` is running and `/flagz` matches `desired`."""
        flagz_out = self.access.run(
            ip,
            "pgrep -x storage_daemon >/dev/null || exit 0; "
            "curl -s --max-time 10 http://localhost:26000/flagz",
        )
        if not flagz_out.strip():
            return False
        active_flags = parse_flagz_output(flagz_out)
        return all(
            active_flags.get(key) == expected_val
            for key, expected_val in desired.items()
        )

    def apply_and_verify(self, config: search_space.Config) -> None:
        """Updates ConfigAPI gflags, restarts changed nodes, verifies `/flagz`."""
        flags_to_push = dict(config)
        flags_to_push.setdefault("rocksdb_trace_dir", "")
        self._push_gflags_to_config_api(flags_to_push)

        nodes_needing_restart = [
            ip
            for ip in self.nodes
            if not self._node_matches_flags(ip, flags_to_push)
        ]
        for ip in nodes_needing_restart:
            restart_out = self.access.run(
                ip,
                f"{SERVICE_BIN_DIR}/storage_daemon.sh stop >/dev/null 2>&1; "
                f"{SERVICE_BIN_DIR}/storage_daemon.sh start >/dev/null 2>&1; "
                f"sleep {self.restart_wait_secs}; "
                "pgrep -x storage_daemon >/dev/null "
                "&& echo STARTED_OK || echo START_FAILED",
            )
            if "START_FAILED" in restart_out:
                raise BenchmarkError(f"{ip}: storage_daemon failed to start")

            flagz_out = self.access.run(
                ip,
                "curl -s --max-time 10 http://localhost:26000/flagz",
            )
            active_flags = parse_flagz_output(flagz_out)
            for key, expected_val in config.items():
                actual_val = active_flags.get(key)
                if actual_val != expected_val:
                    raise BenchmarkError(
                        f"{ip}: flagz mismatch for {key}: "
                        f"expected {expected_val!r}, got {actual_val!r}"
                    )

        self.last_applied_config = dict(config)

    def _node_replicas_writable(self, ip: str) -> bool:
        """Checks `localhost:26000/varz` on `ip` for writable `docindex`."""
        line = self.access.run(
            ip,
            "curl -s --max-time 10 http://localhost:26000/varz "
            "| grep docindex || true",
        )
        buckets = line.count("bucket_id:")
        read_only = line.count("read_only: 1")
        return buckets > 0 and read_only == 0

    def wait_for_settle(self) -> tuple[bool, str]:
        """Polls `/varz` across nodes until all replicas are writable."""
        deadline = time.time() + self.settle_timeout_secs
        while time.time() < deadline:
            if all(self._node_replicas_writable(ip) for ip in self.nodes):
                if self.settle_secs > 0:
                    time.sleep(self.settle_secs)
                return True, "replicas writable and settled"
            time.sleep(10)
        return False, "settle timeout: replicas not all writable"

    def run_workload(
        self,
        run_id: str,
        workload_mode: str = "add",
    ) -> float:
        """Runs benchmark via `systemd-run`, polling liveness every 10s."""
        entity_id = self.next_entity_id
        self.next_entity_id += 100
        unit_name = "autotuner_agent_" + run_id.replace("-", "_")
        agent_log_dir = f"{LOG_DIR}/optimizer_agent"
        log_path = f"{agent_log_dir}/{run_id}.log"
        bench_cmd = (
            f"export LD_LIBRARY_PATH={BENCH_LD_LIBRARY_PATH}; "
            f"exec {BENCH_BIN} "
            f"--bench_max_docs={self.bench_max_docs} "
            f"--bench_num_views={self.bench_views} "
            f"--bench_first_entity_id={entity_id} "
            f"--logtostderr=1 > {log_path} 2>&1"
        )
        script_path = f"{agent_log_dir}/{run_id}.sh"
        self.access.run(
            self.driver,
            f"mkdir -p {agent_log_dir}; "
            f"printf '%s\n' {shlex.quote(bench_cmd)} > {script_path}; "
            f"chmod +x {script_path}",
        )

        start_time = time.time()
        self.access.run(
            self.driver,
            f"sudo systemd-run --unit={unit_name} "
            f"--uid=$(id -u {SERVICE_USER}) --gid=$(id -g {SERVICE_USER}) "
            "--property=DefaultDependencies=false "
            f"--property=WorkingDirectory={SERVICE_BIN_DIR} "
            f"/bin/bash {script_path}",
            as_service_user=False,
        )
        try:
            deadline = start_time + self.duration_secs
            while True:
                unit_state = self.access.run(
                    self.driver,
                    f"systemctl is-active {unit_name} || true",
                    as_service_user=False,
                ).strip()
                if unit_state in ("failed", "inactive"):
                    elapsed = time.time() - start_time
                    if (
                        unit_state == "failed"
                        or elapsed < self.duration_secs * 0.8
                    ):
                        log_tail = self.access.run(
                            self.driver,
                            f"tail -n 20 {log_path} 2>/dev/null || true",
                        )
                        raise BenchmarkError(
                            f"benchmark {unit_name} exited early "
                            f"({unit_state}): {log_tail[-240:]}"
                        )
                    break
                now = time.time()
                if now >= deadline:
                    break
                if self.poll_interval_secs > 0:
                    time.sleep(min(self.poll_interval_secs, deadline - now))
        finally:
            self.access.run(
                self.driver,
                f"sudo systemctl stop {unit_name}; "
                f"sudo systemctl reset-failed {unit_name}; true",
                as_service_user=False,
            )
        return time.time() - start_time

    def _scrape_prometheus_cluster_totals(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for ip in self.nodes:
            raw_metrics = self.access.run(
                ip,
                "curl -s --max-time 15 http://localhost:26000/metrics",
            )
            for key, val in parse_prometheus_metrics(raw_metrics).items():
                totals[key] = totals.get(key, 0.0) + val
        return totals

    def _scrape_process_rss_and_cpu(
        self,
        target_nodes: tuple[str, ...],
    ) -> tuple[dict[str, float], dict[str, float]]:
        rss_samples: list[float] = []
        cpu_samples: list[float] = []
        cpu_secs_by_node: dict[str, float] = {}
        for ip in target_nodes:
            output = self.access.run(
                ip,
                "pid=$(pgrep -x storage_daemon | head -n 1); "
                'if [ -n "$pid" ]; then '
                "clk=$(getconf CLK_TCK 2>/dev/null || echo 100); "
                "cputicks=$(awk '{print $14+$15}' /proc/$pid/stat 2>/dev/null "
                "|| echo 0); "
                "ps -p $pid -o rss=,%cpu= "
                "| awk -v t=$cputicks -v c=$clk '{print $1/1024, $2, t/c}'; "
                "else echo '0 0 0'; fi",
            )
            parts = output.strip().split()
            if len(parts) >= 2:
                rss_samples.append(float(parts[0]))
                cpu_samples.append(float(parts[1]))
            if len(parts) >= 3:
                cpu_secs_by_node[ip] = float(parts[2])
        return (
            {
                "store_rss_mb": max(rss_samples) if rss_samples else 0.0,
                "store_cpu_pct": max(cpu_samples) if cpu_samples else 0.0,
            },
            cpu_secs_by_node,
        )

    def collect_diagnostics(
        self,
        node_ip: str | None = None,
    ) -> dict[str, object]:
        """Scrapes read-only RSS, CPU, and open-datastore counts."""
        targets = (node_ip,) if node_ip else self.nodes
        resources, _ = self._scrape_process_rss_and_cpu(targets)
        prom = self._scrape_prometheus_cluster_totals()
        return {
            "targets": list(targets),
            "store_rss_mb": round(resources["store_rss_mb"], 1),
            "store_cpu_pct": round(resources["store_cpu_pct"], 1),
            "open_datastores": prom.get(
                "store_num_open_datastores", 0.0
            ),
        }

    def run(
        self,
        config: search_space.Config,
        run_id: str,
        workload_mode: str = "add",
    ) -> scoring.RunResult:
        """Runs apply -> verify -> settle -> benchmark -> scrape -> delta."""
        notes: list[str] = []
        try:
            apply_start = time.time()
            self.apply_and_verify(config)
            apply_sec = time.time() - apply_start

            settle_start = time.time()
            settled, settle_message = self.wait_for_settle()
            settle_sec = time.time() - settle_start
            notes.append(settle_message)
            if not settled:
                return scoring.RunResult(
                    run_id=run_id,
                    metrics={},
                    settled=False,
                    notes=notes,
                )

            scrape_before_start = time.time()
            counters_before = self._scrape_prometheus_cluster_totals()
            _, cpu_secs_before = self._scrape_process_rss_and_cpu(self.nodes)
            before_scrape_sec = time.time() - scrape_before_start

            workload_elapsed = max(
                self.run_workload(run_id, workload_mode), 1e-6
            )

            scrape_after_start = time.time()
            counters_after = self._scrape_prometheus_cluster_totals()
            resources, cpu_secs_after = self._scrape_process_rss_and_cpu(
                self.nodes
            )
            cpu_window_pcts = [
                100.0
                * max(0.0, cpu_secs_after.get(ip, 0.0) - prev_sec)
                / workload_elapsed
                for ip, prev_sec in cpu_secs_before.items()
            ]
            if cpu_window_pcts and max(cpu_window_pcts) > 0.0:
                resources["store_cpu_pct"] = round(max(cpu_window_pcts), 1)
            scrape_sec = before_scrape_sec + (time.time() - scrape_after_start)
        except (BenchmarkError, ssh_runner.RemoteError) as exc:
            logger.warning("Cluster trial %s failed: %s", run_id, exc)
            notes.append(str(exc))
            return scoring.RunResult(
                run_id=run_id,
                metrics={},
                settled=False,
                notes=notes,
            )

        deltas = _subtract_counters(counters_after, counters_before)
        write_lat_metric = "store_add_documents_op_latency_msecs"
        read_lat_metric = "store_get_documents_op_latency_msecs"
        write_count = deltas.get(write_lat_metric + "_count", 0.0)
        read_count = deltas.get(read_lat_metric + "_count", 0.0)
        open_buckets_per_node = counters_after.get(
            "store_num_open_datastores", 0.0
        ) / max(len(self.nodes), 1)

        measured_metrics = {
            "write_throughput": (
                deltas.get(
                    "store_num_docs_successfully_added_total", 0.0
                )
                / workload_elapsed
            ),
            "read_throughput": (
                deltas.get("store_num_get_documents_op_request", 0.0)
                / workload_elapsed
            ),
            "write_latency_avg_ms": (
                deltas.get(write_lat_metric + "_sum", 0.0) / write_count
                if write_count
                else 0.0
            ),
            "write_latency_p99_ms": estimate_histogram_quantile(
                deltas, write_lat_metric, 0.99
            ),
            "read_latency_avg_ms": (
                deltas.get(read_lat_metric + "_sum", 0.0) / read_count
                if read_count
                else 0.0
            ),
            "read_latency_p99_ms": estimate_histogram_quantile(
                deltas, read_lat_metric, 0.99
            ),
            "store_rss_mb": resources["store_rss_mb"],
            "store_cpu_pct": resources["store_cpu_pct"],
            "open_datastores": open_buckets_per_node,
            "apply_restart_sec": round(apply_sec, 2),
            "settle_sec": round(settle_sec, 2),
            "workload_sec": round(workload_elapsed, 2),
            "scrape_sec": round(scrape_sec, 2),
        }
        notes.append(f"workload {workload_elapsed:.0f}s on {self.driver}")
        return scoring.RunResult(
            run_id=run_id,
            metrics=measured_metrics,
            settled=True,
            notes=notes,
        )

"""Trial result container, resource/latency guardrails, and profile scoring.

Purpose:
  Evaluates raw metrics returned by `BenchmarkRunner.run()` in two stages:
    1. Hard feasibility guardrails (`Objective.check_guardrails`): rejects runs
       that failed to settle or breached memory, CPU, or tail-latency caps by
       assigning `-inf`.
    2. Baseline-normalized profile score (`Objective.score`): combines write
       throughput, read throughput, P99 latency, memory growth, and CPU growth
       according to `--profile` (`auto`, `write`, `read`, or `balanced`).

  Also provides `Baseline` to compute mean score, standard deviation, and the
  `noise_k * stdev` threshold required to accept a candidate configuration.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field, replace

PROFILES = ("auto", "write", "read", "balanced")

_WRITE_BUFFER_BYTES_FLAG = "rocksdb_write_buffer_size_bytes"
_MAX_WRITE_BUFFERS_FLAG = "rocksdb_max_write_buffer_number"
_BLOCK_CACHE_MB_FLAG = "rocksdb_block_cache_size_mb"


@dataclass
class RunResult:
    """Measured metrics and status from one workload trial."""

    run_id: str
    metrics: dict[str, float]
    settled: bool
    notes: list[str] = field(default_factory=list)


def compute_profile_weights(
    profile: str,
    read_write_ratio: float | None = None,
) -> tuple[float, float]:
    """Computes `(write_weight, read_weight)` summing to `1.0`.

    Args:
        profile: Target profile (`'auto'`, `'write'`, `'read'`, `'balanced'`).
        read_write_ratio: Observed ratio of read ops to write ops from a
            captured RocksDB `.trace` file (used when `profile == 'auto'`).

    Returns:
        Tuple of `(write_weight, read_weight)`.

    Raises:
        ValueError: If `profile` is not one of `PROFILES`.
    """
    if profile == "write":
        return 1.0, 0.0
    if profile == "read":
        return 0.0, 1.0
    if profile == "balanced":
        return 0.5, 0.5
    if profile == "auto":
        if read_write_ratio is None or read_write_ratio <= 0.0:
            return 0.5, 0.5
        read_weight = read_write_ratio / (1.0 + read_write_ratio)
        return 1.0 - read_weight, read_weight
    raise ValueError(f"unknown profile: {profile!r}")


def estimate_bucket_memory_mb(config: dict[str, str] | None) -> float:
    """Estimates worst-case per-bucket memtable + block-cache RAM in MiB.

    Args:
        config: Candidate gflag dictionary (or `None`).

    Returns:
        Estimated memory footprint in MiB for a single open bucket replica.
    """
    if not config:
        return 0.0
    write_buffer_bytes = float(
        config.get(_WRITE_BUFFER_BYTES_FLAG, 16 * 1024 * 1024)
    )
    max_write_buffers = float(config.get(_MAX_WRITE_BUFFERS_FLAG, 2))
    block_cache_mb = float(config.get(_BLOCK_CACHE_MB_FLAG, 32))
    write_buffer_mb = write_buffer_bytes / (1024.0 * 1024.0)
    return (write_buffer_mb * max_write_buffers) + block_cache_mb


@dataclass(frozen=True)
class Objective:
    """Scores trial runs with hard resource/latency caps and profile weights."""

    metric: str = "write_throughput"
    maximize: bool = True
    profile: str | None = None
    write_weight: float = 0.5
    read_weight: float = 0.5
    latency_penalty_weight: float = 0.10
    memory_penalty_weight: float = 0.15
    cpu_penalty_weight: float = 0.10
    max_rss_mb: float | None = None
    node_memory_budget_mb: float | None = None
    max_cpu_pct: float | None = None
    max_p99_regression_ratio: float | None = 1.25
    baseline_metrics: dict[str, float] | None = None

    @classmethod
    def from_profile(
        cls,
        profile: str,
        read_write_ratio: float | None = None,
        metric: str = "write_throughput",
        maximize: bool = True,
        max_rss_mb: float | None = None,
        node_memory_budget_mb: float | None = None,
        max_cpu_pct: float | None = None,
        max_p99_regression_ratio: float | None = 1.25,
    ) -> Objective:
        """Creates an `Objective` configured for the chosen workload profile."""
        write_w, read_w = compute_profile_weights(profile, read_write_ratio)
        return cls(
            metric=metric,
            maximize=maximize,
            profile=profile,
            write_weight=write_w,
            read_weight=read_w,
            max_rss_mb=max_rss_mb,
            node_memory_budget_mb=node_memory_budget_mb,
            max_cpu_pct=max_cpu_pct,
            max_p99_regression_ratio=max_p99_regression_ratio,
        )

    def with_baseline_metrics(
        self,
        baseline_metrics: dict[str, float],
    ) -> Objective:
        """Returns a copy calibrated with mean metrics from baseline runs."""
        if self.profile in ("write", "read") and (
            self.write_weight == 0.5 and self.read_weight == 0.5
        ):
            write_w, read_w = compute_profile_weights(self.profile)
            return replace(
                self,
                write_weight=write_w,
                read_weight=read_w,
                baseline_metrics=dict(baseline_metrics),
            )
        return replace(self, baseline_metrics=dict(baseline_metrics))

    def check_guardrails(
        self,
        result: RunResult,
        config: dict[str, str] | None = None,
    ) -> str | None:
        """Checks hard safety and SLO caps before computing a score.

        Args:
            result: Measured `RunResult` from `BenchmarkRunner.run()`.
            config: Candidate configuration that produced `result`.

        Returns:
            Short breach tag (`'unsettled'`, `'rss_cap'`,
            `'memory_budget_cap'`, `'cpu_cap'`, `'p99_latency_cap'`), or `None`
            when all guardrails pass.
        """
        if not result.settled:
            return "unsettled"
        run_metrics = result.metrics

        if self.max_rss_mb is not None:
            if run_metrics.get("store_rss_mb", 0.0) > self.max_rss_mb:
                return "rss_cap"

        if self.node_memory_budget_mb is not None and config:
            open_buckets = run_metrics.get("open_datastores", 0.0)
            if open_buckets > 0.0:
                estimated_total_mb = open_buckets * estimate_bucket_memory_mb(
                    config
                )
                if estimated_total_mb > self.node_memory_budget_mb:
                    return "memory_budget_cap"

        if self.max_cpu_pct is not None:
            if run_metrics.get("store_cpu_pct", 0.0) > self.max_cpu_pct:
                return "cpu_cap"

        if (
            self.max_p99_regression_ratio is not None
            and self.baseline_metrics is not None
        ):
            for latency_key in ("write_latency_p99_ms", "read_latency_p99_ms"):
                base_p99 = self.baseline_metrics.get(latency_key, 0.0)
                candidate_p99 = run_metrics.get(latency_key, 0.0)
                if base_p99 > 0.0 and candidate_p99 > (
                    self.max_p99_regression_ratio * base_p99
                ):
                    return "p99_latency_cap"

        return None

    def score(
        self,
        result: RunResult,
        config: dict[str, str] | None = None,
    ) -> float:
        """Scores `result` (`higher is better`), returning `-inf` on breach.

        When `profile` and `baseline_metrics` are set, computes the
        baseline-normalized weighted combination of write throughput, read
        throughput, P99 latency, RSS growth, and CPU growth. Otherwise falls
        back to single-metric scoring on `self.metric`.

        Args:
            result: Measured `RunResult` from `BenchmarkRunner.run()`.
            config: Optional candidate configuration for static RAM checks.

        Returns:
            Scalar score where higher values indicate better performance.
        """
        if self.check_guardrails(result, config=config) is not None:
            return float("-inf")

        if self.profile is not None and self.baseline_metrics is not None:
            return self._compute_normalized_profile_score(result.metrics)

        if self.metric not in result.metrics:
            return float("-inf")
        raw_value = result.metrics[self.metric]
        return raw_value if self.maximize else -raw_value

    def _compute_normalized_profile_score(
        self,
        run_metrics: dict[str, float],
    ) -> float:
        base = self.baseline_metrics or {}
        base_write = base.get("write_throughput", 0.0)
        base_read = base.get("read_throughput", 0.0)

        write_term = (
            self.write_weight
            * (run_metrics.get("write_throughput", 0.0) / base_write)
            if base_write > 0.0
            else 0.0
        )
        read_term = (
            self.read_weight
            * (run_metrics.get("read_throughput", 0.0) / base_read)
            if base_read > 0.0
            else 0.0
        )

        weighted_latency_ratios: list[float] = []
        for weight, key in (
            (self.write_weight, "write_latency_p99_ms"),
            (self.read_weight, "read_latency_p99_ms"),
        ):
            base_p99 = base.get(key, 0.0)
            if weight > 0.0 and base_p99 > 0.0 and key in run_metrics:
                weighted_latency_ratios.append(
                    weight * (run_metrics[key] / base_p99)
                )
        latency_penalty = self.latency_penalty_weight * sum(
            weighted_latency_ratios
        )

        mem_budget_mb = self.max_rss_mb or self.node_memory_budget_mb or 4096.0
        base_rss_mb = base.get("store_rss_mb", 0.0)
        extra_rss_mb = max(
            0.0, run_metrics.get("store_rss_mb", base_rss_mb) - base_rss_mb
        )
        memory_penalty = self.memory_penalty_weight * (
            extra_rss_mb / max(mem_budget_mb, 1.0)
        )

        cpu_budget_pct = self.max_cpu_pct or 100.0
        base_cpu_pct = base.get("store_cpu_pct", 0.0)
        extra_cpu_pct = max(
            0.0,
            run_metrics.get("store_cpu_pct", base_cpu_pct) - base_cpu_pct,
        )
        cpu_penalty = self.cpu_penalty_weight * (
            extra_cpu_pct / max(cpu_budget_pct, 1.0)
        )

        return (
            write_term
            + read_term
            - latency_penalty
            - memory_penalty
            - cpu_penalty
        )


def average_run_metrics(results: list[RunResult]) -> dict[str, float]:
    """Computes the per-metric mean across settled baseline `RunResult`s."""
    metric_keys = {key for res in results for key in res.metrics}
    return {
        key: statistics.fmean(
            res.metrics[key] for res in results if key in res.metrics
        )
        for key in sorted(metric_keys)
    }


@dataclass(frozen=True)
class Baseline:
    """Summary of repeated default-configuration runs used to measure jitter."""

    scores: tuple[float, ...]
    mean_metrics: dict[str, float] = field(default_factory=dict)

    @property
    def mean(self) -> float:
        """Arithmetic mean of baseline scores."""
        return statistics.fmean(self.scores)

    @property
    def stdev(self) -> float:
        """Sample stdev of baseline scores (`0.0` when only 1 run exists)."""
        return statistics.stdev(self.scores) if len(self.scores) > 1 else 0.0

    @property
    def cv_pct(self) -> float:
        """Coefficient of variation expressed as a percentage of `abs(mean)`."""
        denom = abs(self.mean)
        return (100.0 * self.stdev / denom) if denom > 1e-9 else 0.0

    def noise_threshold(self, noise_k: float) -> float:
        """Minimum score gain required to beat baseline jitter (`k * stdev`)."""
        return noise_k * self.stdev

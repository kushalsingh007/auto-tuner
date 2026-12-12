"""Unit tests for scoring.py guardrails, profile weights, and Trial data."""

from __future__ import annotations

import math

from optimizer_agent import scoring
from optimizer_agent.strategies import base


def test_missing_metric_returns_neg_inf_instead_of_key_error() -> None:
    obj = scoring.Objective(metric="write_throughput")
    result = scoring.RunResult(run_id="r1", metrics={}, settled=True)
    assert obj.score(result) == float("-inf")


def test_unsettled_run_returns_neg_inf() -> None:
    obj = scoring.Objective(metric="write_throughput")
    result = scoring.RunResult(
        run_id="r1",
        metrics={"write_throughput": 50000.0},
        settled=False,
    )
    assert obj.score(result) == float("-inf")


def test_guardrails_reject_rss_cpu_and_p99_regressions() -> None:
    base_metrics = {
        "write_throughput": 10000.0,
        "read_throughput": 5000.0,
        "write_latency_p99_ms": 20.0,
        "read_latency_p99_ms": 10.0,
        "store_rss_mb": 2000.0,
        "store_cpu_pct": 40.0,
    }
    obj = scoring.Objective(
        profile="balanced",
        max_rss_mb=4096.0,
        max_cpu_pct=85.0,
        max_p99_regression_ratio=1.25,
    ).with_baseline_metrics(base_metrics)

    high_rss = scoring.RunResult(
        run_id="rss-breach",
        metrics={
            **base_metrics,
            "write_throughput": 15000.0,
            "store_rss_mb": 5000.0,
        },
        settled=True,
    )
    assert obj.check_guardrails(high_rss) == "rss_cap"
    assert obj.score(high_rss) == float("-inf")

    high_cpu = scoring.RunResult(
        run_id="cpu-breach",
        metrics={
            **base_metrics,
            "write_throughput": 15000.0,
            "store_cpu_pct": 92.0,
        },
        settled=True,
    )
    assert obj.check_guardrails(high_cpu) == "cpu_cap"
    assert obj.score(high_cpu) == float("-inf")

    bad_read_p99 = scoring.RunResult(
        run_id="p99-breach",
        metrics={
            **base_metrics,
            "write_throughput": 15000.0,
            "read_latency_p99_ms": 15.0,
        },
        settled=True,
    )
    assert obj.check_guardrails(bad_read_p99) == "p99_latency_cap"
    assert obj.score(bad_read_p99) == float("-inf")


def test_static_bucket_memory_budget_rejection() -> None:
    obj = scoring.Objective(
        profile="write",
        node_memory_budget_mb=1024.0,
    )
    result = scoring.RunResult(
        run_id="mem-budget",
        metrics={"write_throughput": 12000.0, "open_datastores": 12.0},
        settled=True,
    )
    candidate_cfg = {
        "rocksdb_write_buffer_size_bytes": str(64 * 1024 * 1024),
        "rocksdb_max_write_buffer_number": "2",
        "rocksdb_block_cache_size_mb": "64",
    }
    assert (
        obj.check_guardrails(result, config=candidate_cfg)
        == "memory_budget_cap"
    )
    assert obj.score(result, config=candidate_cfg) == float("-inf")


def test_auto_weights_and_memory_cpu_penalties() -> None:
    base_metrics = {
        "write_throughput": 10000.0,
        "read_throughput": 30000.0,
        "write_latency_p99_ms": 20.0,
        "read_latency_p99_ms": 10.0,
        "store_rss_mb": 1000.0,
        "store_cpu_pct": 30.0,
    }
    obj = scoring.Objective.from_profile(
        profile="auto",
        read_write_ratio=3.0,
        max_rss_mb=4096.0,
        max_cpu_pct=90.0,
    ).with_baseline_metrics(base_metrics)
    assert math.isclose(obj.read_weight, 0.75)
    assert math.isclose(obj.write_weight, 0.25)

    lean_win = scoring.RunResult(
        run_id="lean",
        metrics={**base_metrics, "read_throughput": 36000.0},
        settled=True,
    )
    bloated_win = scoring.RunResult(
        run_id="bloated",
        metrics={
            **base_metrics,
            "read_throughput": 36000.0,
            "store_rss_mb": 3000.0,
            "store_cpu_pct": 75.0,
        },
        settled=True,
    )
    assert obj.score(lean_win) > obj.score(bloated_win)


def test_trial_carries_metrics_notes_and_rejection_reason() -> None:
    prop = base.Proposal(config={"a": "1"}, rationale="step a")
    trial = base.Trial(
        proposal=prop,
        score=1.2,
        accepted=True,
        metrics={"write_throughput": 1234.0},
        notes=["ok"],
        rejection_reason=None,
    )
    assert trial.metrics["write_throughput"] == 1234.0
    assert trial.notes == ["ok"]

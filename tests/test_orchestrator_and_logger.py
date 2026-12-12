"""Unit tests for run_logger.py naming/masking and orchestrator.py loop."""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

from optimizer_agent import (
    benchmark_runner,
    orchestrator,
    run_logger,
    scoring,
    search_space,
)
from optimizer_agent.strategies import hill_climbing


def _make_small_space() -> search_space.SearchSpace:
    return search_space.SearchSpace(
        knobs={
            "rocksdb_write_buffer_size_bytes": search_space.Knob(
                name="rocksdb_write_buffer_size_bytes",
                values=("8388608", "16777216", "33554432", "67108864"),
                default="16777216",
            ),
            "rocksdb_bloom_filter_num_bits_per_key": (
                search_space.Knob(
                    name="rocksdb_bloom_filter_num_bits_per_key",
                    values=("4", "6", "8", "10"),
                    default="4",
                )
            ),
        },
        forbidden=frozenset({"comparator"}),
    )


def test_build_default_log_path_is_self_describing() -> None:
    fixed_ts = datetime(2026, 12, 10, 9, 30, 0, tzinfo=timezone.utc)
    path = run_logger.build_default_log_path(
        is_mock=True,
        profile="auto",
        use_llm=False,
        timestamp=fixed_ts,
    )
    assert path == Path(
        "artifacts/runs/20261210-093000_mock_profile-auto_no-llm.jsonl"
    )


def test_mask_proprietary_text_redacts_ips_and_paths() -> None:
    raw = {
        "host": "10.0.0.5",
        "note": "storage_daemon on /opt/auto-tuner/main",
        "cfg": {"rocksdb_block_cache_size_mb": "64"},
    }
    masked = run_logger.mask_proprietary_text(raw)
    dumped = json.dumps(masked)
    assert "10.0.0.5" not in dumped
    assert "/opt/auto-tuner" not in dumped
    assert "<node-ip>" in dumped
    assert "<redacted-path>" in dumped
    assert "block_cache_size_mb" in dumped


def test_orchestrator_emits_typed_events_and_restores_on_reverted_end(
    tmp_path: Path,
) -> None:
    space = _make_small_space()

    class RegressingRunner(benchmark_runner.MockBenchmarkRunner):
        """Scores defaults highest so candidates revert and trigger restore."""

        def run(
            self,
            config: dict[str, str],
            run_id: str,
            workload_mode: str = "add",
        ) -> scoring.RunResult:
            self.apply_and_verify(config)
            is_default = config == space.defaults()
            tput = 20000.0 if is_default else 15000.0
            return scoring.RunResult(
                run_id=run_id,
                metrics={
                    "write_throughput": tput,
                    "read_throughput": 8000.0,
                    "write_latency_p99_ms": 15.0,
                    "read_latency_p99_ms": 8.0,
                    "store_rss_mb": 1200.0,
                    "store_cpu_pct": 40.0,
                    "open_datastores": 8.0,
                },
                settled=True,
                notes=["scripted"],
            )

    runner = RegressingRunner(seed=0)
    log_file = tmp_path / "session.jsonl"
    sink = run_logger.RunLogger(log_path=log_file, run_id="test-run-01")
    tuner = orchestrator.TuningAgent(
        space=space,
        strategy=hill_climbing.HillClimbing(space, random.Random(0)),
        runner=runner,
        objective=scoring.Objective.from_profile("balanced"),
        settings=orchestrator.AgentSettings(
            budget=5,
            baseline_runs=2,
            noise_k=2.0,
            patience=2,
        ),
        log_path=log_file,
        workload={"seeks": 10, "gets": 90, "write_ops": 100},
        logger_sink=sink,
    )

    mermaid = tuner.draw_mermaid()
    assert "calibrate_baseline" in mermaid
    assert "restore_best" in mermaid

    report = tuner.run()
    assert report.turns == 2
    assert "plateau" in report.stop_reason
    assert runner.last_applied_config == space.defaults()
    assert runner.restored_configs == [space.defaults()]

    events = [json.loads(ln) for ln in log_file.read_text().splitlines()]
    event_names = [e["event"] for e in events]
    assert event_names[0] == "trace_ingested"
    assert event_names.count("baseline_run") == 2
    assert "baseline_scored" in event_names
    assert event_names.count("turn_completed") == 2
    assert event_names[-1] == "loop_stopped"

    stop_data = events[-1]["data"]
    assert stop_data["restored_best"] is True
    obs = stop_data["observability"]
    assert "proposal_hit_rate" in obs
    assert "guardrail_rejection_breakdown" in obs
    assert "trace_unmodeled_seek_ratio" in obs

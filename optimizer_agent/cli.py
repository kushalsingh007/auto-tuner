"""Command-line entry point for Auto-Tuner (`python -m optimizer_agent.cli`).

Purpose:
  Parses CLI flags, loads `.env` credentials, summarizes RocksDB `.trace` files
  via `rocksdb_trace_profiler.py`, wires `SearchSpace`, `BenchmarkRunner`,
  `Objective`, `LLMReasoner`, and `RunLogger` into `TuningAgent`
  (`orchestrator.py`), and prints the final summary report.

Default run-log output naming:
  When `--log` is omitted, each run writes to a self-describing JSONL file:
    `artifacts/runs/<YYYYMMDD-HHMMSS>_<mock|cluster>_profile-<p>_<llm|no-llm>.jsonl`
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path

from optimizer_agent import (
    agent_tools,
    benchmark_runner,
    llm_client,
    orchestrator,
    reasoner,
    rocksdb_trace_profiler,
    run_logger,
    scoring,
    search_space,
    strategies,
)


def load_dotenv(dotenv_path: Path) -> None:
    """Loads `KEY=VALUE` lines from `dotenv_path` preserving special chars."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or "=" not in raw_line:
            continue
        raw_key, raw_val = raw_line.split("=", 1)
        key = raw_key.strip().removeprefix("export ").strip()
        value = raw_val.rstrip("\r")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and value and not os.environ.get(key):
            os.environ[key] = value


def build_arg_parser() -> argparse.ArgumentParser:
    """Constructs the CLI argument parser for Auto-Tuner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--space",
        required=True,
        help="Path to the knob search-space JSON file",
    )
    parser.add_argument(
        "--strategy",
        choices=sorted(strategies.STRATEGIES),
        default="hill_climbing",
    )
    parser.add_argument(
        "--profile",
        choices=scoring.PROFILES,
        default="auto",
        help="Workload profile weighting (auto, write, read, balanced)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run locally against MockBenchmarkRunner without a cluster",
    )
    parser.add_argument(
        "--node-ip",
        help="Driver node IP for ClusterBenchmarkRunner",
    )
    parser.add_argument(
        "--trace-path",
        default="",
        help="RocksDB trace directory on the cluster node",
    )
    parser.add_argument(
        "--trace",
        help="Local RocksDB .trace file or directory to summarize",
    )
    parser.add_argument(
        "--trace-max-records",
        type=int,
        default=0,
        help="Max records per trace file (0 = full file)",
    )
    parser.add_argument(
        "--trace-max-files",
        type=int,
        default=4,
        help="Max trace files when --trace is a directory (0 = all)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM reasoning and run pure algorithmic neighbor search",
    )
    parser.add_argument("--metric", default="write_throughput")
    parser.add_argument(
        "--minimize",
        action="store_true",
        help="Lower target metric is better (for single-metric mode)",
    )
    parser.add_argument("--max-rss-mb", type=float, default=None)
    parser.add_argument("--node-memory-budget-mb", type=float, default=None)
    parser.add_argument("--max-cpu-pct", type=float, default=None)
    parser.add_argument("--max-p99-regression", type=float, default=1.25)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--baseline-runs", type=int, default=3)
    parser.add_argument("--noise-k", type=float, default=2.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--duration-secs",
        type=int,
        default=900,
        help="Benchmark workload duration per trial in seconds (default 900)",
    )
    parser.add_argument(
        "--settle-secs",
        type=int,
        default=120,
        help="Post-writable stabilization wait in seconds (default 120)",
    )
    parser.add_argument(
        "--restart-wait-secs",
        type=int,
        default=20,
        help="Per-node wait after storage_daemon.sh start in seconds (default 20)",
    )
    parser.add_argument(
        "--first-entity-id",
        type=int,
        default=None,
        help="Starting entity ID for cluster benchmark views (auto if omitted)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--log",
        default=None,
        help="Explicit JSONL output path (defaults to timestamped file)",
    )
    parser.add_argument(
        "--print-graph",
        action="store_true",
        help="Print the compiled LangGraph Mermaid diagram and exit",
    )
    return parser


def main() -> None:
    """CLI entry point wired to `auto-tuner`."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args()
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    space = search_space.SearchSpace.from_json(args.space)
    base_strategy = strategies.STRATEGIES[args.strategy](
        space, random.Random(args.seed)
    )

    workload = (
        rocksdb_trace_profiler.summarize_trace_path(
            args.trace,
            args.trace_max_records,
            args.trace_max_files,
        )
        if args.trace
        else {}
    )
    if workload and not args.print_graph:
        print("workload summary:", json.dumps(workload))

    if args.mock or args.print_graph:
        runner: benchmark_runner.BenchmarkRunner = (
            benchmark_runner.MockBenchmarkRunner(seed=args.seed)
        )
    else:
        if not args.node_ip:
            raise SystemExit("--node-ip is required unless --mock is set")
        runner = benchmark_runner.ClusterBenchmarkRunner(
            node_ip=args.node_ip,
            trace_path=args.trace_path,
            duration_secs=args.duration_secs,
            settle_secs=args.settle_secs,
            restart_wait_secs=args.restart_wait_secs,
            first_entity_id=args.first_entity_id,
        )

    rw_ratio = workload.get("read_write_ratio")
    objective = scoring.Objective.from_profile(
        profile=args.profile,
        read_write_ratio=float(rw_ratio) if rw_ratio is not None else None,
        metric=args.metric,
        maximize=not args.minimize,
        max_rss_mb=args.max_rss_mb,
        node_memory_budget_mb=args.node_memory_budget_mb,
        max_cpu_pct=args.max_cpu_pct,
        max_p99_regression_ratio=args.max_p99_regression,
    )

    registry = agent_tools.build_tool_registry(
        space=space,
        runner=runner,
        workload=workload,
        state_provider=lambda: {
            "defaults": space.defaults(),
            "profile": args.profile,
        },
    )

    client = llm_client.ChatClient()
    active_strategy = base_strategy
    if not args.no_llm:
        active_strategy = reasoner.LLMReasoner(
            space=space,
            strategy=base_strategy,
            client=client,
            workload=workload,
            objective_label=(
                f"profile={args.profile} "
                f"(write_weight={objective.write_weight:.2f}, "
                f"read_weight={objective.read_weight:.2f})"
            ),
            diagnostic_tools=registry.read_only_specs(),
        )

    log_path = (
        Path(args.log)
        if args.log
        else run_logger.build_default_log_path(
            is_mock=bool(args.mock),
            profile=args.profile,
            use_llm=not args.no_llm,
        )
    )
    logger_sink = run_logger.RunLogger(log_path=log_path)
    tuner = orchestrator.TuningAgent(
        space=space,
        strategy=active_strategy,
        runner=runner,
        objective=objective,
        settings=orchestrator.AgentSettings(
            budget=args.budget,
            baseline_runs=args.baseline_runs,
            noise_k=args.noise_k,
            patience=args.patience,
        ),
        log_path=log_path,
        workload=workload,
        logger_sink=logger_sink,
        judge_client=None if args.no_llm else client,
    )

    if args.print_graph:
        print(tuner.draw_mermaid())
        return

    report = tuner.run()
    print(f"run id: {logger_sink.run_id}")
    print(f"log file: {report.log_path}")
    print(f"stop reason: {report.stop_reason}")
    print(f"turns: {report.turns}")
    print(
        f"baseline mean: {report.baseline.mean:.4f} "
        f"(stdev {report.baseline.stdev:.4f})"
    )
    print(f"best score: {report.best_score:.4f}")
    print(f"restored best on exit: {report.restored_best}")
    print(f"best config: {json.dumps(report.best_config)}")
    print(f"observability: {json.dumps(report.observability)}")


if __name__ == "__main__":
    main()

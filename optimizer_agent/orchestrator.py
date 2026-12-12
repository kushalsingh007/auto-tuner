"""Checkpointed multi-turn LangGraph tuning loop (`TuningAgent`, `AutoTunerState`).

Purpose:
  Coordinates the end-to-end RocksDB optimization session as a `LangGraph`
  state machine across `1..N` turns:
    1. `ingest_trace`: runs `runner.preflight()` and logs workload summary.
    2. `calibrate_baseline`: runs baseline defaults `N` times to measure noise.
    3. `reason`: asks `strategy` / `LLMReasoner` for the next single-knob move.
    4. `validate_config`: verifies allowlist and blacklist safety rules.
    5. `run_experiment`: executes the candidate config via `BenchmarkRunner`.
    6. `evaluate_turn`: checks resource/latency caps, scores the trial, logs
       decisions, and checks `budget` / `patience` stopping conditions.
    7. `restore_best`: restores `best_config` if the final trial was reverted.

How `orchestrator.py` differs from `benchmark_runner.py`:
  `orchestrator.py` owns the **multi-turn tuning state machine** (deciding
  which config to try next, scoring against noise, tracking `best_config` and
  `patience`). It delegates every single-trial cluster or mock benchmark run to
  `benchmark_runner.py` (`BenchmarkRunner`).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from optimizer_agent import (
    benchmark_runner,
    llm_client,
    reasoner,
    run_logger,
    scoring,
    search_space,
)
from optimizer_agent.strategies import base


@dataclass(frozen=True)
class AgentSettings:
    """Turn budget, baseline repeat count, noise multiplier, and patience."""

    budget: int = 20
    baseline_runs: int = 3
    noise_k: float = 2.0
    patience: int = 5


@dataclass
class AgentReport:
    """Summary returned when a `TuningAgent.run()` session finishes."""

    baseline: scoring.Baseline
    best_config: search_space.Config
    best_score: float
    turns: int
    stop_reason: str
    log_path: Path | None = None
    restored_best: bool = False
    observability: dict[str, Any] = field(default_factory=dict)


class AutoTunerState(TypedDict, total=False):
    """Typed session state persisted across LangGraph node boundaries."""

    run_id: str
    turn: int
    best_config: dict[str, str]
    best_score: float
    threshold: float
    since_improvement: int
    stop_reason: str
    done: bool
    current_proposal: base.Proposal | None
    current_result: scoring.RunResult | None
    reason_sec: float
    history: list[base.Trial]
    verdicts: list[str]
    tool_calls_per_turn: list[int]
    llm_latencies_ms: list[float]
    restored_best: bool


class TuningAgent:
    """Runs the checkpointed LangGraph RocksDB optimization state machine."""

    def __init__(
        self,
        space: search_space.SearchSpace,
        strategy: base.Strategy,
        runner: benchmark_runner.BenchmarkRunner,
        objective: scoring.Objective,
        settings: AgentSettings,
        log_path: Path,
        workload: dict[str, Any] | None = None,
        logger_sink: run_logger.RunLogger | None = None,
        judge_client: llm_client.ChatClient | None = None,
    ) -> None:
        """Initializes the orchestrator and compiles its `StateGraph`."""
        self.space = space
        self.strategy = strategy
        self.runner = runner
        self.objective = objective
        self.settings = settings
        self.log_path = log_path
        self.workload = dict(workload or {})
        self.logger_sink = logger_sink or run_logger.RunLogger(
            log_path=log_path
        )
        self.judge_client = judge_client
        self._baseline: scoring.Baseline | None = None
        self._checkpointer = MemorySaver()
        self._graph = self._compile_state_graph()

    def _compile_state_graph(self) -> Any:
        graph_builder: StateGraph = StateGraph(AutoTunerState)
        graph_builder.add_node("ingest_trace", self._node_ingest_trace)
        graph_builder.add_node(
            "calibrate_baseline", self._node_calibrate_baseline
        )
        graph_builder.add_node("reason", self._node_reason)
        graph_builder.add_node("validate_config", self._node_validate_config)
        graph_builder.add_node("run_experiment", self._node_run_experiment)
        graph_builder.add_node("evaluate_turn", self._node_evaluate_turn)
        graph_builder.add_node("restore_best", self._node_restore_best)

        graph_builder.add_edge(START, "ingest_trace")
        graph_builder.add_edge("ingest_trace", "calibrate_baseline")
        graph_builder.add_conditional_edges(
            "calibrate_baseline",
            lambda state: "restore_best" if state.get("done") else "reason",
            {"reason": "reason", "restore_best": "restore_best"},
        )
        graph_builder.add_conditional_edges(
            "reason",
            lambda state: (
                "restore_best" if state.get("done") else "validate_config"
            ),
            {
                "validate_config": "validate_config",
                "restore_best": "restore_best",
            },
        )
        graph_builder.add_edge("validate_config", "run_experiment")
        graph_builder.add_edge("run_experiment", "evaluate_turn")
        graph_builder.add_conditional_edges(
            "evaluate_turn",
            lambda state: "restore_best" if state.get("done") else "reason",
            {"reason": "reason", "restore_best": "restore_best"},
        )
        graph_builder.add_edge("restore_best", END)
        return graph_builder.compile(checkpointer=self._checkpointer)

    def draw_mermaid(self) -> str:
        """Returns the Mermaid diagram of the compiled LangGraph state graph."""
        return str(self._graph.get_graph().draw_mermaid())

    def run(self) -> AgentReport:
        """Runs baseline calibration, optimization turns, and safe teardown."""
        defaults = self.space.defaults()
        self.space.validate(defaults)
        initial_state: AutoTunerState = {
            "run_id": self.logger_sink.run_id,
            "turn": 0,
            "best_config": defaults,
            "best_score": float("-inf"),
            "threshold": 0.0,
            "since_improvement": 0,
            "stop_reason": "budget exhausted",
            "done": False,
            "history": [],
            "verdicts": [],
            "tool_calls_per_turn": [],
            "llm_latencies_ms": [],
            "restored_best": False,
        }
        best_known_config: dict[str, str] = dict(defaults)
        invoke_config: dict[str, Any] = {
            "configurable": {"thread_id": self.logger_sink.run_id},
            "recursion_limit": max(100, self.settings.budget * 10 + 25),
        }
        callbacks = self.logger_sink.langgraph_callbacks()
        if callbacks:
            invoke_config["callbacks"] = callbacks

        try:
            final_state: AutoTunerState = self._graph.invoke(
                initial_state, config=invoke_config
            )
            best_known_config = dict(final_state.get("best_config", defaults))
        except Exception:
            if (
                self.runner.last_applied_config is not None
                and self.runner.last_applied_config != best_known_config
            ):
                self.runner.restore(best_known_config)
            self.logger_sink.flush()
            raise

        assert self._baseline is not None
        observability = self._summarize_observability(
            final_state, self._baseline
        )
        return AgentReport(
            baseline=self._baseline,
            best_config=best_known_config,
            best_score=float(final_state["best_score"]),
            turns=len(final_state.get("history", [])),
            stop_reason=str(final_state.get("stop_reason", "budget exhausted")),
            log_path=self.log_path,
            restored_best=bool(final_state.get("restored_best", False)),
            observability=observability,
        )

    def _node_ingest_trace(self, _state: AutoTunerState) -> dict[str, Any]:
        preflight_info = self.runner.preflight()
        if self.workload:
            self.logger_sink.emit(
                "trace_ingested",
                turn=0,
                data={"workload": self.workload, "preflight": preflight_info},
            )
        return {}

    def _node_calibrate_baseline(self, state: AutoTunerState) -> dict[str, Any]:
        defaults = state["best_config"]
        baseline_results: list[scoring.RunResult] = []
        for idx in range(self.settings.baseline_runs):
            run_id = f"baseline-{idx + 1}"
            self.runner.last_applied_config = dict(defaults)
            result = self.runner.run(defaults, run_id=run_id)
            self.logger_sink.emit("baseline_run", turn=0, data=asdict(result))
            if not result.settled:
                raise RuntimeError(f"baseline run {idx + 1} did not settle")
            baseline_results.append(result)

        mean_baseline_metrics = scoring.average_run_metrics(baseline_results)
        self.objective = self.objective.with_baseline_metrics(
            mean_baseline_metrics
        )
        scores = tuple(
            self.objective.score(res, config=defaults)
            for res in baseline_results
        )
        baseline = scoring.Baseline(
            scores=scores, mean_metrics=mean_baseline_metrics
        )
        self._baseline = baseline
        threshold = baseline.noise_threshold(self.settings.noise_k)

        if isinstance(self.strategy, reasoner.LLMReasoner):
            self.strategy.set_baseline(baseline, self.settings.noise_k)

        self.logger_sink.emit(
            "baseline_scored",
            turn=0,
            data={
                "scores": list(scores),
                "mean": baseline.mean,
                "stdev": baseline.stdev,
                "cv_pct": round(baseline.cv_pct, 3),
                "noise_threshold": threshold,
                "defaults": defaults,
            },
        )
        return {
            "best_score": baseline.mean,
            "threshold": threshold,
            "done": self.settings.budget <= 0,
        }

    def _node_reason(self, state: AutoTunerState) -> dict[str, Any]:
        next_turn = state.get("turn", 0) + 1
        if next_turn > self.settings.budget:
            return {"done": True, "stop_reason": "budget exhausted"}

        reason_start = time.time()
        try:
            proposal = self.strategy.propose(
                state["best_config"],
                state.get("history", []),
            )
        except StopIteration as exc:
            return {"done": True, "stop_reason": str(exc)}

        reason_sec = round(time.time() - reason_start, 3)
        tool_calls = int(getattr(self.strategy, "last_tool_calls", 0))
        llm_ms = float(getattr(self.strategy, "last_latency_ms", 0.0))
        return {
            "turn": next_turn,
            "current_proposal": proposal,
            "reason_sec": reason_sec,
            "tool_calls_per_turn": [
                *state.get("tool_calls_per_turn", []),
                tool_calls,
            ],
            "llm_latencies_ms": [
                *state.get("llm_latencies_ms", []),
                llm_ms,
            ],
        }

    def _node_validate_config(self, state: AutoTunerState) -> dict[str, Any]:
        proposal = state["current_proposal"]
        assert proposal is not None
        self.space.validate(proposal.config)
        return {}

    def _node_run_experiment(self, state: AutoTunerState) -> dict[str, Any]:
        proposal = state["current_proposal"]
        assert proposal is not None
        turn = state["turn"]
        self.runner.last_applied_config = dict(proposal.config)
        result = self.runner.run(proposal.config, run_id=f"turn-{turn}")
        return {"current_result": result}

    def _node_evaluate_turn(self, state: AutoTunerState) -> dict[str, Any]:
        turn = state["turn"]
        proposal = state["current_proposal"]
        result = state["current_result"]
        assert proposal is not None and result is not None

        best_before = state["best_score"]
        threshold = state["threshold"]
        prior_history = list(state.get("history", []))

        guardrail_breach = self.objective.check_guardrails(
            result, config=proposal.config
        )
        score = self.objective.score(result, config=proposal.config)
        accepted = guardrail_breach is None and self.strategy.accept(
            score, best_before, threshold
        )
        rejection_reason = (
            None if accepted else (guardrail_breach or "noise_or_regression")
        )

        verdict, judge_comment = reasoner.judge_rationale(
            self.judge_client,
            self.workload,
            prior_history,
            proposal,
        )

        turn_metrics = dict(result.metrics)
        turn_metrics["reason_sec"] = state.get("reason_sec", 0.0)
        trial = base.Trial(
            proposal=proposal,
            score=score,
            accepted=accepted,
            metrics=turn_metrics,
            notes=list(result.notes),
            rejection_reason=rejection_reason,
        )
        updated_history = [*prior_history, trial]
        updated_verdicts = [*state.get("verdicts", []), verdict]

        self.logger_sink.emit(
            "turn_completed",
            turn=turn,
            data={
                "config": proposal.config,
                "rationale": proposal.rationale,
                "source": proposal.source,
                "result": asdict(result),
                "score": score,
                "best_score_before": best_before,
                "noise_threshold": threshold,
                "decision": "kept" if accepted else "reverted",
                "rejection_reason": rejection_reason,
                "reasoning_eval": verdict,
                "reasoning_comment": judge_comment,
            },
        )
        self.logger_sink.record_turn_scores(
            turn=turn,
            score=score,
            accepted=accepted,
            run_metrics=turn_metrics,
            reasoning_verdict=verdict,
            reasoning_comment=judge_comment,
        )

        if accepted:
            best_config = dict(proposal.config)
            best_score = score
            since_improvement = 0
        else:
            best_config = state["best_config"]
            best_score = best_before
            since_improvement = state.get("since_improvement", 0) + 1

        done = False
        stop_reason = state.get("stop_reason", "budget exhausted")
        if since_improvement >= self.settings.patience:
            done = True
            stop_reason = (
                f"plateau: no improvement in {self.settings.patience} turns"
            )
        elif turn >= self.settings.budget:
            done = True
            stop_reason = "budget exhausted"

        return {
            "best_config": best_config,
            "best_score": best_score,
            "since_improvement": since_improvement,
            "history": updated_history,
            "verdicts": updated_verdicts,
            "done": done,
            "stop_reason": stop_reason,
        }

    def _node_restore_best(self, state: AutoTunerState) -> dict[str, Any]:
        best_cfg = state["best_config"]
        restored = False
        if (
            self.runner.last_applied_config is not None
            and self.runner.last_applied_config != best_cfg
        ):
            self.runner.restore(best_cfg)
            restored = True

        assert self._baseline is not None
        observability = self._summarize_observability(state, self._baseline)
        turns_used = len(state.get("history", []))
        self.logger_sink.emit(
            "loop_stopped",
            turn=turns_used,
            data={
                "stop_reason": state.get("stop_reason", "budget exhausted"),
                "best_config": best_cfg,
                "best_score": state["best_score"],
                "restored_best": restored,
                "observability": observability,
            },
        )
        self.logger_sink.flush()
        return {"restored_best": restored}

    def _summarize_observability(
        self,
        state: AutoTunerState,
        baseline: scoring.Baseline,
    ) -> dict[str, Any]:
        history = state.get("history", [])
        total_turns = len(history)
        kept_turns = [
            idx + 1 for idx, trial in enumerate(history) if trial.accepted
        ]
        verdicts = state.get("verdicts", [])
        llm_verdicts = [
            verdict
            for trial, verdict in zip(history, verdicts, strict=False)
            if trial.proposal.source == "llm"
        ]
        fallback_count = sum(
            1
            for trial in history
            if trial.proposal.source.startswith("fallback")
        )
        guardrail_counts = {
            "rss_cap": 0,
            "memory_budget_cap": 0,
            "cpu_cap": 0,
            "p99_latency_cap": 0,
        }
        for trial in history:
            if trial.rejection_reason in guardrail_counts:
                guardrail_counts[trial.rejection_reason] += 1

        noise_blocked_count = 0
        running_best = baseline.mean
        for trial in history:
            gain = trial.score - running_best
            if not trial.accepted and gain > 0.0:
                noise_blocked_count += 1
            if trial.accepted:
                running_best = trial.score

        seeks = float(self.workload.get("seeks", 0))
        gets_and_writes = float(
            self.workload.get("gets", 0) + self.workload.get("write_ops", 0)
        )
        unsettled_count = sum(
            1 for trial in history if trial.rejection_reason == "unsettled"
        )
        tool_calls = state.get("tool_calls_per_turn", [])

        return {
            "proposal_hit_rate": (
                round(len(kept_turns) / total_turns, 3) if total_turns else 0.0
            ),
            "turns_to_best": kept_turns[-1] if kept_turns else 0,
            "diagnostic_tool_calls_per_turn": (
                round(sum(tool_calls) / len(tool_calls), 2)
                if tool_calls
                else 0.0
            ),
            "reasoning_pass_rate": (
                round(llm_verdicts.count("good") / len(llm_verdicts), 3)
                if llm_verdicts
                else None
            ),
            "llm_fallback_rate": (
                round(fallback_count / total_turns, 3) if total_turns else 0.0
            ),
            "guardrail_rejection_breakdown": guardrail_counts,
            "baseline_cv_pct": round(baseline.cv_pct, 3),
            "noise_blocked_positive_turns": noise_blocked_count,
            "trace_unmodeled_seek_ratio": round(
                seeks / max(1.0, gets_and_writes), 4
            ),
            "unsettled_turn_rate": (
                round(unsettled_count / total_turns, 3) if total_turns else 0.0
            ),
        }

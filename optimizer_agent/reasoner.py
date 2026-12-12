"""RocksDB domain prompt builder, move selector, and binary rationale judge.

Purpose:
  1. `LLMReasoner`: Wraps an algorithmic `Strategy` (such as `HillClimbing`).
     Combines the metadata store's `configs/domain_knowledge.md` card, the `.trace`
     workload summary, baseline noise stats, and prior turn metrics/notes into
     a structured prompt, lets the LLM call read-only diagnostic tools via
     `llm_client.py`, and picks the next single-knob move (falling back to the
     wrapped `Strategy` if the LLM is unavailable or errors).
  2. `judge_rationale()`: Evaluates each turn's rationale as binary `'good'` or
     `'bad'` based on whether it cites concrete trace/metric evidence and
     avoids repeating already-tested moves.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from optimizer_agent import agent_tools, llm_client, scoring, search_space
from optimizer_agent.strategies import base

_DEFAULT_DOMAIN_CARD_PATH = (
    Path(__file__).resolve().parent.parent / "configs" / "domain_knowledge.md"
)

SYSTEM_PROMPT_HEADER = """You are Auto-Tuner, a RocksDB 6.4.6 performance tuning
agent for metadata store. Choose ONE configuration change per turn from the supplied
candidate moves. Base your choice on the metadata store domain rules below, the
workload profile from RocksDB query traces, the baseline noise threshold, and
the latency/memory/CPU metrics of earlier turns. You may call read-only
diagnostic tools before deciding. Never invent a knob or value outside the
candidate list. Reply with JSON only:
{"thought": "<2-3 sentences of RocksDB reasoning>", "candidate": <index>,
 "predicted_effect": "<expected throughput/latency/memory direction>"}"""

JUDGE_SYSTEM_PROMPT = """You are an objective RocksDB performance auditor.
Evaluate whether a tuning agent's turn rationale is "good" or "bad".
Mark "good" ONLY if all three hold:
1. Cites concrete workload trace or runtime metric evidence (not vague filler).
2. Proposes a causally sound RocksDB knob direction for that evidence.
3. Does not repeat an already-refuted move from prior turns.
Reply with JSON only: {"verdict": "good" | "bad", "reason": "<one sentence>"}"""


def load_domain_knowledge(path: Path | None = None) -> str:
    """Loads the curated metadata-store/RocksDB domain rules markdown file."""
    card_path = path or _DEFAULT_DOMAIN_CARD_PATH
    if card_path.is_file():
        return card_path.read_text(encoding="utf-8").strip()
    return ""


class LLMReasoner(base.Strategy):
    """Selects among `strategy.candidates()` using an LLM and tools."""

    def __init__(
        self,
        space: search_space.SearchSpace,
        strategy: base.Strategy,
        client: llm_client.ChatClient,
        workload: dict[str, Any],
        objective_label: str,
        diagnostic_tools: Sequence[agent_tools.ToolSpec] | None = None,
        domain_knowledge_path: Path | None = None,
        max_candidates: int = 16,
    ) -> None:
        """Initializes the domain reasoner around `strategy` and `client`."""
        super().__init__(space, strategy.rng)
        self.strategy = strategy
        self.client = client
        self.workload = workload
        self.objective_label = objective_label
        self.diagnostic_tools = list(diagnostic_tools or ())
        self.domain_knowledge = load_domain_knowledge(domain_knowledge_path)
        self.max_candidates = max_candidates
        self.baseline_summary: dict[str, Any] = {}
        self.last_tool_calls: int = 0
        self.last_latency_ms: float = 0.0
        self.last_predicted_effect: str = ""

    def set_baseline(
        self,
        baseline: scoring.Baseline,
        noise_k: float,
    ) -> None:
        """Stores calibrated baseline stats for inclusion in turn prompts."""
        self.baseline_summary = {
            "mean_score": round(baseline.mean, 4),
            "stdev": round(baseline.stdev, 4),
            "noise_threshold": round(baseline.noise_threshold(noise_k), 4),
            "mean_metrics": {
                key: round(val, 3) for key, val in baseline.mean_metrics.items()
            },
        }

    def accept(
        self,
        candidate_score: float,
        current_score: float,
        threshold: float,
    ) -> bool:
        """Delegates score acceptance comparison to the wrapped strategy."""
        return self.strategy.accept(candidate_score, current_score, threshold)

    def _build_system_prompt(self) -> str:
        if not self.domain_knowledge:
            return SYSTEM_PROMPT_HEADER
        return f"{SYSTEM_PROMPT_HEADER}\n\n{self.domain_knowledge}"

    def propose(
        self,
        current: search_space.Config,
        history: list[base.Trial],
    ) -> base.Proposal:
        """Asks the LLM to pick one candidate move, falling back safely."""
        candidates = self.strategy.candidates(current, history)
        if not candidates:
            raise StopIteration(
                "no untried candidate moves from the current best"
            )
        candidates = candidates[: self.max_candidates]
        self.last_tool_calls = 0
        self.last_predicted_effect = ""

        if not self.client.available:
            fallback_pick = candidates[0]
            return base.Proposal(
                config=fallback_pick.config,
                rationale=f"[llm unavailable] {fallback_pick.rationale}",
                source="fallback_unavailable",
            )

        call_start = time.time()
        try:
            reply, num_tool_calls = self.client.complete_with_tools(
                self._build_system_prompt(),
                self._build_user_prompt(current, history, candidates),
                tool_specs=self.diagnostic_tools,
            )
            self.last_latency_ms = round((time.time() - call_start) * 1000.0, 1)
            self.last_tool_calls = num_tool_calls
            selected_idx = int(reply["candidate"])
            chosen = candidates[selected_idx]
            thought = str(reply.get("thought", "")).strip()
            self.last_predicted_effect = str(
                reply.get("predicted_effect", "")
            ).strip()
            return base.Proposal(
                config=chosen.config,
                rationale=f"[llm] {thought} -> {chosen.rationale}",
                source="llm",
            )
        except (
            llm_client.LLMError,
            KeyError,
            ValueError,
            IndexError,
            TypeError,
        ) as exc:
            self.last_latency_ms = round((time.time() - call_start) * 1000.0, 1)
            fallback_pick = candidates[0]
            return base.Proposal(
                config=fallback_pick.config,
                rationale=f"[llm fallback: {exc}] {fallback_pick.rationale}",
                source="fallback_error",
            )

    def _build_user_prompt(
        self,
        current: search_space.Config,
        history: list[base.Trial],
        candidates: list[base.Proposal],
    ) -> str:
        recent_turns = [
            {
                "change": _extract_move_label(trial.proposal.rationale),
                "score": (
                    round(trial.score, 4)
                    if trial.score != float("-inf")
                    else "-inf"
                ),
                "kept": trial.accepted,
                "rejection_reason": trial.rejection_reason,
                "metrics": {
                    key: round(val, 2) for key, val in trial.metrics.items()
                },
                "notes": trial.notes[-2:],
            }
            for trial in history[-8:]
        ]
        return json.dumps(
            {
                "objective": self.objective_label,
                "baseline": self.baseline_summary,
                "workload_profile_from_traces": self.workload,
                "current_best_config": current,
                "recent_turns": recent_turns,
                "candidates": [
                    {"index": idx, "move": cand.rationale}
                    for idx, cand in enumerate(candidates)
                ],
            },
            indent=1,
        )


def _extract_move_label(rationale: str) -> str:
    """Extracts `'knob old -> new'` without cutting at the inner `'->'`."""
    _, sep, suffix = rationale.rpartition("-> hill climbing: ")
    if sep:
        return suffix.strip()
    if rationale.startswith("hill climbing: "):
        return rationale.removeprefix("hill climbing: ").strip()
    return rationale.strip()


def judge_rationale(
    client: llm_client.ChatClient | None,
    workload: dict[str, Any],
    history: list[base.Trial],
    proposal: base.Proposal,
) -> tuple[str, str]:
    """Scores `proposal.rationale` as binary `'good'` or `'bad'`.

    Args:
        client: Optional `ChatClient` used for LLM-as-a-judge evaluation.
        workload: Summarized `.trace` workload dictionary.
        history: Earlier `Trial` records prior to this turn.
        proposal: Candidate `Proposal` being evaluated.

    Returns:
        Tuple of `(verdict, one_sentence_reason)` where `verdict` is `'good'`
        or `'bad'`.
    """
    rationale_text = proposal.rationale
    if proposal.source != "llm" and not rationale_text.startswith("[llm]"):
        return "bad", "non-LLM fallback move without domain rationale"

    prior_moves = {_extract_move_label(t.proposal.rationale) for t in history}
    current_move = _extract_move_label(rationale_text)
    if current_move in prior_moves:
        return "bad", "repeated an already-evaluated candidate move"

    if client is not None and client.available:
        try:
            judge_input = json.dumps(
                {
                    "workload": workload,
                    "prior_moves": sorted(prior_moves),
                    "rationale": rationale_text,
                }
            )
            reply = client.complete_json(JUDGE_SYSTEM_PROMPT, judge_input)
            verdict = str(reply.get("verdict", "")).lower()
            if verdict in ("good", "bad"):
                return verdict, str(reply.get("reason", "judged by LLM"))
        except llm_client.LLMError:
            pass

    thought_text = rationale_text.split("->")[0].lower()
    domain_keywords = (
        "get",
        "write",
        "rmw",
        "bloom",
        "cache",
        "buffer",
        "compaction",
        "l0",
        "latency",
        "rss",
        "ratio",
        "batch",
    )
    keyword_hits = sum(1 for kw in domain_keywords if kw in thought_text)
    if keyword_hits >= 2 and len(thought_text) >= 30:
        return "good", "cites workload/RocksDB evidence for single-knob step"
    return "bad", "rationale lacks concrete workload or RocksDB evidence"

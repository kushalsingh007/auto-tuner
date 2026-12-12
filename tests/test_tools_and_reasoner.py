"""Unit tests for agent_tools.py, llm_client.py, and reasoner.py."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from optimizer_agent import (
    agent_tools,
    benchmark_runner,
    llm_client,
    reasoner,
    scoring,
    search_space,
)
from optimizer_agent.strategies import base, hill_climbing

ROOT = Path(__file__).resolve().parents[1]


def _make_space() -> search_space.SearchSpace:
    return search_space.SearchSpace.from_json(
        ROOT / "configs" / "search_space.json"
    )


def test_tool_registry_validates_search_space_before_running_experiment() -> (
    None
):
    space = _make_space()
    runner = benchmark_runner.MockBenchmarkRunner(seed=1)
    executed: list[dict[str, str]] = []

    registry = agent_tools.build_tool_registry(
        space=space,
        runner=runner,
        workload={"read_write_ratio": 2.0},
        state_provider=lambda: {
            "best_config": space.defaults(),
            "best_score": 1.0,
        },
        experiment_runner=lambda cfg, _rat, _mode: (
            executed.append(cfg) or {"decision": "kept"}
        ),
    )

    assert set(registry.names()) == {
        "get_workload_profile",
        "check_cluster_health",
        "inspect_rocksdb_stats",
        "get_tuning_state",
        "run_experiment",
        "restore_best_config",
    }
    assert len(registry.read_only_specs()) == 4

    prof = registry.invoke("get_workload_profile", {})
    assert prof["read_write_ratio"] == 2.0
    assert registry.diagnostic_calls == 1

    with pytest.raises(ValueError, match="forbidden"):
        registry.invoke(
            "run_experiment",
            {
                "config": {"comparator": "bad"},
                "rationale": "unsafe",
            },
        )
    assert executed == []


def test_reasoner_injects_domain_card_metrics_and_handles_tool_calls() -> None:
    space = _make_space()
    runner = benchmark_runner.MockBenchmarkRunner(seed=2)
    base_strategy = hill_climbing.HillClimbing(space, random.Random(0))

    registry = agent_tools.build_tool_registry(
        space=space,
        runner=runner,
        workload={"unseen_key_gets": 22000, "read_write_ratio": 1.8},
        state_provider=lambda: {"best_score": 1.0},
    )

    captured_prompts: list[tuple[str, str]] = []

    class FakeChatClient(llm_client.ChatClient):
        @property
        def available(self) -> bool:
            return True

        def complete_with_tools(
            self,
            system: str,
            user: str,
            tool_specs=None,
            max_tool_steps: int = 4,
        ) -> tuple[dict, int]:
            captured_prompts.append((system, user))
            if tool_specs:
                spec_map = {t.name: t for t in tool_specs}
                spec_map["inspect_rocksdb_stats"].handler({})
            payload = json.loads(user)
            idx = 0
            for item in payload["candidates"]:
                if "bloom_filter" in item["move"]:
                    idx = item["index"]
                    break
            return (
                {
                    "thought": (
                        "unseen_key_gets is 22000 under 4-bit block Bloom; "
                        "raising Bloom bits reduces negative-lookup disk reads."
                    ),
                    "candidate": idx,
                },
                1,
            )

    domain_reasoner = reasoner.LLMReasoner(
        space=space,
        strategy=base_strategy,
        client=FakeChatClient(),
        workload={"unseen_key_gets": 22000, "read_write_ratio": 1.8},
        objective_label="profile=auto",
        diagnostic_tools=registry.read_only_specs(),
    )
    domain_reasoner.set_baseline(
        scoring.Baseline(
            scores=(1.0, 1.02),
            mean_metrics={
                "write_throughput": 12000.0,
                "store_rss_mb": 1600.0,
            },
        ),
        noise_k=2.0,
    )

    prev_trial = base.Trial(
        proposal=base.Proposal(config=space.defaults(), rationale="prev"),
        score=0.98,
        accepted=False,
        metrics={"write_latency_p99_ms": 23.4, "store_rss_mb": 1650.0},
        notes=["MOCK"],
        rejection_reason="noise_or_regression",
    )
    proposal = domain_reasoner.propose(space.defaults(), [prev_trial])

    assert proposal.rationale.startswith("[llm]")
    assert domain_reasoner.last_tool_calls == 1
    sys_prompt, user_prompt = captured_prompts[0]
    assert "Per-Bucket Memory Multiplication" in sys_prompt
    parsed_user = json.loads(user_prompt)
    assert "baseline" in parsed_user
    rss = parsed_user["recent_turns"][0]["metrics"]["store_rss_mb"]
    assert rss == 1650.0


def test_binary_judge_rationale_scores_good_vs_bad() -> None:
    space = _make_space()
    bloom_knob = "rocksdb_bloom_filter_num_bits_per_key"
    good_prop = base.Proposal(
        config=space.defaults(),
        rationale=(
            "[llm] unseen_key_gets is 22000 with read_write_ratio 1.8; "
            "raising bloom_filter_num_bits_per_key 4 -> 6 cuts false positives "
            f"-> hill climbing: {bloom_knob} 4 -> 6"
        ),
    )
    verdict, comment = reasoner.judge_rationale(
        client=llm_client.ChatClient(llm_client.LLMConfig(backend="openai")),
        workload={"unseen_key_gets": 22000, "read_write_ratio": 1.8},
        history=[],
        proposal=good_prop,
    )
    assert verdict == "good"
    assert comment

    l0_knob = "rocksdb_level0_file_num_compaction_trigger"
    second_prop = base.Proposal(
        config=space.defaults(),
        rationale=(
            "[llm] unseen_key_gets is 22000; lowering L0 trigger 8 -> 6 "
            f"reduces L0 read fan-out -> hill climbing: {l0_knob} 8 -> 6"
        ),
        source="llm",
    )
    prior_trial = base.Trial(proposal=good_prop, score=1.02, accepted=True)
    verdict2, comment2 = reasoner.judge_rationale(
        client=None,
        workload={"unseen_key_gets": 22000, "read_write_ratio": 1.8},
        history=[prior_trial],
        proposal=second_prop,
    )
    assert verdict2 == "good"
    assert "repeated" not in comment2

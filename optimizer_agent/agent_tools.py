"""Callable agent tools bridging the LLM to BenchmarkRunner and SearchSpace.

Purpose:
  Defines the 6 tools Auto-Tuner registers for model tool-calling:
    - 4 read-only diagnostic tools (`get_workload_profile`,
      `check_cluster_health`, `inspect_rocksdb_stats`, `get_tuning_state`)
      that the LLM can call freely during reasoning.
    - 2 guarded action tools (`run_experiment`, `restore_best_config`) that
      enforce `SearchSpace.validate()` before any cluster action runs.

Why mutating steps are bundled inside `run_experiment`:
  Exposing flag updates, node restarts, settle waits, and benchmark launches as
  separate LLM tools would require 5 model round-trips per experiment and risk
  skipping `/flagz` verification or replica settling. Bundling them inside
  `run_experiment` enforces safety invariants in Python while keeping the
  underlying `BenchmarkRunner` methods separate if unbundled tools are needed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from optimizer_agent import benchmark_runner, search_space

ToolHandler = Callable[[Mapping[str, Any]], Any]
ExperimentRunner = Callable[
    [search_space.Config, str, str],
    dict[str, object],
]


@dataclass(frozen=True)
class ToolSpec:
    """Schema and execution callback for one LLM-callable tool."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler
    read_only: bool = True

    def to_openai_tool(self) -> dict[str, Any]:
        """Formats this tool as an OpenAI chat-completions `function` tool."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


class ToolRegistry:
    """Stores registered `ToolSpec`s and counts read-only diagnostic calls."""

    def __init__(self, specs: list[ToolSpec]) -> None:
        """Initializes the registry from `specs`."""
        self._specs = {spec.name: spec for spec in specs}
        self.diagnostic_calls = 0

    def names(self) -> list[str]:
        """Returns all registered tool names."""
        return list(self._specs)

    def read_only_specs(self) -> list[ToolSpec]:
        """Returns only read-only tools safe to expose during `reason`."""
        return [spec for spec in self._specs.values() if spec.read_only]

    def all_specs(self) -> list[ToolSpec]:
        """Returns all registered tools."""
        return list(self._specs.values())

    def invoke(self, name: str, arguments: Mapping[str, Any]) -> Any:
        """Executes tool `name` with `arguments`."""
        spec = self._specs.get(name)
        if spec is None:
            raise KeyError(f"unknown tool: {name}")
        return spec.handler(arguments)


def build_tool_registry(
    space: search_space.SearchSpace,
    runner: benchmark_runner.BenchmarkRunner,
    workload: dict[str, Any],
    state_provider: Callable[[], dict[str, Any]],
    experiment_runner: ExperimentRunner | None = None,
) -> ToolRegistry:
    """Creates the standard 4 diagnostic tools and 2 guarded action tools."""
    empty_schema: dict[str, Any] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    registry_holder: list[ToolRegistry] = []

    def _record_diagnostic_call() -> None:
        if registry_holder:
            registry_holder[0].diagnostic_calls += 1

    def _handle_get_workload(_args: Mapping[str, Any]) -> dict[str, Any]:
        _record_diagnostic_call()
        return dict(workload)

    def _handle_check_health(_args: Mapping[str, Any]) -> dict[str, object]:
        _record_diagnostic_call()
        return runner.preflight()

    def _handle_inspect_stats(args: Mapping[str, Any]) -> dict[str, object]:
        _record_diagnostic_call()
        raw_ip = args.get("node_ip")
        node_ip = str(raw_ip) if raw_ip else None
        return runner.collect_diagnostics(node_ip=node_ip)

    def _handle_get_state(_args: Mapping[str, Any]) -> dict[str, Any]:
        _record_diagnostic_call()
        return state_provider()

    def _handle_run_experiment(args: Mapping[str, Any]) -> dict[str, object]:
        raw_config = args.get("config") or {}
        candidate_cfg = {str(k): str(v) for k, v in dict(raw_config).items()}
        space.validate(candidate_cfg)
        rationale = str(args.get("rationale", ""))
        mode = str(args.get("workload_mode", "add"))
        if experiment_runner is None:
            result = runner.run(
                candidate_cfg, run_id="tool-run", workload_mode=mode
            )
            return {
                "run_id": result.run_id,
                "settled": result.settled,
                "metrics": result.metrics,
                "notes": result.notes,
            }
        return experiment_runner(candidate_cfg, rationale, mode)

    def _handle_restore_best(_args: Mapping[str, Any]) -> dict[str, object]:
        state = state_provider()
        best_cfg = state.get("best_config") or space.defaults()
        runner.restore(dict(best_cfg))
        return {"restored": best_cfg}

    specs = [
        ToolSpec(
            name="get_workload_profile",
            description="Return summarized workload profile from .trace files.",
            input_schema=empty_schema,
            handler=_handle_get_workload,
            read_only=True,
        ),
        ToolSpec(
            name="check_cluster_health",
            description="Check node free log disk space and replica counts.",
            input_schema=empty_schema,
            handler=_handle_check_health,
            read_only=True,
        ),
        ToolSpec(
            name="inspect_rocksdb_stats",
            description="Inspect live RocksDB RSS, CPU, and open datastores.",
            input_schema={
                "type": "object",
                "properties": {"node_ip": {"type": "string"}},
                "additionalProperties": False,
            },
            handler=_handle_inspect_stats,
            read_only=True,
        ),
        ToolSpec(
            name="get_tuning_state",
            description="Return best config, noise threshold, and history.",
            input_schema=empty_schema,
            handler=_handle_get_state,
            read_only=True,
        ),
        ToolSpec(
            name="run_experiment",
            description="Validate config and execute one full benchmark trial.",
            input_schema={
                "type": "object",
                "properties": {
                    "config": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    },
                    "rationale": {"type": "string"},
                    "workload_mode": {"type": "string"},
                },
                "required": ["config", "rationale"],
                "additionalProperties": False,
            },
            handler=_handle_run_experiment,
            read_only=False,
        ),
        ToolSpec(
            name="restore_best_config",
            description="Restore cluster flags to the current best_config.",
            input_schema=empty_schema,
            handler=_handle_restore_best,
            read_only=False,
        ),
    ]
    registry = ToolRegistry(specs)
    registry_holder.append(registry)
    return registry

"""Auto-Tuner: RocksDB parameter auto-optimizer for metadata store workloads.

Package layout:
  - `cli.py`: Command-line entry point and dependency wiring.
  - `orchestrator.py`: Multi-turn LangGraph tuning loop (`TuningAgent`).
  - `benchmark_runner.py`: Single-trial executor (`MockBenchmarkRunner` and
    `ClusterBenchmarkRunner`) called once per turn by `orchestrator.py`.
  - `rocksdb_trace_profiler.py`: Streams binary RocksDB `.trace` query captures
    into compact workload summaries (distinct from Langfuse LLM traces).
  - `search_space.py`: Loads tunable RocksDB knobs and enforces the blacklist.
  - `scoring.py`: Checks resource/latency guardrails and scores trial results.
  - `run_logger.py`: Writes per-run JSONL events and masked Langfuse traces.
  - `llm_client.py`: Sends chat/tool requests to OpenAI HTTP or Cursor SDK.
  - `agent_tools.py`: Read-only diagnostic tools and guarded experiment tools.
  - `reasoner.py`: Builds the RocksDB tuning prompt and judges rationales.
  - `ssh_runner.py`: Multiplexed SSH command execution for cluster nodes.
  - `strategies/`: Candidate neighbor generators (`HillClimbing`).
"""

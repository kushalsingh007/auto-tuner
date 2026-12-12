# Auto-Tuner: RocksDB Parameter Optimization Agent

Checkpointed `LangGraph` ReAct (`Reason -> Check -> Act -> Observe`) agent that
tunes RocksDB `6.4.6` parameters for metadata-store workloads using production
query traces, live cluster diagnostics, and two-stage resource/latency
guardrails.

## Directory Layout

```text
auto-tuner/
├── DESIGN.md                         # Canonical architecture & design spec
├── OPTIMIZATIONS.md                  # Prioritized post-MVP backlog
├── configs/
│   ├── search_space.json             # Audited RocksDB knobs & blacklist
│   └── domain_knowledge.md           # Compact RocksDB prompt card
├── docs/
│   ├── existing-baseline-parameters.md # Baseline RocksDB 6.4.6 overrides
│   ├── rocksdb-patches.md              # Custom patches on 6.4.6 / 6.7.3
│   ├── cluster-deployment-guide.md     # Placeholder cluster paths & rollback
│   └── access-patterns.md              # Access patterns & RMW deep-dive
├── optimizer_agent/
│   ├── cli.py                    # CLI entry point (--mock, --node-ip)
│   ├── orchestrator.py           # Multi-turn LangGraph loop & rollback
│   ├── benchmark_runner.py       # Single-trial runner (Mock / Cluster)
│   ├── rocksdb_trace_profiler.py # Binary RocksDB .trace query profiler
│   ├── search_space.py           # Knob schema & pre-flight safety validator
│   ├── scoring.py                # Stage A guardrails & Stage B profile score
│   ├── run_logger.py             # Langfuse callbacks, masking & JSONL logger
│   ├── llm_client.py             # Transport-only LLM client (OpenAI/Cursor)
│   ├── agent_tools.py            # 4 read-only tools + 2 guarded actions
│   ├── reasoner.py               # Domain prompt builder & binary judge
│   ├── ssh_runner.py             # Multiplexed SSH runner for cluster nodes
│   └── strategies/               # Strategy ABC and HillClimbing neighbors
├── scripts/
│   └── run_agent.sh              # Activates .venv and runs optimizer_agent
├── tests/                        # Deterministic unit tests for all modules
└── artifacts/                    # Git-ignored runtime artifacts
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"

# Inspect the compiled LangGraph Mermaid state machine
scripts/run_agent.sh \
  --space configs/search_space.json \
  --print-graph

# Local end-to-end run against MockBenchmarkRunner (no cluster required)
scripts/run_agent.sh \
  --space configs/search_space.json \
  --mock \
  --profile auto \
  --max-rss-mb 4096 \
  --max-cpu-pct 90

# Lab cluster run (set CLUSTER_* / SERVICE_* env vars first; see docs)
scripts/run_agent.sh \
  --space configs/search_space.json \
  --node-ip 192.0.2.1 \
  --profile write \
  --trace /path/to/sample.trace
```

See `DESIGN.md` for architecture and scoring details,
`docs/existing-baseline-parameters.md` for baseline configuration,
`docs/rocksdb-patches.md` for custom RocksDB patches, and
`docs/cluster-deployment-guide.md` for cluster env vars and rollback.

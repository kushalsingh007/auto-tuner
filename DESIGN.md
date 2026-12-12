# Design Doc: Auto-Tuner - Auto Optimizing RocksDB for Metadata-Store Workloads

- **Status:** Draft
- **Last Updated:** 2026-12-10
- **Companion Docs:**
  - `OPTIMIZATIONS.md`: Prioritized post-MVP backlog organized by module
  - `docs/existing-baseline-parameters.md`: Audited baseline RocksDB tunables
  - `docs/rocksdb-patches.md`: Custom patches applied to RocksDB `6.4.6` and
    `6.7.3`
  - `docs/cluster-deployment-guide.md`: Cluster topology, deployment, and
    rollback guide
  - `docs/access-patterns.md`: Deep-dive on storage access patterns,
    concurrent workloads, and Read-Modify-Write (RMW) behavior

---

## 1. Purpose

This document describes the design of **Auto-Tuner**, a single-agent ReAct
(`Reason -> Check -> Act -> Observe`) system that tunes RocksDB `6.4.6`
parameters for the metadata store. Auto-Tuner analyzes
captured production query traces and live cluster telemetry to discover
write-optimized, read-optimized, or balanced parameter profiles, enforces hard
memory, CPU, and tail-latency guardrails, keeps only changes whose score gain
exceeds run-to-run cluster variance, and restores the best verified
configuration on exit.

---

## 2. Context & Background

The metadata store is a distributed document-indexing and metadata store. It partitions
each index into shards ("buckets") replicated across cluster nodes; each bucket
replica stores its key-value records in an embedded RocksDB `6.4.6` instance
alongside a co-located full-text search server (see
`docs/existing-baseline-parameters.md` and `docs/rocksdb-patches.md`). Three
properties of this architecture motivate **Auto-Tuner**:

1. **Startup-Only Parameter Binding:**
   The metadata store reads RocksDB configuration flags only when opening a database
   instance and exposes no API to modify RocksDB options at runtime. Testing
   any parameter change on a live cluster therefore requires updating
   cluster-wide service flags, restarting the storage daemon one node at a
   time, and waiting for shard replicas and background compactions to
   stabilize.

2. **Costly Trials & Run-to-Run Cluster Variance:**
   Every live experiment requires a full rolling restart, a stabilization
   window, and a benchmark run, so exhaustive grid or random search is too
   expensive. At the same time, distributed storage nodes exhibit natural
   run-to-run throughput jitter, so single-run comparisons easily mistake
   normal variance for genuine improvements.

3. **Workload Shape Dictates Valid RocksDB Optimizations:**
   RocksDB has no single static configuration that excels across all access
   patterns. The active workload determines which parameters help versus hurt:
   - *Write-heavy ingestion* benefits from larger in-memory write buffers
     (memtables), higher background flush/compaction parallelism, and relaxed
     Level-0 (L0) compaction triggers.
   - *Point-lookup and Read-Modify-Write (RMW) workloads* (where updating a
     document first reads its existing version history before writing the
     merged record) are bottlenecked by L0 file fan-out and negative-lookup
     disk reads. They favor full-table Bloom filters, cached index/filter
     blocks, and fewer overlapping L0 files.
   - *Range-scan and background garbage-collection workloads* favor sequential
     readahead while bypassing the block cache so hot point-lookup blocks are
     not evicted.

   Effective tuning must therefore inspect the workload's read, write, RMW, and
   scan mix before proposing parameter changes, while accounting for memory and
   CPU side effects on co-located services.

---

## 3. Requirements

### 3.1 P0: Core System Requirements

- **Stateful closed-loop orchestration:**
  - Execute an unattended multi-turn optimization loop as a checkpointed
    `LangGraph` state graph with explicit node transitions and resumable state.
  - Support both a fast local mock execution mode (`--mock`, for deterministic
    loop testing without cluster hardware) and a live multi-node cluster mode.

- **Trace-, architecture-, and telemetry-grounded reasoning:**
  Supply the reasoning step with five explicit inputs before selecting each
  candidate change:
  - *Curated architecture profile:* compact summary of the metadata store's RocksDB
    layout (per-bucket caches, 4-bit block-based Bloom filter default, shared
    process-wide flush/compaction pools, and static level file-size scaling).
  - *Captured trace profile:* operation counts (point reads, iterator seeks,
    write batches), read-to-write ratio, Read-Modify-Write (`Get`-before-`Put`)
    frequency, unseen-key lookup count, and key/value/batch byte distributions.
  - *Baseline calibration summary:* baseline mean score, sample standard
    deviation, and the minimum score delta required to clear the noise floor.
  - *Prior trial history:* each previous turn's single-parameter change,
    write/read throughput, P99 latencies, memory/CPU usage, diagnostic notes,
    and keep/revert outcome.
  - *Live read-only cluster diagnostics:* daemon health, log-disk free space,
    open datastore count, replica writability, and per-node RocksDB counters.

- **Two-stage scoring (`--profile {auto, write, read, balanced}`):**
  - *Stage A (Hard side-effect guardrails -> `-infinity` if breached):*
    - **Memory budget:** Reject if storage daemon RSS exceeds `max_rss_mb`, if
      static worst-case memory across open buckets (`open_datastores *
      (memtables + block_cache_mb)`) exceeds `node_memory_budget_mb`, or if
      co-located `search_index_jvm` GC spikes.
    - **CPU budget:** Reject if storage daemon CPU utilization exceeds
      `max_cpu_pct`, preventing CPU starvation of co-located services.
    - **Cross-path P99 latency ceiling:** Reject if `read_latency_p99_ms` or
      `write_latency_p99_ms` regresses past `max_p99_regression_ratio` (default
      `1.25x` baseline), so optimizing writes cannot wreck reads and vice versa.
  - *Stage B (Baseline-normalized workload & resource score):*
    For runs passing Stage A, compute a dimensionless score normalized against
    the baseline mean (`_0`):
    ```text
    Score(c) = w_w   * (WriteTput(c) / WriteTput_0)
             + w_r   * (ReadTput(c)  / ReadTput_0)
             - w_lat * (P99Lat(c)    / P99Lat_0)
             - w_mem * max(0, RSS(c) - RSS_0) / MemBudget
             - w_cpu * max(0, CPU(c) - CPU_0) / CPUBudget
    ```
    - `auto` derives `(w_w, w_r)` directly from the `.trace` `read_write_ratio`.
    - `write`, `read`, and `balanced` modes target dedicated Write-Optimized,
      Read-Optimized, or Balanced RMW flag sets while `w_mem` and `w_cpu`
      penalize configs that burn disproportionate RAM or CPU for minor gains.
  - *Baseline noise gate:* Run the unmodified baseline configuration `N` times
    (default `3`) before Turn 1 to establish `mean` and sample `stdev`. Accept
    a candidate only when `(Score(c) - best_score) > noise_k * stdev` (default
    `noise_k = 2.0`).

- **Deterministic safety and automatic rollback:**
  - Validate every proposed configuration in code before touching the cluster
    against an allowlist of tunable parameters, approved discrete value sets,
    and a hard blacklist of unsafe structural options.
  - Verify after every rolling restart that the storage daemon is healthy on
    all nodes and that each node's active runtime flags match the target
    configuration before starting the workload.
  - Restore the cluster automatically to the best verified configuration on
    exit whenever a session ends on a rejected trial or aborts mid-run.

- **Observability via Langfuse & local JSONL audit log:**
  - Stream `LangGraph` node spans, prompts, tool calls, token usage, and
    per-turn custom numeric scores (`composite_score`, `write_throughput`,
    `read_latency_p99_ms`, `rss_mb`, `cpu_pct`, `reasoning_eval`) to
    **Langfuse** (with client-side masking of internal identifiers when needed).
  - Emit uniform local JSON Lines (`JSONL`) events (`trace_ingested`,
    `baseline_run`, `baseline_scored`, `turn_completed`, `loop_stopped`) to a
    self-describing file under `artifacts/runs/`
    (`<YYYYMMDD-HHMMSS>_<mock|cluster>_profile-<p>_<llm|no-llm>.jsonl`) for
    offline reproducibility and reporting.

### 3.2 P1: Next-Iteration Requirements (Fidelity & Deep Diagnostics)

- **Compaction-debt & steady-state accounting (`OPTIMIZATIONS.md`):**
  - Prevent "deferred compaction" false positives where larger buffers or
    higher L0 triggers inflate short-window throughput simply by postponing
    compaction I/O past the benchmark window.
  - Parse periodic RocksDB `LOG` statistics dumps (`stats_dump_period_sec=300`)
    to measure pending compaction bytes, L0 file backlogs, `WRITE_STALL`
    duration, write amplification, tiny L0 flushes from explicit commits, and
    contention on the shared process-wide flush/compaction thread pool.

- **Iterator-scan trace fidelity (`OPTIMIZATIONS.md`):**
  - Extend trace capture via a custom `TraceWriter` wrapper to record
    sequential iterator step counts and scan read options omitted by built-in
    RocksDB query tracing.

- **Fast offline pre-screening (`OPTIMIZATIONS.md`):**
  - Add a standalone C++ RocksDB trace replayer using hard-linked database
    checkpoints per trial to screen candidates rapidly prior to live cluster
    validation.

- **Human review UI & domain knowledge tuning (`OPTIMIZATIONS.md`):**
  - Provide a human-readable run comparison reporter across JSONL + Langfuse
    traces and iteratively refine `configs/domain_knowledge.md` from run data.

- **Correlated multi-knob moves & mixed loads (`OPTIMIZATIONS.md`):**
  - Support stepping coupled RocksDB parameters together and benchmarking
    concurrent RMW, point-lookup, and prefix-scan workloads.

### 3.3 P2: Future / Out-of-Scope Engine Changes

- **Runtime option updates without restart (`OPTIMIZATIONS.md`):**
  Expose an admin endpoint in the storage service to apply mutable options live.

- **Storage engine & RMW redesign (`OPTIMIZATIONS.md`):** Shared
  node-wide block cache (for hot/idle bucket pooling), key-separator shortening
  in the custom comparator, batched `MultiGet`, and breaking synchronous RMW
  via native RocksDB merge operands or versioned keys.

---

## 4. System Overview & Architecture

To make both static module boundaries and runtime execution order easy to
follow, the C4 container view below shows **what the containers are** (mapped
directly to source files), the sequence diagram shows **how one tuning session
executes end-to-end over time**, and the repository tree lists the **module
layout**.

### 4.1 C4 Container View (Static Boundaries & File Ownership)

```mermaid
flowchart LR
    subgraph Inputs["Inputs"]
        Traces[("Captured .trace Files")]
        Configs["Search Space & Domain Card<br/>(configs/*.json, *.md)"]
    end

    subgraph AutoTuner["Auto-Tuner Agent (optimizer_agent/)"]
        direction TB
        Prep["1. Trace & Guardrails<br/>(rocksdb_trace_profiler, search_space)"]
        Orch["2. Multi-Turn Loop & Scoring<br/>(orchestrator.py, scoring.py)"]
        Brain["3. Reasoner & Tool Registry<br/>(reasoner.py, agent_tools.py)"]
        Bench["4. Single-Trial Runner<br/>(benchmark_runner.py, ssh_runner.py)"]

        Prep --> Orch
        Orch <--> Brain
        Orch --> Bench
    end

    subgraph External["External Systems"]
        LLM["LLM Service<br/>(OpenAI / Cursor SDK)"]
        Cluster["4-Node Storage Cluster<br/>(ConfigAPI, metadata store, metrics)"]
        Obs["Telemetry & Audit<br/>(Langfuse + artifacts/runs/*.jsonl)"]
    end

    Traces --> Prep
    Configs --> Prep
    Brain <--> LLM
    Bench <--> Cluster
    Orch --> Obs
```

### 4.2 End-to-End Execution Flow (Sequence Across Files)

```mermaid
sequenceDiagram
    autonumber
    participant CLI as cli.py
    participant Orch as orchestrator.py<br/>(Multi-Turn Loop)
    participant Guard as rocksdb_trace_profiler.py &<br/>search_space.py
    participant Brain as reasoner.py &<br/>agent_tools.py / llm_client.py
    participant WB as benchmark_runner.py<br/>(Single-Trial Runner)
    participant Score as scoring.py &<br/>run_logger.py

    CLI->>Orch: Start run (--profile, --budget, --noise-k)
    Orch->>WB: preflight() (check disk, clear trace flag)
    Orch->>Guard: profile_trace() -> workload summary
    Orch->>Score: Emit trace_ingested (JSONL + Langfuse)

    loop Baseline Calibration (1 .. baseline_runs)
        Orch->>WB: run(defaults)
        WB-->>Orch: RunResult(throughput, p99_lat, rss, cpu)
        Orch->>Score: Record baseline_run
    end
    Orch->>Score: Compute Baseline mean & stdev (baseline_scored)

    loop Optimization Turn (1 .. budget, while patience left)
        Orch->>Brain: propose(best_config, workload, history)
        opt Read-only inspection
            Brain->>WB: check_cluster_health / inspect_rocksdb_stats
            WB-->>Brain: Live node & RocksDB diagnostics
        end
        Brain-->>Orch: Proposal(config, rationale)
        Orch->>Guard: validate(config) (allowlist & blacklist)
        Orch->>WB: run(config) (apply -> /flagz -> settle -> bench -> scrape)
        WB-->>Orch: RunResult(settled, metrics, notes)
        Orch->>Score: Stage A guardrails + Stage B profile score

        alt Passes Stage A AND Score > best + k * stdev
            Score-->>Orch: KEEP (update best_config, reset patience)
        else Breaches guardrail OR gain <= k * stdev
            Score-->>Orch: REVERT (increment patience counter)
        end
        Orch->>Score: Log turn_completed + Langfuse turn scores
    end

    Orch->>WB: restore(best_config) if active != best_config
    Orch->>Score: Emit loop_stopped summary & return AgentReport
```

### 4.3 Repository & Module Structure

Each file in `optimizer_agent/` owns a single, non-overlapping responsibility:

```text
auto-tuner/
├── DESIGN.md                         # Canonical architecture & design spec
├── OPTIMIZATIONS.md                  # Post-P0 backlog organized by module
├── configs/
│   ├── search_space.json   # Audited RocksDB tunables & blacklist
│   └── domain_knowledge.md           # Compact metadata-store/RocksDB prompt card
├── docs/
│   ├── existing-baseline-parameters.md
│   ├── rocksdb-patches.md
│   ├── cluster-deployment-guide.md
│   └── metadata_store-access-patterns.md
├── optimizer_agent/
│   ├── cli.py                    # CLI arg parsing, .env loading & wiring
│   ├── orchestrator.py           # Multi-turn LangGraph loop & rollback
│   ├── benchmark_runner.py       # Single-trial runner (Mock / Cluster)
│   ├── rocksdb_trace_profiler.py # Binary RocksDB .trace query profiler
│   ├── search_space.py           # Knob schema & allowlist/blacklist checks
│   ├── scoring.py                # Stage A guardrails & Stage B profile score
│   ├── run_logger.py             # Langfuse callbacks, masking & JSONL logger
│   ├── llm_client.py             # Transport-only LLM client (OpenAI/Cursor)
│   ├── agent_tools.py            # Tool schemas (4 read-only + 2 actions)
│   ├── reasoner.py               # Prompt builder (trace + card) & judge
│   ├── ssh_runner.py             # Multiplexed SSH runner for cluster nodes
│   └── strategies/
│       ├── base.py               # Strategy ABC, Proposal, and Trial types
│       └── hill_climbing.py      # Single-knob neighbor generator
└── tests/                        # Deterministic unit tests (mock & fake SSH)
```

Key file boundaries:

- **`orchestrator.py` vs. `benchmark_runner.py`:**
  `orchestrator.py` owns the **outer multi-turn `LangGraph` loop** (`1..N`
  turns: baseline calibration, candidate proposal, Stage A/B noise gating,
  `best_config` / `patience` tracking, and mandatory `restore_best` teardown).
  It never SSHes into cluster nodes directly; instead, it calls
  `benchmark_runner.py` (`MockBenchmarkRunner` or `ClusterBenchmarkRunner`) once
  per turn to execute **one benchmark trial for a single configuration** and
  return measured `RunResult` metrics.

- **`llm_client.py` vs. `agent_tools.py` vs. `reasoner.py`:**
  `llm_client.py` handles model API transport only (HTTP or SDK calls and
  response parsing) with zero RocksDB knowledge. `agent_tools.py` defines
  callable tool schemas and binds them to `BenchmarkRunner` and `SearchSpace`.
  `reasoner.py` assembles the RocksDB prompt (combining `domain_knowledge.md`,
  trace summary, baseline stats, and trial history), invokes `llm_client.py`
  with `agent_tools.py`, and falls back to `Strategy` when `--no-llm` is set or
  a model call fails.

- **`benchmark_runner.py` vs. `ssh_runner.py`:**
  `ssh_runner.py` handles low-level SSH multiplexing and command framing.
  `benchmark_runner.py` implements the 6-step single-trial lifecycle
  (`preflight`, `apply_and_verify`, `wait_for_settle`, `run_workload`,
  `collect_diagnostics`, `restore`) atop `ssh_runner.py`.

- **`orchestrator.py` vs. `run_logger.py`:**
  `run_logger.py` handles emitting timestamped local JSONL events and
  forwarding spans/scores to Langfuse so `orchestrator.py` stays focused on
  state transitions.

---

## 5. Component Design (Google Cloud 6-Pillar Agent Architecture)

Each architectural pillar maps to a focused module in `optimizer_agent/` and a
matching section in `OPTIMIZATIONS.md`.

### 5.1 Context & RocksDB Trace Profiling (`rocksdb_trace_profiler.py`)
- **Responsibility:** Distill multi-gigabyte binary RocksDB query traces and
  service-specific storage mechanics into compact context for LLM reasoning.
- **How it works:**
  - `rocksdb_trace_profiler.py` streams binary RocksDB `.trace` records
    incrementally, decodes write batches into puts, deletes, merges, and range
    deletes, and maintains a bounded hash set of observed keys to classify point
    reads into unseen-key lookups (sensitive to Bloom filters), repeat reads,
    and Read-Modify-Write pairs (a read followed by a write to the same key).
  - `configs/domain_knowledge.md` supplies concise, verified facts about
    the metadata store's RocksDB setup so the model does not assume stock defaults.

### 5.2 Deterministic Guardrails (`optimizer_agent/search_space.py`, `configs/`)
- **Responsibility:** Enforce strict parameter safety boundaries in Python
  before any configuration is sent to the cluster.
- **How it works:**
  - Loads `configs/search_space.json`, defining 8 audited RocksDB
    service flags (memtable size and count, L0 compaction trigger, L1 target
    file size and byte base, max background jobs, block cache size, and Bloom
    filter bits per key), each with an ordered tuple of allowed values and its
    audited baseline default.
  - Enforces a hard blacklist of structural or durability-critical options
    (`compaction_style`, `comparator`, `merge_operator`,
    `rocksdb_use_wal`, `store_num_disks_to_reserve`) whose
    modification could corrupt data or prevent database open.

### 5.3 Reasoning, Tools & LLM Client (`reasoner`, `agent_tools`, `llm_client`)
- **Responsibility:** Choose the highest-value next single-parameter move for
  the active `--profile` (`auto`, `write`, `read`, or `balanced`) using trace
  shape, domain rules, baseline noise bounds, and live/historical diagnostics.
- **Tool registry (`optimizer_agent/agent_tools.py`):**
  - *Read-only diagnostic tools:*
    - `get_workload_profile()`: returns the summarized `.trace` profile.
    - `check_cluster_health()`: returns node disk headroom and replica counts.
    - `inspect_rocksdb_stats(node_ip?)`: returns live RocksDB latency, flush,
      open datastore count, daemon RSS MB, CPU %, and disk utilization.
    - `get_tuning_state()`: returns active profile weights, current best
      config/score, noise threshold, remaining budget/patience, and prior trial
      outcomes.
  - *Guarded action tools:*
    - `run_experiment(config, rationale, workload_mode?)`: validates `config`
      against the search space, runs one complete experiment cycle, evaluates
      Stage A and Stage B scoring, and records keep/revert state.
    - `restore_best_config()`: restores the cluster to the best verified
      configuration.

### 5.4 Single-Trial Benchmark Runner (`benchmark_runner.py`, `ssh_runner.py`)
- **Responsibility:** Encapsulate cluster flag updates, rolling restarts,
  stabilization checks, benchmark execution, and telemetry collection for a
  single configuration behind `BenchmarkRunner` (`MockBenchmarkRunner` for
  `--mock` local runs; `ClusterBenchmarkRunner` for the live 4-node cluster).
- **Lifecycle sub-steps on `BenchmarkRunner`:**
  1. `preflight()`: checks free disk space on each node's log partition, clears
     any active RocksDB trace-output flag so restarts do not write trace files,
     stops leftover benchmark units, and checks shard replica counts.

  2. `apply_and_verify(config)`: pushes updated flags through ConfigAPI (the
     cluster configuration service), restarts `storage_daemon` (the storage
     daemon) one node at a time, and fails immediately if any daemon fails to
     start. Queries each node's `/flagz` HTTP endpoint (active runtime flags)
     to confirm every target flag matches `config`.

  3. `wait_for_settle()`: polls each node's `/varz` status endpoint until all
     shard replicas report writable (`read_only: 0`), then waits the
     stabilization window for post-restart compactions to subside, returning
     settled status and any timeout reason.

  4. `run_workload(run_id, workload_mode)`: launches the benchmark workload as
     a transient `systemd` service and polls `systemctl is-active` every 10
     seconds. If the process exits early, captures the tail of the benchmark
     log and aborts immediately instead of waiting out the full duration.

  5. `collect_diagnostics(node_ip?)`: scrapes metrics `/metrics` write and
     read counters/histograms (`add_documents_op`, `get_documents_op`,
     `semaphore_wait_time`, `num_open_datastores`), `/varz` RocksDB write/read
     and flush stats, daemon RSS MB and CPU % (`pidstat` / `/proc`),
     `search_index_jvm` GC health, and disk `iostat` utilization.

  6. `restore(config)`: re-applies and verifies `config` (in-memory on
     `MockBenchmarkRunner`) to guarantee clean cluster restoration on exit.

  7. `run(config, run_id, workload_mode)`: orchestrates the full atomic trial
     (`apply_and_verify -> wait_for_settle -> before scrape -> run_workload ->
     after scrape -> delta`), returning `RunResult` with `settled`, measured
     `metrics`, and human-readable diagnostic `notes`.

### 5.5 Two-Stage Evaluation & Noise-Floor Gate (`optimizer_agent/scoring.py`)
- **Responsibility:** Enforce hard resource/SLO guardrails, score candidate
  runs across write, read, latency, memory, and CPU dimensions, and prevent
  run-to-run variance from corrupting `best_config`.
- **Stage A (Feasibility Guardrails -> `-infinity` on breach):**
  1. *Memory cap:* Rejects if `store_rss_mb > max_rss_mb` or if static
     worst-case shard memory `open_datastores * (memtables + block_cache_mb) >
     node_memory_budget_mb`.
  2. *CPU cap:* Rejects if `store_cpu_pct > max_cpu_pct`.
  3. *Opposite-path P99 ceiling:* Rejects if `read_latency_p99_ms` or
     `write_latency_p99_ms` exceeds `max_p99_regression_ratio * baseline_p99`.
- **Stage B (Normalized Profile Score & Noise Gate):**
  - Evaluates feasible candidates with the baseline-normalized objective for
    `--profile {auto, write, read, balanced}` and accepts only when
    `(Score(c) - best_score) > noise_k * baseline.stdev`.
- **Comparative & qualitative evaluation:**
  - *Comparative benchmark:* Compares **(1) Audited Baseline Defaults**,
    **(2) Unguided Hill Climbing (`--no-llm`)**, and **(3) Auto-Tuner ReAct Agent**
    under identical budgets across throughput, P99 latency, RSS/CPU, and
    turns-to-best.
  - *Binary LLM-as-a-judge reasoning eval (`good` / `bad`):* Evaluates each
    logged turn rationale as `good` (cites concrete trace/metric evidence,
    picks a causally valid RocksDB knob direction, and avoids repeating refuted
    moves) or `bad`, with a one-sentence critique.

### 5.6 Checkpointing, Langfuse & JSONL Audit (`orchestrator`, `run_logger`)
- **`LangGraph` state (`AutoTunerState` in `orchestrator.py`):** Checkpointed at
  every graph node boundary (`MemorySaver` / `SqliteSaver` keyed by `run_id`),
  storing workload summary, profile weights, baseline stats, `best_config`,
  `best_score`, turn counters, and full `Trial` history. Supports optional
  `interrupt_before=["run_experiment"]` human approval gates.
- **Langfuse tracing (`run_logger.py`):** Attaches Langfuse's `LangGraph`
  `CallbackHandler` (configured via `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`,
  `LANGFUSE_SECRET_KEY`, with optional client-side `mask` callback scrubbing
  internal hostnames/prefixes) and posts per-turn numeric scores (`score`,
  `write_throughput`, `read_throughput`, `p99_ms`, `rss_mb`, `cpu_pct`, and
  `reasoning_eval`). Gracefully becomes a no-op when Langfuse keys are unset.
- **Local JSONL event log (`artifacts/runs/*.jsonl`):** Appends one
  self-contained JSON event at each milestone (`trace_ingested`,
  `baseline_run`, `baseline_scored`, `turn_completed`, `loop_stopped`) using
  the self-describing filename format
  `<YYYYMMDD-HHMMSS>_<mock|cluster>_profile-<p>_<llm|no-llm>.jsonl`.

---

## 6. Key Trade-Offs & Alternatives Considered

1. **Bundled `run_experiment` Action + Read-Only Tools (Chosen) vs. Unbundled
   Mutation Tools:**
   - *Alternative:* Expose flag updates, node restarts, settle waits, and
     benchmark launches as separate LLM-callable mutation tools.
   - *Trade-off:* Separate mutation tools allow mid-trial improvisation, **but**
     multiply LLM round-trips per trial and open failure paths where a model
     skips flag verification, skips settling, or leaves nodes half-restarted.
   - *Decision:* Factor the 6 lifecycle operations as independent Python
     methods on `BenchmarkRunner`, expose read-only inspection tools freely, and
     bundle the mutating sequence behind one atomic `run_experiment` tool in
     `P0` (documenting the unbundling path in `benchmark_runner.py` and
     `agent_tools.py`).

2. **Single-Agent ReAct + Fallback (Chosen) vs. Black-Box or Multi-Agent:**
   - *Alternative A (Pure black-box search: random, grid, Bayesian, or unguided
     hill climbing):* Needs no LLM, **but** treats parameter names as opaque
     symbols, testing read-only Bloom bits on pure-write workloads or needing
     dozens of warm-up trials before surrogate models converge.
   - *Alternative B (Multi-agent coordinator + specialist swarm):* Splits trace
     analysis, RocksDB diagnosis, and cluster operations across multiple
     agents, **but** adds token overhead, latency, and handoff failure modes to
     a sequential one-experiment-at-a-time hardware loop.
   - *Decision:* Use one ReAct agent grounded in trace summaries, domain
     knowledge, and valid single-parameter moves, while keeping `--no-llm` hill
     climbing as both an automatic fallback and an experimental baseline.

3. **Live Cluster Benchmark Runner (Chosen First) vs. Offline Replayer First:**
   - *Alternative:* Build a standalone C++ RocksDB `6.4.6` trace replayer first
     and tune purely offline.
   - *Trade-off:* Offline replay runs much faster per trial, **but** auditing
     RocksDB `6.4.6`'s built-in tracer (`docs/access-patterns.md`)
     showed that it records only initial `Iterator::Seek()` calls while
     dropping sequential `Iterator::Next()` steps and scan options, and
     standalone replay omits RAM/CPU contention with co-located `search_index_jvm`.
   - *Decision:* Validate on `ClusterBenchmarkRunner` (plus
     `MockBenchmarkRunner` for fast local tests) first, and build the C++
     replayer + scan-trace extension next (`OPTIMIZATIONS.md`) as a fast
     pre-screening tier.

4. **Single-Parameter Steps (Chosen First) vs. Multi-Parameter Bundles:**
   - *Trade-off:* Coupled RocksDB options (such as memtable size and L1 byte
     limits) can interact non-linearly, **but** mutating multiple parameters in
     one turn confounds attribution when throughput, RAM, or latency shifts.
   - *Decision:* Step one parameter per turn initially for clean attribution;
     track correlated multi-parameter moves in `OPTIMIZATIONS.md`.

5. **Framework Choice: `LangGraph` + `Langfuse` (Chosen) vs. `LangChain`,
   `smolagents`, `Pydantic AI`, `CrewAI`, or Raw Loops:**
   - *Alternatives:*
     - Classic `LangChain` (`LCEL` / `AgentExecutor`): `LCEL` builds acyclic
       pipelines rather than cyclic `Reason -> Check -> Act -> Observe` loops,
       while legacy `AgentExecutor` lets the LLM control outer-loop exit
       instead of enforcing deterministic `validate_config` and `restore_best`
       rollback transitions in Python.
     - `smolagents` (`CodeAgent` / `ToolCallingAgent`): `CodeAgent` executes
       LLM-generated Python snippets at runtime, creating an unacceptable
       blast radius inside a process holding cluster SSH credentials (risking
       bypassed `SearchSpace` checks or skipped `/flagz` / settle gates), and
       lacks built-in node checkpointing across 5-hour cluster runs.
     - `Pydantic AI`: Clean typed single-turn outputs, but lacks native cyclic
       state-graph checkpointing, `interrupt_before` human-approval gates, and
       shared graph execution across `--no-llm` and LLM modes.
     - `CrewAI` / `AutoGen`: Designed around multi-persona dialogue; because
       only one RocksDB configuration can run on the physical cluster at once,
       multi-agent handoffs add token overhead and drift with zero parallelism.
     - Hand-rolled `while` loop: Minimal dependencies, but requires custom
       plumbing for state checkpointing, `interrupt_before` pauses, Mermaid
       graph inspection, and callback-based span tracing.
   - *Decision:* Use `LangGraph` (`StateGraph`) paired with open-source,
     self-hostable `Langfuse` (with client-side identifier masking and per-turn
     numeric `score()` attachment) while keeping node bodies compatible with
     OpenAI HTTP, `cursor-sdk`, and `--no-llm` execution.

---

## 7. Cross-Cutting Concerns

### 7.1 Security, Credentials & Governance
- **Secrets isolation:** API keys and cluster SSH credentials
  (`OPENAI_API_KEY`, `CURSOR_API_KEY`, `LANGFUSE_PUBLIC_KEY`,
  `LANGFUSE_SECRET_KEY`, `CLUSTER_SSH_PASSWORD`) reside exclusively in
  environment variables or git-ignored `.env` (`chmod 600`), never in code,
  prompts, or `artifacts/runs/*.jsonl`.
- **Client-side telemetry masking:** When exporting traces to an external
  Langfuse host, `run_logger.py` applies a `mask` function that scrubs internal
  IPs, hostnames, paths, and proprietary flag prefixes before serialization.
- **Defense-in-depth validation:** Parameter allowlist, range, and blacklist
  checks execute in deterministic Python code before any SSH or ConfigAPI command.

### 7.2 Observability & Gap-Detection Metrics
Every run records structured per-turn and run-summary metrics in both
**Langfuse** and `artifacts/runs/*.jsonl` to pinpoint `P0` limitations that
justify `P1` / `P2` upgrades:

1. **Reasoning & Hypothesis Quality Metrics** *(guides `P1` domain card,
   bottleneck classifier & multi-knob moves)*:
   - `proposal_hit_rate` (`kept_turns / total_turns`): share of proposed moves
     clearing Stage A + noise gate.
   - `turns_to_best`: turn index reaching the final best score (sample
     efficiency vs. `--no-llm` hill climbing).
   - `directional_prediction_accuracy`: how often throughput/latency moved in
     the direction predicted by the model's rationale (exposing coupled-knob
     regressions that motivate `P1` multi-knob moves).
   - `diagnostic_tool_calls_per_turn` & `reasoning_pass_rate` (`good` / total
     judged turns): tracks live diagnostic usage and binary LLM-judge pass rate.
   - `llm_fallback_rate` & `llm_latency_ms`: isolates API/parse errors from
     RocksDB hypothesis misses.

2. **Resource Side-Effect & Compaction-Blindness Metrics** *(guides `P1` `LOG`
   compaction parser & `MuxTraceWriter`)*:
   - `guardrail_rejection_breakdown` (`rss_cap`, `cpu_cap`, `p99_latency_cap`):
     counts how often candidate throughput wins were rejected due to memory,
     CPU, or opposite-path P99 regressions.
   - `baseline_cv_pct` (`100 * stdev / mean`) & `noise_blocked_positive_turns`:
     separates noisy cluster windows from poor knob choices.
   - `trace_unmodeled_seek_ratio` (`seeks / max(1, gets + write_ops)`): flags
     workloads with heavy iterator activity where stock tracing omits `Next()`.

3. **Execution Lifecycle & Turnaround Metrics** *(quantifies ROI of `P1` C++
   replayer & `P2` live `SetOptions`)*:
   - `phase_time_sec` (`apply_restart_sec`, `settle_sec`, `workload_sec`,
     `scrape_sec`, `reason_sec`): wall-clock breakdown per turn showing time
     spent in restarts and settling versus benchmark execution.
   - `unsettled_turn_rate` & `early_exit_count`: tracks cluster instability and
     early benchmark exits.

### 7.3 Operational Risks & Mitigations

- **Structural RocksDB corruption or data-loss options:**
  Modifying key comparators, compaction styles, merge operators, write-ahead
  log (WAL) durability, or disk reservation flags can leave databases
  unopenable.
  - *Mitigation:* Hardcoded in the `forbidden` blacklist and rejected in Python
    prior to every trial.

- **Log-partition overhead & disk usage from active trace capture:**
  Each open bucket replica writes its own trace file up to the configured
  per-file size cap (`metadata_store_rocksdb_trace_max_file_size_mb`). Leaving the
  trace-output directory flag enabled across repeated tuning benchmarks adds
  write overhead and accumulates trace files per replica onto the log
  partition.
  - *Mitigation:* `preflight()` and `apply_and_verify()` clear the trace-output
    directory flag and verify free log-disk space before running.

- **Memory or CPU starvation of co-located search server:**
  Increasing per-bucket memtable or block-cache sizes multiplies memory across
  all open datastores on a node, while aggressive compaction threads can spike
  CPU.
  - *Mitigation:* Enforced as hard Stage A feasibility caps (`max_rss_mb`,
    `node_memory_budget_mb`, `max_cpu_pct`) and penalized in Stage B scoring.

- **Deferred compaction debt masking regressions:**
  Short benchmark windows can reward configurations that postpone compactions
  and accumulate L0 backlog.
  - *Mitigation:* Enforce post-restart stabilization waits plus opposite-path
    P99 guardrails in `P0`, and parse RocksDB `LOG` pending-compaction and
    stall stats in `P1`.

- **Cluster left on a regressed configuration:**
  An interrupted session or rejected final turn could leave suboptimal flags
  active on the cluster.
  - *Mitigation:* Mandatory `restore_best` teardown re-applies and verifies
    `best_config` before exit; manual recovery steps are documented in
    `docs/cluster-deployment-guide.md`.

### 7.4 Code Quality & Google Python Style Guide
All Python modules under `optimizer_agent/` and `tests/` follow the **Google
Python Style Guide**:
- **Formatting:** 4-space indentation and an **80-character** line limit.
- **Imports:** Top-level module/package imports (`from optimizer_agent import
  scoring` rather than symbol-level imports, except `from __future__ import
  annotations` and guarded optional SDK imports).
- **Docstrings & Types:** Full type annotations on public signatures and
  Google-style docstrings (`Args:`, `Returns:`, `Raises:`) on public classes,
  functions, and methods.
- **Logging:** Standard `logging` module for operational progress (reserving
  `print()` in CLI entry points strictly for requested user/JSON output).
- **Automated Gate:** Enforced via `[tool.ruff]` in `pyproject.toml`
  (`convention = "google"`, `line-length = 80`) alongside `pytest`.

---

## 8. Per-File Implementation Scope

- **`configs/domain_knowledge.md`:** Concise, verified metadata store + RocksDB
  `6.4.6` architecture rules injected into the reasoning prompt.
- **`optimizer_agent/rocksdb_trace_profiler.py`:** Incremental binary RocksDB
  `.trace` reader and `WorkloadProfile` / `summarize_trace_path` aggregator.
- **`optimizer_agent/scoring.py`:** `RunResult`, two-stage `Objective` (Stage A
  RAM/CPU/P99 guardrails + Stage B normalized `--profile` score), and
  `Baseline`.
- **`optimizer_agent/strategies/base.py`:** `Proposal`, `Trial` (carrying
  `metrics` and `notes`), and `Strategy` interface.
- **`optimizer_agent/benchmark_runner.py` & `ssh_runner.py`:** Single-trial
  `MockBenchmarkRunner` (`--mock`), `ClusterBenchmarkRunner` (`preflight`,
  `apply_and_verify`, `wait_for_settle`, `run_workload`, `collect_diagnostics`,
  `restore`), and multiplexed SSH execution.
- **`optimizer_agent/run_logger.py`:** Langfuse `CallbackHandler` + client-side
  identifier masking + custom turn `score()` logging + self-describing
  timestamped local JSONL writer.
- **`optimizer_agent/llm_client.py`:** Domain-agnostic `ChatClient` supporting
  tool calls and structured JSON across OpenAI HTTP and `cursor-sdk`.
- **`optimizer_agent/agent_tools.py`:** Schemas and handlers for the 4
  read-only diagnostic tools plus guarded `run_experiment` and
  `restore_best_config`.
- **`optimizer_agent/reasoner.py`:** Prompt assembly (`domain_knowledge.md` +
  trace summary + baseline + history), tool loop, `--no-llm` fallback, and
  binary `judge_rationale` evaluator.
- **`optimizer_agent/orchestrator.py`:** Checkpointed `LangGraph` `StateGraph`
  (`AutoTunerState`), observability summary rollup, and `restore_best` teardown.
- **`optimizer_agent/cli.py`:** CLI flags (`--mock`, `--node-ip`, `--profile`,
  `--trace`, `--no-llm`, etc.), `.env` loader, and final report output.
- **`pyproject.toml` & `tests/`:** `langgraph`, `langfuse`, and `ruff`
  configuration plus deterministic unit tests for every module above.

---

## 9. Final Submission Readiness Checklist (Due Dec 10, 2026 - 11:59 PM IST)

- [ ] **Company-Info Redaction & Sanitization Gate (All External Artifacts):**
  - Strip company names, internal service codenames (`metadata store`, `ConfigAPI`,
    `backup_service` -> *"distributed document metadata store"* / *"cluster config
    plane"*), internal source paths, ticket IDs, node IPs/hostnames, and
    internal flag prefixes (present standard RocksDB option names such as
    `write_buffer_size`, `level0_file_num_compaction_trigger`,
    `block_cache_size`, `bloom_bits_per_key`) across the exported Design
    Summary, Documentation, Langfuse screenshots, and Demo Video.
  - Omit internal operational docs (`docs/cluster-deployment-guide.md`,
    `docs/access-patterns.md`, `docs/rocksdb-patches.md`, raw node
    logs, `.env`) from any external package while keeping the full **Auto-Tuner**
    architecture, trace profiler design, guardrails, and benchmark metrics.

- [ ] **1-2 Page Distilled Design Summary (Company-Agnostic):** Export a clean
  1-2 page summary from `DESIGN.md` covering the Problem Statement, Mermaid C4
  + Sequence Architecture, Two-Stage Quantitative + Binary `good`/`bad`
  LLM-Judge Evaluation, and `LangGraph` + `Langfuse` Justification.

- [ ] **Working Data Surface & Ingestion Pipeline:** Binary `.trace` ingestion
  producing `trace_ingested` workload summaries + live cluster diagnostic
  queries.

- [ ] **Working Core `LangGraph` + `Langfuse` ReAct Flow:** Checkpointed
  `StateGraph` with read-only diagnostic tools, guarded `run_experiment`,
  parameter validation, two-stage scoring, and `best_config` restoration.

- [ ] **Comparative Evaluation (Real Non-Fabricated Runs):** Compare
  **(a) Audited Baseline** vs. **(b) Unguided Hill Climbing (`--no-llm`)** vs.
  **(c) Auto-Tuner ReAct Agent**, reporting Stage B score, write/read throughput,
  P99 latency, RSS/CPU side effects, turns-to-best, and binary `good`/`bad`
  reasoning pass rate.

- [ ] **Failure Analysis Section in `README.md`:** Document attempted
  approaches, what failed, and how the design pivoted in self-contained prose:
  - *Offline trace replay missed range-scan I/O:* We initially considered
    tuning purely offline by replaying captured RocksDB `.trace` files.
    Auditing RocksDB's tracer showed it logs only initial `Iterator::Seek()`
    calls and drops subsequent `Iterator::Next()` steps and scan options.
    *Pivot:* Use `.trace` files to extract workload profiles for LLM reasoning
    while measuring candidate configs against the live storage service.
  - *Toolchain shared-library mismatch during binary deployment:* Deploying a
    trace-enabled binary built from the tip development branch failed to start
    on cluster nodes because its C++ toolchain linked against newer system
    libraries absent on the cluster OS image. *Pivot:* Build instrumentation on
    the cluster's matching release branch and verify dynamic library links
    across all nodes prior to rollout.
  - *Leftover trace flag adding I/O and log-disk growth:* When query tracing is
    enabled, each open bucket replica writes its own trace file up to the
    configured per-file cap (`metadata_store_rocksdb_trace_max_file_size_mb`).
    Leaving the trace directory flag set during tuning benchmarks adds write
    overhead and accumulates trace files across restarts. *Pivot:* Have
    `preflight()` automatically clear the trace-output flag and check free log
    disk space before starting optimization runs.
  - *Fixed-duration waits hiding early benchmark failures:* Sleeping for the
    full benchmark window wasted entire trials whenever the benchmark process
    exited early on an error. *Pivot:* Poll service liveness every 10 seconds
    and capture the benchmark log tail immediately on early exit.
  - *Cluster throughput jitter causing false-positive keeps:* Natural
    run-to-run variance on a multi-node cluster caused single-run comparisons
    to accept noisy, non-improving configs. *Pivot:* Measure multiple baseline
    runs first and require candidate gains to exceed `2 * stdev`.

- [ ] **Documentation Length Check (<= 4-5 Pages Total):** Keep final
  submission docs within the 4-5 page cap (corporate repo waiver noted).

- [ ] **3-Minute Demo Video (Mandatory):** Record a concise 3-minute
  walkthrough demonstrating `.trace` workload profiling, the checkpointed
  `LangGraph` ReAct loop + Langfuse traces, comparative evaluation metrics, and
  failure pivots.

- [ ] **Interactive User Interface (Optional):** Provide an interactive UI
  (such as the companion Canvas dashboard and Langfuse trace explorer) to
  inspect trace workload summaries, turn-by-turn score trajectories, and
  kept/reverted configuration decisions.

---

## 10. References

- [Design Docs at Google - Malte Ubl][ref-google-dd] &
  [Things I Learned at Google: Design Docs - Ryan Madden][ref-madden-dd]
- [Choose a design pattern for your agentic AI system][ref-gcp-patterns]
- [Choose architecture components for agentic AI][ref-gcp-components]
- [Building Effective AI Agents - Anthropic][ref-anthropic-agents]

[ref-google-dd]: https://www.industrialempathy.com/posts/design-docs-at-google/
[ref-madden-dd]: https://ryanmadden.net/things-i-learned-at-google-design-docs/
[ref-gcp-patterns]: https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system
[ref-gcp-components]: https://docs.cloud.google.com/architecture/choose-agentic-ai-architecture-components
[ref-anthropic-agents]: https://www.anthropic.com/research/building-effective-agents

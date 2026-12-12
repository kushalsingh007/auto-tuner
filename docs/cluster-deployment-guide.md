# Cluster Operations & Break-Glass Reference

Operational reference for workspace paths, tracing builds, and emergency
cluster rollback. Routine experiment steps (flag updates, rolling restart,
settle polling, `systemd-run` benchmark execution, and `/metrics` scraping)
are automated in `optimizer_agent/benchmark_runner.py`
(`ClusterBenchmarkRunner`).

## Workspace & Cluster Locations

Paths and IDs below are **placeholders**. Override them with environment
variables when pointing Auto-Tuner at a real lab cluster.

| Item | Placeholder / Env |
|---|---|
| RocksDB 6.4.6 source | `/opt/auto-tuner/rocksdb-6.4.6` |
| Metadata-store source | `/opt/auto-tuner/metadata_store` |
| Build artifacts & logs | `/opt/auto-tuner/build-artifacts/`, `/opt/auto-tuner/build-logs/` |
| Lab cluster name | `lab-cluster-01` (`CLUSTER_ID`) |
| Cluster nodes | `CLUSTER_NODES` default `192.0.2.1,192.0.2.2,192.0.2.3,192.0.2.4` |
| SSH | port `2222` as `support`, `sudo` to `SERVICE_USER` (default `storage`) |
| Node binary & scripts | `SERVICE_BIN_DIR` (default `/opt/storage/bin`) |
| Node log / trace dir | `CLUSTER_LOG_DIR` (default `/var/lib/storage/data/logs`) |
| Config API | `CONFIG_API_BASE_URL`, `CONFIG_API_CERT`, `CONFIG_API_KEY` |

Credentials live only in environment variables (`CLUSTER_SSH_PASSWORD`,
`OPENAI_API_KEY`, `CURSOR_API_KEY`) or a local git-ignored `.env`.

## Useful Environment Variables

```bash
export CLUSTER_ID=0
export CLUSTER_NODES=192.0.2.1,192.0.2.2,192.0.2.3,192.0.2.4
export SERVICE_BIN_DIR=/opt/storage/bin
export SERVICE_NAME=metadata_store
export SERVICE_USER=storage
export CLUSTER_LOG_DIR=/var/lib/storage/data/logs
export CONFIG_API_BASE_URL=https://localhost:23464/config/v1/cluster
export CONFIG_API_CERT=/etc/config_api/tls/client.crt
export CONFIG_API_KEY=/etc/config_api/tls/client.key
export BENCH_BIN=/opt/storage/bin/bench_runner
export CLUSTER_SSH_PASSWORD=...   # never commit
```

## Break-Glass Cluster Cleanup & Rollback

1. **Stop active benchmark / optimizer units on the driver node:**
   ```bash
   systemctl list-units --no-pager --plain 'loadbench_*' 'autotuner_agent_*'
   sudo systemctl stop 'autotuner_agent_*' 'loadbench_*'
   sudo systemctl reset-failed 'autotuner_agent_*' 'loadbench_*'
   ```
2. **Verify free log space and clean oversized trace captures if needed:**
   ```bash
   cluster_ssh.sh "df -h \$CLUSTER_LOG_DIR; du -sh \$CLUSTER_LOG_DIR/rocksdb_traces"
   ```
3. **Reset gflags to audited baseline defaults:**
   Re-apply defaults from `configs/search_space.json` via the config API
   `/config/v1/cluster/update_gflags`, then restart `storage_daemon` one node
   at a time (`$SERVICE_BIN_DIR/storage_daemon.sh stop &&
   $SERVICE_BIN_DIR/storage_daemon.sh start`), verifying
   `http://<node-ip>:26000/flagz`.
4. **Restore the previous `storage_daemon` binary (if a binary swap was tested):**
   Copy `~/storage_daemon.prev.bak` back to `$SERVICE_BIN_DIR/storage_daemon`
   on each node and restart via `storage_daemon.sh`.

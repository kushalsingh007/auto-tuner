"""Per-run JSONL event logger and masked Langfuse telemetry reporter.

Purpose:
  Records every milestone of an Auto-Tuner optimization session in two places:
    1. A self-describing local JSON Lines file under `artifacts/runs/`:
       `<YYYYMMDD-HHMMSS>_<mock|cluster>_profile-<profile>_<llm|no-llm>.jsonl`
    2. Optional Langfuse traces and numeric per-turn scores when
       `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set, scrubbing
       private IPs and host paths client-side before upload.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_IPV4_PATTERN = re.compile(r"\b(?:10|172|192)\.(?:\d{1,3}\.){2}\d{1,3}\b")
_HOST_PATH_PATTERN = re.compile(
    r"/(?:opt|var|etc|space|home)/[A-Za-z0-9._/-]+"
)
def mask_proprietary_text(data: Any) -> Any:
    """Recursively scrubs private IPs and filesystem paths."""
    if isinstance(data, str):
        sanitized = _IPV4_PATTERN.sub("<node-ip>", data)
        return _HOST_PATH_PATTERN.sub("<redacted-path>", sanitized)
    if isinstance(data, dict):
        return {
            mask_proprietary_text(key): mask_proprietary_text(val)
            for key, val in data.items()
        }
    if isinstance(data, list):
        return [mask_proprietary_text(item) for item in data]
    if isinstance(data, tuple):
        return tuple(mask_proprietary_text(item) for item in data)
    return data


def _utc_iso_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_run_id(timestamp: datetime | None = None) -> str:
    """Returns a compact UTC run identifier (`autotuner-YYYYMMDD-HHMMSS`)."""
    now = timestamp or datetime.now(timezone.utc)
    return now.strftime("autotuner-%Y%m%d-%H%M%S")


def build_default_log_path(
    is_mock: bool,
    profile: str,
    use_llm: bool,
    runs_dir: str | Path = "artifacts/runs",
    timestamp: datetime | None = None,
) -> Path:
    """Builds a self-describing JSONL filename for a tuning session.

    Example:
      `artifacts/runs/20261210-093000_mock_profile-auto_llm.jsonl`
    """
    now = timestamp or datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%d-%H%M%S")
    env_tag = "mock" if is_mock else "cluster"
    brain_tag = "llm" if use_llm else "no-llm"
    filename = f"{stamp}_{env_tag}_profile-{profile}_{brain_tag}.jsonl"
    return Path(runs_dir) / filename


class RunLogger:
    """Writes structured JSONL events locally and reports scores to Langfuse."""

    def __init__(
        self,
        log_path: Path,
        run_id: str | None = None,
        mask_external: bool = True,
    ) -> None:
        """Initializes the JSONL file target and optional Langfuse client."""
        self.log_path = log_path
        self.run_id = run_id or generate_run_id()
        self.mask_external = mask_external
        self._langfuse: Any = None
        self._trace_id: str | None = None
        self._public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
        secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
        host = os.environ.get("LANGFUSE_HOST") or os.environ.get(
            "LANGFUSE_BASE_URL"
        )

        if self._public_key and secret_key:
            try:
                from langfuse import Langfuse

                mask_fn = mask_proprietary_text if mask_external else None
                self._langfuse = Langfuse(
                    public_key=self._public_key,
                    secret_key=secret_key,
                    host=host,
                    mask=mask_fn,
                )
                self._trace_id = Langfuse.create_trace_id(seed=self.run_id)
            except Exception as exc:  # pragma: no cover
                logger.warning("Langfuse initialization skipped: %s", exc)
                self._langfuse = None

    @property
    def langfuse_enabled(self) -> bool:
        """Returns `True` when Langfuse tracing is configured and active."""
        return self._langfuse is not None

    def langgraph_callbacks(self) -> list[Any]:
        """Returns LangGraph callback handlers when Langfuse is active."""
        if not self._langfuse or not self._trace_id or not self._public_key:
            return []
        try:
            from langfuse.langchain import CallbackHandler

            return [
                CallbackHandler(
                    public_key=self._public_key,
                    trace_context={"trace_id": self._trace_id},
                )
            ]
        except Exception as exc:  # pragma: no cover
            logger.warning("Langfuse CallbackHandler unavailable: %s", exc)
            return []

    def emit(self, event: str, turn: int, data: dict[str, Any]) -> None:
        """Appends one JSONL event line immediately to `self.log_path`."""
        envelope = {
            "event": event,
            "run_id": self.run_id,
            "turn": turn,
            "ts": _utc_iso_timestamp(),
            "data": data,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(envelope, default=str) + "\n")

    def record_turn_scores(
        self,
        turn: int,
        score: float,
        accepted: bool,
        run_metrics: dict[str, float],
        reasoning_verdict: str,
        reasoning_comment: str,
    ) -> None:
        """Uploads per-turn performance and reasoning scores to Langfuse."""
        if not self._langfuse or not self._trace_id:
            return
        safe_comment = (
            mask_proprietary_text(reasoning_comment)
            if self.mask_external
            else reasoning_comment
        )
        try:
            if score != float("-inf"):
                self._langfuse.create_score(
                    name="composite_score",
                    value=float(score),
                    trace_id=self._trace_id,
                    comment=f"turn-{turn}",
                )
            for metric_name in (
                "write_throughput",
                "read_throughput",
                "read_latency_p99_ms",
                "store_rss_mb",
                "store_cpu_pct",
            ):
                if metric_name in run_metrics:
                    self._langfuse.create_score(
                        name=metric_name,
                        value=float(run_metrics[metric_name]),
                        trace_id=self._trace_id,
                        comment=f"turn-{turn}",
                    )
            self._langfuse.create_score(
                name="accepted",
                value=1.0 if accepted else 0.0,
                trace_id=self._trace_id,
                comment=f"turn-{turn}",
            )
            self._langfuse.create_score(
                name="reasoning_good",
                value=1.0 if reasoning_verdict == "good" else 0.0,
                trace_id=self._trace_id,
                comment=str(safe_comment),
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("Langfuse score upload failed: %s", exc)

    def flush(self) -> None:
        """Flushes pending Langfuse telemetry spans prior to exit."""
        if self._langfuse is not None:
            try:
                self._langfuse.flush()
            except Exception as exc:  # pragma: no cover
                logger.warning("Langfuse flush failed: %s", exc)

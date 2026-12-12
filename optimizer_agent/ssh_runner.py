"""Multiplexed SSH command runner for executing shell scripts on cluster nodes.

Purpose:
  Provides `NodeAccess`, a thin SSH transport helper used exclusively by
  `ClusterBenchmarkRunner` (`benchmark_runner.py`) to run commands on lab
  cluster nodes.
  Streams scripts over stdin to avoid nested remote-shell quoting hazards, uses
  SSH `ControlMaster` connection sharing so repeated checks do not hit per-node
  login rate limits, and reads credentials strictly from environment variables.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

_OUTPUT_BEGIN_MARKER = "__AUTOTUNER_SSH_BEGIN__"
_OUTPUT_END_MARKER = "__AUTOTUNER_SSH_END__"


class RemoteError(RuntimeError):
    """Raised when an SSH command fails or disconnects before finishing."""


@dataclass(frozen=True)
class NodeAccess:
    """Runs shell scripts over multiplexed SSH on storage cluster nodes."""

    user: str = "support"
    port: int = 2222
    password_env: str = "CLUSTER_SSH_PASSWORD"
    service_user_env: str = "SERVICE_USER"
    default_service_user: str = "storage"
    connect_timeout: int = 10

    def run(
        self,
        ip: str,
        script: str,
        timeout: int = 600,
        as_service_user: bool = True,
    ) -> str:
        """Executes `script` on `ip` via stdin and returns stripped stdout.

        Args:
            ip: Target cluster node IP address.
            script: Bash commands to execute on the remote node.
            timeout: Maximum seconds to wait before killing the SSH subprocess.
            as_service_user: When `True`, switches from `support` to the
                configured service user via `sudo` before running `script`.

        Returns:
            Captured stdout emitted between start/end framing markers.

        Raises:
            RemoteError: If `password_env` is unset or the command fails.
        """
        password = os.environ.get(self.password_env)
        if not password:
            raise RemoteError(f"{self.password_env} is not set")

        service_user = os.environ.get(
            self.service_user_env, self.default_service_user
        )
        framed_script = (
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:"
            "/sbin:/bin:$PATH\n"
            "printf '__AUTOTUNER_SSH_%s__\\n' BEGIN\n"
            f"{script}\n"
            "printf '__AUTOTUNER_SSH_%s__\\n' END\n"
        )
        remote_cmd = (
            f"sudo -u {service_user} bash -s"
            if as_service_user
            else "bash -s"
        )

        ssh_cmd = [
            "sshpass",
            "-e",
            "ssh",
            "-T",
            "-p",
            str(self.port),
            "-o",
            "PreferredAuthentications=keyboard-interactive,password",
            "-o",
            "PubkeyAuthentication=no",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            f"ConnectTimeout={self.connect_timeout}",
            "-o",
            "ControlMaster=auto",
            "-o",
            "ControlPath=/tmp/autotuner-ssh-%r@%h:%p",
            "-o",
            "ControlPersist=15m",
            f"{self.user}@{ip}",
            remote_cmd,
        ]
        env = dict(os.environ, SSHPASS=password)
        proc = subprocess.run(
            ssh_cmd,
            input=framed_script,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = proc.stdout
        if (
            _OUTPUT_BEGIN_MARKER not in stdout
            or _OUTPUT_END_MARKER not in stdout
        ):
            stderr_tail = proc.stderr.strip()[-300:]
            raise RemoteError(
                f"{ip}: command failed (rc={proc.returncode}): {stderr_tail}"
            )
        body = stdout.split(_OUTPUT_BEGIN_MARKER, 1)[1]
        return body.split(_OUTPUT_END_MARKER, 1)[0].strip("\n")

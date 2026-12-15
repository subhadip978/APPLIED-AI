"""Run the harness inside an InstaBox VM, controlled from this machine.

The control code runs locally (your PC): it uses the InstaBox API to start
the machine, prepare a workspace, run `python -m harness <prompt>` inside
the VM, download the patch, clean up, and pause the machine. The InstaBox
API key lives only in this machine's environment (INSTABOX_API_KEY); the
LLM key is passed to the VM only as a per-command environment variable.
"""

from __future__ import annotations

import os
import re
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .config import Config


class RemoteError(Exception):
    """Setup/control failure before or around the remote run (exit code 2)."""


def _job_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(2)}"


def _check_repo_url(url: str) -> None:
    if not url or any(c.isspace() for c in url) or url.startswith("-"):
        raise RemoteError(f"invalid repo_url: {url!r}")
    if not (url.startswith("https://") or url.startswith("git@")):
        raise RemoteError("repo_url must start with https:// or git@")


def _check_ref(ref: str) -> None:
    if ref and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", ref):
        raise RemoteError(f"invalid ref: {ref!r}")


def parse_output(text: str) -> dict[str, str]:
    """Extract patch path, branch, and run_id from harness stdout."""
    patch_match = re.search(r"patch:\s+(\S+)", text)
    branch_match = re.search(r"branch:\s+(\S+)", text)
    run_match = re.search(r"harness trace ([0-9]{8}-[0-9]{6}-[0-9a-f]+)", text)
    return {
        "patch": patch_match.group(1) if patch_match else "",
        "branch": branch_match.group(1) if branch_match else "",
        "run_id": run_match.group(1) if run_match else "",
    }


def _exec_or_raise(client: Any, machine: Any, argv: list[str], **kwargs: Any) -> Any:
    result = client.machines.exec(machine, argv, **kwargs)
    if result.exit_code != 0:
        tail = "\n".join(str(result.stdout or "").strip().splitlines()[-10:])
        raise RemoteError(f"remote command failed ({argv[0]}): exit {result.exit_code}\n{tail}")
    return result


def run_remote(
    *,
    prompt: str,
    config: Config,
    config_text: str,
    machine_name: str,
    harness_dir: str,
    repo_url: str,
    ref: str,
    repo_dir: str,
    upload_config: bool,
    timeout: int,
    keep_running: bool,
    out: Callable[[str], None] = print,
) -> int:
    """Run one agent task in the VM. Returns the remote harness exit code."""
    try:
        from instabox import Client
    except ImportError as exc:
        raise RemoteError(
            "instabox-sdk not installed; run: python -m pip install instabox-sdk"
        ) from exc
    api_key = os.environ.get("INSTABOX_API_KEY", "")
    if not api_key:
        raise RemoteError(
            "INSTABOX_API_KEY not set in environment (create one in the "
            "InstaBox dashboard under API keys, then set it on this machine)"
        )
    if timeout <= 0 or timeout > 600:
        raise RemoteError("timeout must be between 1 and 600 seconds (VM exec limit)")
    if repo_url:
        _check_repo_url(repo_url)
        _check_ref(ref)

    client = Client(api_key=api_key)
    job = _job_id()
    workspace = repo_dir if not repo_url else f"/data/home/work/{job}"
    if repo_url and not workspace.startswith("/data/home/work/"):
        raise RemoteError("refusing to clone outside /data/home/work/")

    try:
        box = client.machines.ensure_running(machine_name)
    except Exception as exc:
        raise RemoteError(f"could not start machine {machine_name!r}: {exc}") from exc
    machine = getattr(box, "id", None) or machine_name
    out(f"[remote] machine {machine_name} is running")

    exit_code = 1
    try:
        if repo_url:
            out(f"[remote] cloning {repo_url} -> {workspace}")
            _exec_or_raise(
                client, machine, ["git", "clone", "--quiet", repo_url, workspace]
            )
            if ref:
                _exec_or_raise(
                    client, machine, ["git", "-C", workspace, "checkout", "--quiet", ref]
                )
        if repo_url or upload_config:
            if not config_text:
                raise RemoteError("no config.toml content to upload (pass --config)")
            out("[remote] uploading config.toml to workspace")
            _exec_or_raise(
                client,
                machine,
                ["tee", f"{workspace}/config.toml"],
                stdin=config_text,
            )

        env: dict[str, str] = {
            "PYTHONPATH": harness_dir,
            # The VM exec does not activate the venv; put it first on PATH
            # so plain `python` in check_command resolves to the venv python.
            "PATH": f"{harness_dir}/.venv/bin:/usr/local/bin:/usr/bin:/bin",
        }
        if config.api_key:
            env["HARNESS_API_KEY"] = config.api_key
        # Pass each provider's key under its own env name, so multi-provider
        # configs work inside the VM exactly as they do locally.
        for provider in config.providers:
            if provider.api_key and provider.api_key_env:
                env[provider.api_key_env] = provider.api_key
        argv = [f"{harness_dir}/.venv/bin/python", "-m", "harness", prompt]
        out(f"[remote] running agent in {workspace} (timeout {timeout}s)")
        result = client.machines.exec(machine, argv, cwd=workspace, env=env, timeout=timeout)
        stdout_text = result.stdout or ""
        exit_code = result.exit_code if result.exit_code is not None else 1
        if stdout_text.strip():
            out("\n".join(stdout_text.strip().splitlines()[-40:]))

        info = parse_output(stdout_text)
        if info["patch"]:
            try:
                try:
                    data = client.files.read_bytes(machine, info["patch"])
                except AttributeError:
                    data = client.files.read(machine, info["patch"])
                if isinstance(data, str):
                    data = data.encode("utf-8")
                local_dir = Path("runs") / "remote"
                local_dir.mkdir(parents=True, exist_ok=True)
                name = info["run_id"] or job
                local_patch = local_dir / f"{name}.patch"
                local_patch.write_bytes(data)
                out(f"[remote] patch saved: {local_patch}")
            except Exception as exc:
                out(f"[remote] warning: could not download patch: {exc}")
        if info["run_id"]:
            out(f"[remote] run_id: {info['run_id']} (trace is in the VM)")
        return exit_code
    finally:
        if repo_url:
            try:
                client.machines.exec(machine, ["rm", "-rf", workspace])
                out("[remote] workspace cleaned up")
            except Exception as exc:
                out(f"[remote] warning: workspace cleanup failed: {exc}")
        if not keep_running:
            try:
                client.machines.pause(machine)
                out("[remote] machine paused")
            except Exception as exc:
                out(f"[remote] warning: could not pause machine: {exc}")

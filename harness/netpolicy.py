"""Network isolation policy for subprocesses.

Windows has no unprivileged network namespace, and this harness does not run
elevated, so it cannot give a child an empty network stack. The policy is
therefore layered and every layer is named in the tool result so the caller is
never told "isolated" when it was not.

Layers, strongest first:

``namespace``
    POSIX with ``unshare(1)``: the command runs in a fresh network namespace
    with no interfaces. Enforced by the kernel; not bypassable from inside.

``deny-list``
    Every other host, including Windows: the command text is checked against
    network clients and package installers before it runs, and the environment
    points the common proxy variables at a closed port so HTTP libraries and
    package managers fail fast instead of hanging. This is policy, not a
    boundary. See ``KNOWN_BYPASSES`` for what still gets through.

``allowed``
    ``allow_network = true`` in the config: no policy is applied at all.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess

# A TCP port nothing listens on. Proxy-aware clients fail fast against it.
CLOSED_PROXY = "http://127.0.0.1:9"

_PROXY_VARS = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "ftp_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "FTP_PROXY",
)

# Make package managers and git fail fast rather than prompt or retry.
_OFFLINE_VARS = {
    "NO_PROXY": "",
    "no_proxy": "",
    "PIP_NO_INDEX": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "npm_config_offline": "true",
    "npm_config_audit": "false",
    "GIT_TERMINAL_PROMPT": "0",
}

# ``\b`` treats ``-`` as a boundary, so ``ssh`` would also match ``ssh-keygen``.
# The trailing lookahead keeps local tooling usable.
_NET_CLIENTS = (
    r"\b(?:curl|wget|aria2c|axel|scp|ssh(?![\w-])|sftp|ftp|tftp|telnet|"
    r"nc|ncat|netcat|socat|rsync|ping|tracert|traceroute|nslookup|dig|whois)\b"
)

NETWORK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(_NET_CLIENTS), "network client"),
    (re.compile(r"\bopenssl\s+s_client\b"), "openssl s_client"),
    (re.compile(r"/dev/(?:tcp|udp)/"), "bash /dev/tcp redirection"),
    (
        re.compile(
            r"\bgit\s+(?:clone|fetch|pull|push|ls-remote|send-pack|"
            r"submodule\s+(?:add|update)|archive\s+--remote|remote\s+update)\b"
        ),
        "git network command",
    ),
    (
        re.compile(
            r"\b(?:pip|pip3|uv\s+pip|poetry|pipx|conda|mamba)\b[^;&|]*"
            r"\b(?:install|download|sync|add|update|upgrade|publish)\b"
        ),
        "package install",
    ),
    (
        re.compile(
            r"\b(?:npm|pnpm|yarn|bun)\b[^;&|]*"
            r"\b(?:install|add|update|ci|view|info|search|publish|exec)\b"
        ),
        "package install",
    ),
    (
        re.compile(
            r"\b(?:apt|apt-get|yum|dnf|apk|brew|choco|winget|scoop)\b[^;&|]*"
            r"\b(?:install|update|upgrade|add)\b"
        ),
        "package manager",
    ),
    (re.compile(r"\bgo\s+(?:get|install|mod\s+(?:download|tidy))\b"), "go module download"),
    (
        re.compile(r"\bcargo\s+(?:add|install|fetch|update|publish|search)\b"),
        "cargo network command",
    ),
    (
        re.compile(r"\b(?:dotnet|nuget)\b[^;&|]*\b(?:restore|add|install|push)\b"),
        "nuget restore",
    ),
    (re.compile(r"\bgem\s+(?:install|fetch|push)\b"), "gem network command"),
    # Inline interpreter one-liners are common in generated commands.
    (
        re.compile(
            r"\b(?:python[0-9.]*|pypy[0-9.]*|node|deno)\b[^;&|]*"
            r"(?:urllib|urlopen|http\.client|httplib|requests|httpx|aiohttp|"
            r"socketserver|ftplib|telnetlib|smtplib|websocket|paramiko|pycurl|"
            r"XMLHttpRequest|https?\.request|require\s*\(\s*['\"](?:http|https|net|"
            r"tls|dgram|dns|axios|node-fetch)['\"]|fetch\s*\()"
        ),
        "interpreter network call",
    ),
    (
        re.compile(r"\b(?:perl|ruby)\b[^;&|]*\b(?:IO::Socket|Net::[A-Z]|TCPSocket)\b"),
        "interpreter network call",
    ),
    # Windows tooling that reaches the network without looking like a client.
    (
        re.compile(
            r"\b(?:powershell|pwsh)\b[^;&|]*"
            r"(?:Invoke-WebRequest|Invoke-RestMethod|iwr|irm|DownloadString|"
            r"DownloadFile|Net\.WebClient|WebRequest|Test-NetConnection|"
            r"New-Object\s+Net\.)"
        ),
        "powershell network cmdlet",
    ),
    (re.compile(r"\bcertutil\b[^;&|]*-urlcache\b"), "certutil download"),
    (re.compile(r"\bbitsadmin\b"), "bitsadmin transfer"),
    (re.compile(r"\b(?:wscript|cscript|mshta)\b"), "windows script host"),
]

# Rhythm: everything below still reaches the network with allow_network = false.
# It is documented rather than hidden because none of it is fixable with a
# command matcher; closing it needs OS support (a real namespace or firewall).
KNOWN_BYPASSES = (
    "any script file run by an interpreter (python x.py, node x.js, ./x.sh) - "
    "the command text does not contain a network verb",
    "base64/hex-encoded payloads, string concatenation, or variables",
    "renamed or copied client binaries, and tools not in the pattern list",
    "shell builtins and redirections the patterns miss (e.g. dynamic /dev/tcp)",
    "the check_command, which runs without this policy",
)


# [Sandboxing / Network Policy] Best-effort pre-execution regex check for network clients
# and package managers when OS-level network isolation is unavailable.
def denied_reason(command: str) -> str | None:
    """Return the deny-list label for a command, or None if it looks clean."""
    for pattern, label in NETWORK_PATTERNS:
        if pattern.search(command):
            return label
    return None


# [Sandboxing / Network Isolation] Uses kernel network namespaces (unshare -n) on POSIX
# when available; otherwise falls back to policy-only deny-list + closed proxy mode.
#
# Merely finding the unshare binary is not enough: an unprivileged user often
# cannot create a network namespace ("Operation not permitted"). So we probe
# once by running a trivial command, cache the result, and fall back to the
# deny-list when probing fails. Without the probe every bash command would
# fail immediately on such hosts (seen on the InstaBox VM: 7 test failures).
_unshare_prefix: list[str] | None = None
_unshare_probed = False


def _working_unshare_prefix(unshare: str) -> list[str] | None:
    """Return a working unshare prefix, or None when namespaces are denied."""
    global _unshare_prefix, _unshare_probed
    if _unshare_probed:
        return _unshare_prefix
    _unshare_probed = True
    attempts = [
        [unshare, "-n", "--"],
        [unshare, "--user", "--map-root-user", "-n", "--"],
    ]
    for prefix in attempts:
        try:
            result = subprocess.run([*prefix, "true"], capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            _unshare_prefix = prefix
            return prefix
    _unshare_prefix = None
    return None


def plan(argv: list[str], blocked: bool) -> tuple[list[str], str]:
    """Wrap argv for real isolation when possible; return (argv, mode)."""
    if not blocked:
        return argv, "allowed"
    if os.name == "nt":
        return argv, "deny-list"
    unshare = shutil.which("unshare")
    if not unshare:
        return argv, "deny-list"
    prefix = _working_unshare_prefix(unshare)
    if prefix is None:
        return argv, "deny-list"
    return [*prefix, *argv], "namespace"


# [Sandboxing / Network Policy] Points proxy variables at a closed port (127.0.0.1:9)
# and sets offline flags so proxy-aware clients fail fast when network is blocked.
def subprocess_env(env: dict[str, str], blocked: bool) -> dict[str, str]:
    """Add the closed-proxy/offline variables when the network is blocked."""
    if not blocked:
        return env
    out = dict(env)
    for name in _PROXY_VARS:
        out[name] = CLOSED_PROXY
    out.update(_OFFLINE_VARS)
    return out


MODE_NOTES = {
    "namespace": "network isolated (kernel network namespace)",
    "deny-list": (
        "network blocked by command deny-list + closed proxy only "
        "(no OS isolation on this host)"
    ),
    "allowed": "network allowed by config",
}


def command_note(blocked: bool) -> str:
    """One-line description for prompts and the run header."""
    if not blocked:
        return "allowed (allow_network = true)"
    _, mode = plan([], True)
    return MODE_NOTES[mode]

"""Load harness configuration from TOML plus environment.

The API key is read from the environment only; it is never stored in the
config file, and it is stripped from every subprocess environment.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PROTECTED_PATHS = ["*_test.py", "*.test.ts", "tests/**"]
API_KEY_ENV_NAMES = ("HARNESS_API_KEY", "OPENAI_API_KEY")


class ConfigError(Exception):
    """Raised when configuration is missing or invalid."""


@dataclass
class Config:
    base_url: str
    model: str
    api_key: str
    max_steps: int = 25
    token_budget: int = 200_000
    check_command: str = ""
    protected_paths: list[str] = field(default_factory=lambda: list(DEFAULT_PROTECTED_PATHS))
    allow_network: bool = False
    install_command: str = ""
    config_path: Path | None = None
    token_budget_from_env: bool = False


def _positive_int(value: object, name: str) -> int:
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be an integer, got {value!r}") from None
    if number <= 0:
        raise ConfigError(f"{name} must be positive, got {number}")
    return number


def _as_bool(value: object, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ConfigError(f"{name} must be true or false, got {value!r}")


def _non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a non-empty string")
    return value.strip()


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Read config.toml (or an explicit path) and merge environment overrides."""
    candidate = Path(path) if path is not None else Path("config.toml")
    if not candidate.is_file():
        raise ConfigError(
            f"config file not found: {candidate}. "
            "Copy config.example.toml to config.toml and edit it."
        )
    try:
        with candidate.open("rb") as handle:
            raw = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {candidate}: {exc}") from None

    api_key = ""
    for name in API_KEY_ENV_NAMES:
        value = os.environ.get(name)
        if value:
            api_key = value
            break
    if not api_key:
        raise ConfigError(
            "no API key in the environment; set HARNESS_API_KEY or OPENAI_API_KEY"
        )

    base_url = os.environ.get("HARNESS_BASE_URL") or raw.get("base_url")
    model = os.environ.get("HARNESS_MODEL") or raw.get("model")

    budget_env = os.environ.get("HARNESS_TOKEN_BUDGET")
    if budget_env is not None:
        token_budget = _positive_int(budget_env, "HARNESS_TOKEN_BUDGET")
        budget_from_env = True
    else:
        token_budget = _positive_int(raw.get("token_budget", 200_000), "token_budget")
        budget_from_env = False

    protected = raw.get("protected_paths", DEFAULT_PROTECTED_PATHS)
    if not isinstance(protected, list) or not all(isinstance(p, str) for p in protected):
        raise ConfigError("protected_paths must be a list of strings")

    return Config(
        base_url=_non_empty_str(base_url, "base_url"),
        model=_non_empty_str(model, "model"),
        api_key=api_key,
        max_steps=_positive_int(raw.get("max_steps", 25), "max_steps"),
        token_budget=token_budget,
        check_command=_non_empty_str(raw.get("check_command"), "check_command"),
        protected_paths=list(protected),
        allow_network=_as_bool(raw.get("allow_network", False), "allow_network"),
        install_command=str(raw.get("install_command", "") or ""),
        config_path=candidate.resolve(),
        token_budget_from_env=budget_from_env,
    )

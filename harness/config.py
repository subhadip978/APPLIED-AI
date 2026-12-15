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
DEFAULT_TRACE_DB = "runs/traces.db"
API_KEY_ENV_NAMES = ("HARNESS_API_KEY", "OPENAI_API_KEY")
# Settings that may also come from a local .env file in the working
# directory (usually the repo root, next to config.toml). Real environment
# variables always win over .env values.
DOTENV_KEYS = API_KEY_ENV_NAMES + (
    "HARNESS_BASE_URL",
    "HARNESS_MODEL",
    "HARNESS_TOKEN_BUDGET",
    "HARNESS_FALLBACK_MODELS",
    # Used only by the local `remote` command when controlling a VM.
    "INSTABOX_API_KEY",
)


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
    trace_db: str = DEFAULT_TRACE_DB
    load_agents_md: bool = True
    load_skills: bool = True
    prices: dict[str, tuple[float, float]] = field(default_factory=dict)
    fallback_models: list[str] = field(default_factory=list)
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


def _parse_prices(raw: object) -> dict[str, tuple[float, float]]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("prices must be a table mapping model names to price tables")
    parsed: dict[str, tuple[float, float]] = {}
    for model_name, entry in raw.items():
        if not isinstance(model_name, str) or not isinstance(entry, dict):
            raise ConfigError(f"prices.{model_name!r} must be a table")
        try:
            in_price = float(entry["input_per_mtok"])
            out_price = float(entry["output_per_mtok"])
        except (KeyError, TypeError, ValueError):
            raise ConfigError(
                f"prices.{model_name!r} requires numeric input_per_mtok and output_per_mtok"
            ) from None
        if in_price < 0 or out_price < 0:
            raise ConfigError(f"prices.{model_name!r} prices must be non-negative")
        parsed[model_name] = (in_price, out_price)
    return parsed


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=value lines from a local .env file into the environment.

    Only the names in DOTENV_KEYS are loaded, and only when the variable is
    not already set in the real environment. Blank lines, comments, and
    malformed lines are skipped. A missing or unreadable file is ignored,
    so behaviour is exactly as before when no .env exists.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key in DOTENV_KEYS and key not in os.environ:
            os.environ[key] = value


def load_config(
    path: str | os.PathLike[str] | None = None,
    *,
    require_api_key: bool = True,
) -> Config:
    """Read config.toml (or an explicit path) and merge environment overrides."""
    _load_dotenv()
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
    if not api_key and require_api_key:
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

    trace_db_raw = raw.get("trace_db", DEFAULT_TRACE_DB)
    trace_db = _non_empty_str(trace_db_raw, "trace_db")
    load_agents_md = _as_bool(raw.get("load_agents_md", True), "load_agents_md")
    load_skills = _as_bool(raw.get("load_skills", True), "load_skills")
    prices = _parse_prices(raw.get("prices"))

    fallback_env = os.environ.get("HARNESS_FALLBACK_MODELS")
    if fallback_env is not None:
        fallback_models = [p.strip() for p in fallback_env.split(",") if p.strip()]
    else:
        raw_fallbacks = raw.get("fallback_models", [])
        if not isinstance(raw_fallbacks, list) or not all(
            isinstance(m, str) for m in raw_fallbacks
        ):
            raise ConfigError("fallback_models must be a list of strings")
        fallback_models = [m.strip() for m in raw_fallbacks if m.strip()]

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
        trace_db=trace_db,
        load_agents_md=load_agents_md,
        load_skills=load_skills,
        prices=prices,
        fallback_models=fallback_models,
        config_path=candidate.resolve(),
        token_budget_from_env=budget_from_env,
    )

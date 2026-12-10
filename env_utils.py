#!/usr/bin/env python3
"""
Shared .env file loader and typed environment variable helpers.
Uses python-dotenv when installed, with a zero-dependency stdlib fallback.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

_DOUBLE_QUOTE_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}


def load_env_file(
    env_file: Optional[str] = None,
    script_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Load key=value pairs from a .env file into os.environ without overriding existing env vars."""
    if env_file:
        path = Path(env_file).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f".env 파일을 찾을 수 없습니다: {path}")
    else:
        base_dir = script_dir or Path(__file__).resolve().parent
        candidates = [
            Path.cwd() / ".env",
            base_dir / ".env",
        ]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            return None

    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=path, override=False)
        return path
    except ImportError:
        pass

    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                quote = value[0]
                value = value[1:-1]
                if quote == '"':
                    value = re.sub(
                        r'\\([nrt"\\])',
                        lambda m: _DOUBLE_QUOTE_ESCAPES[m.group(1)],
                        value,
                    )
            else:
                value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
            os.environ.setdefault(key, value)
    return path


def env_str(*keys: str, default: Optional[str] = None) -> Optional[str]:
    for key in keys:
        val = os.environ.get(key)
        if val is not None and val.strip():
            return val.strip()
    return default


def env_int(*keys: str, default: int) -> int:
    val = env_str(*keys)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError as exc:
        raise ValueError(f"정수형 환경변수 값이 올바르지 않습니다 ({'/'.join(keys)}={val!r})") from exc


def env_bool(*keys: str, default: bool = False) -> bool:
    val = env_str(*keys)
    if val is None:
        return default
    lowered = val.lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"불리언 환경변수 값이 올바르지 않습니다 ({'/'.join(keys)}={val!r})")

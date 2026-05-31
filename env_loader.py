"""Optional .env loader for Markov Analysis scripts."""
from __future__ import annotations
import os
from pathlib import Path


def load_env() -> None:
    path = Path(__file__).resolve().parent / ".env"
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def mt5_login_if_configured() -> bool:
    import MetaTrader5 as mt5

    login = os.environ.get("MT5_LOGIN")
    if not login:
        return True  # use already-logged-in terminal session
    password = os.environ.get("MT5_PASSWORD", "")
    server = os.environ.get("MT5_SERVER", "")
    if not mt5.login(int(login), password, server):
        print("[FAIL] MT5 login failed — check .env credentials")
        return False
    return True

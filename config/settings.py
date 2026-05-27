"""
Global settings manager. Single source of truth for all config.
Load once at startup, access everywhere.
"""
import os
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from dotenv import load_dotenv

load_dotenv()

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    # Inject secrets from environment (never hardcode)
    cfg["exchanges"]["binance"]["api_key"] = os.getenv("BINANCE_API_KEY", "")
    cfg["exchanges"]["binance"]["api_secret"] = os.getenv("BINANCE_API_SECRET", "")
    cfg["exchanges"]["okx"]["api_key"] = os.getenv("OKX_API_KEY", "")
    cfg["exchanges"]["okx"]["api_secret"] = os.getenv("OKX_API_SECRET", "")
    cfg["exchanges"]["okx"]["passphrase"] = os.getenv("OKX_PASSPHRASE", "")
    cfg["monitoring"]["telegram_bot_token"] = os.getenv("TELEGRAM_BOT_TOKEN", "")
    cfg["monitoring"]["telegram_chat_id"] = os.getenv("TELEGRAM_CHAT_ID", "")
    return cfg


# Global config singleton
CONFIG = load_config()


def get(key_path: str, default=None):
    """
    Dot-notation access to nested config.
    e.g. get('risk.max_drawdown_halt') → 0.10
    """
    keys = key_path.split(".")
    val = CONFIG
    for k in keys:
        if isinstance(val, dict):
            val = val.get(k, default)
        else:
            return default
    return val


def is_paper_mode() -> bool:
    return CONFIG["system"]["environment"] == "paper"


def is_live_mode() -> bool:
    return CONFIG["system"]["environment"] == "live"

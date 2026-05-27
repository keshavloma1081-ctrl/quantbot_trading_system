"""
Logging system. Two streams:
  1. System log   — errors, warnings, info (rotating file + console)
  2. Audit trail  — every trade decision, immutable, append-only

Jane Street rule: if you can't explain why you took a trade
from the logs alone, your logging is wrong.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from loguru import logger
from typing import Optional, Dict, Any


LOG_DIR = Path("./logs")
LOG_DIR.mkdir(exist_ok=True)

AUDIT_FILE = LOG_DIR / "audit_trail.jsonl"  # append-only, never rotated
SYSTEM_LOG = LOG_DIR / "system.log"
TRADE_LOG = LOG_DIR / "trades.log"


def setup_logging(level: str = "INFO") -> None:
    """Configure loguru for system + trade logging."""
    logger.remove()

    # Console — clean format
    logger.add(
        sys.stdout,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>",
        level=level,
        colorize=True,
    )

    # Rotating system log
    logger.add(
        str(SYSTEM_LOG),
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{line} — {message}",
        level="DEBUG",
        rotation="100 MB",
        retention="30 days",
        compression="gz",
    )

    # Trade-specific log
    logger.add(
        str(TRADE_LOG),
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
        level="INFO",
        filter=lambda record: "TRADE" in record["extra"],
        rotation="50 MB",
        retention="90 days",
    )

    logger.info("Logging initialised. Log dir: {}", LOG_DIR.absolute())


def audit(event_type: str, data: Dict[str, Any], strategy: Optional[str] = None) -> None:
    """
    Write immutable audit record. Every order, signal, risk decision.
    Append-only JSONL — never modify, never delete.

    Args:
        event_type: SIGNAL | ORDER | FILL | REJECT | RISK_BREACH | HALT
        data: Full context dict
        strategy: Strategy name
    """
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event_type,
        "strategy": strategy,
        **data,
    }
    with open(AUDIT_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")


def trade_log(msg: str, **context) -> None:
    """Log a trade event with structured context."""
    logger.bind(TRADE=True).info(f"{msg} | {json.dumps(context)}")


def get_logger(name: str):
    """Return a named logger for a module."""
    return logger.bind(name=name)


# Initialise on import
setup_logging()

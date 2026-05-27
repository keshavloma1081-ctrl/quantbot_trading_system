"""
State Persistence Layer (SQLite)

All critical system state written to disk on every change.
On restart: load from DB, reconcile with exchange, resume.

Tables:
  positions     — open positions (strategy, symbol, qty, entry, stop, target)
  orders        — every order submitted (idempotency key, status, fills)
  fills         — every fill received (actual price, qty, timestamp)
  pnl_daily     — daily P&L per strategy (for Kelly allocator)
  equity_curve  — hourly equity snapshots
  regime_log    — regime change history
  audit         — immutable audit trail (mirrors JSONL but queryable)

Design rules:
  - Write-ahead logging (WAL mode) for crash safety
  - Every write is a transaction (partial writes = corruption)
  - Idempotent upserts (safe to replay on restart)
  - Never delete rows — mark as closed/cancelled instead
"""
import sqlite3
import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any
from pathlib import Path
from dataclasses import asdict, dataclass
from infrastructure.logging.logger import get_logger

log = get_logger("persistence")

DB_PATH = Path("./data/trading_state.db")
DB_PATH.parent.mkdir(exist_ok=True)


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS positions (
    position_id     TEXT PRIMARY KEY,
    strategy        TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    side            TEXT NOT NULL,
    quantity        REAL NOT NULL,
    entry_price     REAL NOT NULL,
    stop_loss       REAL DEFAULT 0,
    take_profit     REAL DEFAULT 0,
    status          TEXT DEFAULT 'OPEN',
    opened_at       TEXT NOT NULL,
    closed_at       TEXT,
    exit_price      REAL,
    realised_pnl    REAL DEFAULT 0,
    unrealised_pnl  REAL DEFAULT 0,
    exchange        TEXT DEFAULT 'binance',
    exchange_order_id TEXT,
    metadata        TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS orders (
    order_id        TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE NOT NULL,
    strategy        TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    side            TEXT NOT NULL,
    order_type      TEXT NOT NULL,
    quantity        REAL NOT NULL,
    price           REAL DEFAULT 0,
    stop_loss       REAL DEFAULT 0,
    take_profit     REAL DEFAULT 0,
    status          TEXT DEFAULT 'PENDING',
    submitted_at    TEXT NOT NULL,
    filled_at       TEXT,
    fill_price      REAL DEFAULT 0,
    fill_quantity   REAL DEFAULT 0,
    commission      REAL DEFAULT 0,
    exchange_order_id TEXT,
    reject_reason   TEXT,
    metadata        TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS fills (
    fill_id         TEXT PRIMARY KEY,
    order_id        TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    side            TEXT NOT NULL,
    fill_price      REAL NOT NULL,
    fill_quantity   REAL NOT NULL,
    commission      REAL DEFAULT 0,
    filled_at       TEXT NOT NULL,
    exchange_fill_id TEXT,
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

CREATE TABLE IF NOT EXISTS pnl_daily (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    date            TEXT NOT NULL,
    strategy        TEXT NOT NULL,
    realised_pnl    REAL DEFAULT 0,
    unrealised_pnl  REAL DEFAULT 0,
    trades          INTEGER DEFAULT 0,
    wins            INTEGER DEFAULT 0,
    capital_deployed REAL DEFAULT 0,
    recorded_at     TEXT NOT NULL,
    UNIQUE(date, strategy)
);

CREATE TABLE IF NOT EXISTS equity_curve (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT NOT NULL,
    equity          REAL NOT NULL,
    cash            REAL NOT NULL,
    deployed        REAL NOT NULL,
    drawdown        REAL DEFAULT 0,
    regime          TEXT DEFAULT 'UNKNOWN'
);

CREATE TABLE IF NOT EXISTS regime_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT NOT NULL,
    previous_regime TEXT,
    new_regime      TEXT NOT NULL,
    confidence      REAL DEFAULT 0,
    method          TEXT DEFAULT 'rule',
    allocation      TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS system_state (
    key             TEXT PRIMARY KEY,
    value           TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status);
CREATE INDEX IF NOT EXISTS idx_positions_strategy ON positions(strategy);
CREATE INDEX IF NOT EXISTS idx_orders_idempotency ON orders(idempotency_key);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
CREATE INDEX IF NOT EXISTS idx_pnl_date ON pnl_daily(date);
CREATE INDEX IF NOT EXISTS idx_equity_ts ON equity_curve(timestamp);
"""


class StateDB:
    """
    Synchronous SQLite interface for trading state persistence.
    All writes are immediate and crash-safe (WAL mode).
    """

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._init_db()
        log.info("StateDB initialised: {}", db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    # ── Positions ─────────────────────────────────────────

    def upsert_position(self, position: Dict) -> bool:
        sql = """
        INSERT INTO positions
            (position_id, strategy, symbol, side, quantity, entry_price,
             stop_loss, take_profit, status, opened_at, exchange,
             exchange_order_id, metadata)
        VALUES
            (:position_id, :strategy, :symbol, :side, :quantity, :entry_price,
             :stop_loss, :take_profit, :status, :opened_at, :exchange,
             :exchange_order_id, :metadata)
        ON CONFLICT(position_id) DO UPDATE SET
            quantity         = excluded.quantity,
            stop_loss        = excluded.stop_loss,
            take_profit      = excluded.take_profit,
            status           = excluded.status,
            unrealised_pnl   = excluded.unrealised_pnl,
            exchange_order_id = excluded.exchange_order_id,
            metadata         = excluded.metadata
        """
        row = {
            "position_id":       position.get("position_id", ""),
            "strategy":          position.get("strategy", ""),
            "symbol":            position.get("symbol", ""),
            "side":              position.get("side", "BUY"),
            "quantity":          position.get("quantity", 0),
            "entry_price":       position.get("entry_price", 0),
            "stop_loss":         position.get("stop_loss", 0),
            "take_profit":       position.get("take_profit", 0),
            "status":            position.get("status", "OPEN"),
            "opened_at":         position.get("opened_at", datetime.now(timezone.utc).isoformat()),
            "exchange":          position.get("exchange", "binance"),
            "exchange_order_id": position.get("exchange_order_id", ""),
            "metadata":          json.dumps(position.get("metadata", {})),
        }
        try:
            with self._connect() as conn:
                conn.execute(sql, row)
            return True
        except Exception as e:
            log.error("upsert_position failed: {}", e)
            return False

    def close_position(self, position_id: str, exit_price: float,
                       realised_pnl: float, reason: str = "") -> bool:
        sql = """
        UPDATE positions SET
            status = 'CLOSED',
            closed_at = :closed_at,
            exit_price = :exit_price,
            realised_pnl = :realised_pnl,
            metadata = json_patch(metadata, :meta_patch)
        WHERE position_id = :position_id
        """
        try:
            with self._connect() as conn:
                conn.execute(sql, {
                    "position_id":  position_id,
                    "closed_at":    datetime.now(timezone.utc).isoformat(),
                    "exit_price":   exit_price,
                    "realised_pnl": realised_pnl,
                    "meta_patch":   json.dumps({"exit_reason": reason}),
                })
            return True
        except Exception as e:
            log.error("close_position failed: {}", e)
            return False

    def get_open_positions(self) -> List[Dict]:
        sql = "SELECT * FROM positions WHERE status = 'OPEN' ORDER BY opened_at"
        try:
            with self._connect() as conn:
                rows = conn.execute(sql).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            log.error("get_open_positions failed: {}", e)
            return []

    def get_position(self, position_id: str) -> Optional[Dict]:
        sql = "SELECT * FROM positions WHERE position_id = ?"
        try:
            with self._connect() as conn:
                row = conn.execute(sql, (position_id,)).fetchone()
            return dict(row) if row else None
        except Exception:
            return None

    # ── Orders (with idempotency) ─────────────────────────

    def submit_order(self, order: Dict) -> bool:
        """
        Insert order. If idempotency_key already exists, return True
        without inserting (safe replay on restart).
        """
        sql = """
        INSERT OR IGNORE INTO orders
            (order_id, idempotency_key, strategy, symbol, side, order_type,
             quantity, price, stop_loss, take_profit, status, submitted_at, metadata)
        VALUES
            (:order_id, :idempotency_key, :strategy, :symbol, :side, :order_type,
             :quantity, :price, :stop_loss, :take_profit, :status, :submitted_at, :metadata)
        """
        row = {
            "order_id":        order.get("order_id", ""),
            "idempotency_key": order.get("idempotency_key", order.get("order_id", "")),
            "strategy":        order.get("strategy", ""),
            "symbol":          order.get("symbol", ""),
            "side":            order.get("side", "BUY"),
            "order_type":      order.get("order_type", "MARKET"),
            "quantity":        order.get("quantity", 0),
            "price":           order.get("price", 0),
            "stop_loss":       order.get("stop_loss", 0),
            "take_profit":     order.get("take_profit", 0),
            "status":          "PENDING",
            "submitted_at":    datetime.now(timezone.utc).isoformat(),
            "metadata":        json.dumps(order.get("metadata", {})),
        }
        try:
            with self._connect() as conn:
                result = conn.execute(sql, row)
                inserted = result.rowcount > 0

            if not inserted:
                log.debug("Duplicate order ignored: {}", order.get("idempotency_key"))
            return True
        except Exception as e:
            log.error("submit_order failed: {}", e)
            return False

    def update_order_status(self, order_id: str, status: str,
                            fill_price: float = 0, fill_qty: float = 0,
                            exchange_order_id: str = "", reject_reason: str = "") -> bool:
        sql = """
        UPDATE orders SET
            status = :status,
            fill_price = :fill_price,
            fill_quantity = :fill_qty,
            filled_at = CASE WHEN :status IN ('FILLED','PARTIAL') THEN :now ELSE filled_at END,
            exchange_order_id = CASE WHEN :exch_id != '' THEN :exch_id ELSE exchange_order_id END,
            reject_reason = CASE WHEN :reason != '' THEN :reason ELSE reject_reason END
        WHERE order_id = :order_id
        """
        try:
            with self._connect() as conn:
                conn.execute(sql, {
                    "order_id":   order_id,
                    "status":     status,
                    "fill_price": fill_price,
                    "fill_qty":   fill_qty,
                    "now":        datetime.now(timezone.utc).isoformat(),
                    "exch_id":    exchange_order_id,
                    "reason":     reject_reason,
                })
            return True
        except Exception as e:
            log.error("update_order_status failed: {}", e)
            return False

    def order_exists(self, idempotency_key: str) -> bool:
        """Check if an order with this key was already submitted."""
        sql = "SELECT 1 FROM orders WHERE idempotency_key = ? LIMIT 1"
        with self._connect() as conn:
            return conn.execute(sql, (idempotency_key,)).fetchone() is not None

    def get_pending_orders(self) -> List[Dict]:
        sql = "SELECT * FROM orders WHERE status IN ('PENDING','PARTIAL') ORDER BY submitted_at"
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql).fetchall()]

    # ── Daily P&L ─────────────────────────────────────────

    def record_daily_pnl(self, date_str: str, strategy: str,
                          realised: float, unrealised: float,
                          trades: int = 0, wins: int = 0,
                          capital: float = 0) -> bool:
        sql = """
        INSERT INTO pnl_daily
            (date, strategy, realised_pnl, unrealised_pnl, trades, wins,
             capital_deployed, recorded_at)
        VALUES (:date, :strategy, :realised, :unrealised, :trades, :wins,
                :capital, :now)
        ON CONFLICT(date, strategy) DO UPDATE SET
            realised_pnl     = excluded.realised_pnl,
            unrealised_pnl   = excluded.unrealised_pnl,
            trades           = excluded.trades,
            wins             = excluded.wins,
            capital_deployed = excluded.capital_deployed,
            recorded_at      = excluded.recorded_at
        """
        try:
            with self._connect() as conn:
                conn.execute(sql, {
                    "date": date_str, "strategy": strategy,
                    "realised": realised, "unrealised": unrealised,
                    "trades": trades, "wins": wins, "capital": capital,
                    "now": datetime.now(timezone.utc).isoformat(),
                })
            return True
        except Exception as e:
            log.error("record_daily_pnl failed: {}", e)
            return False

    def get_strategy_pnl_history(self, strategy: str,
                                  days: int = 60) -> List[Dict]:
        sql = """
        SELECT * FROM pnl_daily
        WHERE strategy = ?
        ORDER BY date DESC LIMIT ?
        """
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, (strategy, days)).fetchall()]

    # ── Equity Curve ──────────────────────────────────────

    def snapshot_equity(self, equity: float, cash: float,
                         deployed: float, drawdown: float = 0,
                         regime: str = "UNKNOWN") -> bool:
        sql = """
        INSERT INTO equity_curve (timestamp, equity, cash, deployed, drawdown, regime)
        VALUES (?, ?, ?, ?, ?, ?)
        """
        try:
            with self._connect() as conn:
                conn.execute(sql, (
                    datetime.now(timezone.utc).isoformat(),
                    equity, cash, deployed, drawdown, regime,
                ))
            return True
        except Exception as e:
            log.error("snapshot_equity failed: {}", e)
            return False

    def get_equity_curve(self, hours: int = 168) -> List[Dict]:
        sql = """
        SELECT * FROM equity_curve
        WHERE timestamp >= datetime('now', ?)
        ORDER BY timestamp
        """
        with self._connect() as conn:
            return [dict(r) for r in
                    conn.execute(sql, (f"-{hours} hours",)).fetchall()]

    # ── System State (key-value) ──────────────────────────

    def set_state(self, key: str, value: Any) -> bool:
        sql = """
        INSERT INTO system_state (key, value, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
        """
        try:
            with self._connect() as conn:
                conn.execute(sql, (key, json.dumps(value),
                                   datetime.now(timezone.utc).isoformat()))
            return True
        except Exception as e:
            log.error("set_state failed: {}", e)
            return False

    def get_state(self, key: str, default: Any = None) -> Any:
        sql = "SELECT value FROM system_state WHERE key = ?"
        try:
            with self._connect() as conn:
                row = conn.execute(sql, (key,)).fetchone()
            return json.loads(row["value"]) if row else default
        except Exception:
            return default

    # ── Regime Log ────────────────────────────────────────

    def log_regime_change(self, previous: str, new: str,
                           confidence: float, method: str,
                           allocation: Dict) -> bool:
        sql = """
        INSERT INTO regime_log (timestamp, previous_regime, new_regime,
                                confidence, method, allocation)
        VALUES (?, ?, ?, ?, ?, ?)
        """
        try:
            with self._connect() as conn:
                conn.execute(sql, (
                    datetime.now(timezone.utc).isoformat(),
                    previous, new, confidence, method,
                    json.dumps(allocation),
                ))
            return True
        except Exception as e:
            log.error("log_regime_change failed: {}", e)
            return False

    # ── Reporting ─────────────────────────────────────────

    def get_summary(self) -> Dict:
        with self._connect() as conn:
            open_pos   = conn.execute("SELECT COUNT(*) FROM positions WHERE status='OPEN'").fetchone()[0]
            total_pos  = conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0]
            total_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
            total_pnl  = conn.execute("SELECT COALESCE(SUM(realised_pnl),0) FROM positions WHERE status='CLOSED'").fetchone()[0]
            latest_equity = conn.execute("SELECT equity FROM equity_curve ORDER BY timestamp DESC LIMIT 1").fetchone()

        return {
            "open_positions":  open_pos,
            "total_positions": total_pos,
            "total_orders":    total_orders,
            "total_realised_pnl": total_pnl,
            "latest_equity":   latest_equity[0] if latest_equity else 0,
        }

    # ── Maintenance ───────────────────────────────────────

    def integrity_check(self) -> bool:
        """Run SQLite integrity check. Call on startup."""
        try:
            with self._connect() as conn:
                result = conn.execute("PRAGMA integrity_check").fetchone()
                ok = result[0] == "ok"
            if ok:
                log.info("DB integrity check: OK")
            else:
                log.critical("DB INTEGRITY CHECK FAILED: {}", result[0])
            return ok
        except Exception as e:
            log.error("DB integrity check error: {}", e)
            return False

    def backup(self, backup_path: Optional[Path] = None) -> bool:
        """
        Create a safe copy of the database.
        Uses SQLite's built-in backup API (safe during concurrent access).
        Call daily — stored in data/backups/trading_state_YYYYMMDD.db
        """
        import shutil
        from datetime import date

        backup_dir = self.db_path.parent / "backups"
        backup_dir.mkdir(exist_ok=True)

        if backup_path is None:
            backup_path = backup_dir / f"trading_state_{date.today().isoformat()}.db"

        try:
            src = sqlite3.connect(str(self.db_path))
            dst = sqlite3.connect(str(backup_path))
            src.backup(dst)
            dst.close()
            src.close()

            # Keep only last 30 backups
            backups = sorted(backup_dir.glob("trading_state_*.db"), reverse=True)
            for old in backups[30:]:
                old.unlink()
                log.debug("Deleted old backup: {}", old.name)

            log.info("DB backup created: {}", backup_path.name)
            return True
        except Exception as e:
            log.error("DB backup failed: {}", e)
            return False

    def vacuum(self) -> bool:
        """
        Reclaim disk space by compacting the database.
        Run weekly — especially important because WAL mode accumulates space.
        """
        try:
            with self._connect() as conn:
                conn.execute("VACUUM")
            size_mb = self.db_path.stat().st_size / 1024 / 1024
            log.info("DB vacuum complete. Size: {:.2f} MB", size_mb)
            return True
        except Exception as e:
            log.error("DB vacuum failed: {}", e)
            return False

    def check_disk_space(self, min_free_gb: float = 1.0) -> bool:
        """Warn if disk space is running low."""
        import shutil
        usage = shutil.disk_usage(str(self.db_path.parent))
        free_gb = usage.free / (1024 ** 3)
        if free_gb < min_free_gb:
            log.critical(
                "LOW DISK SPACE: {:.2f}GB free (min {:.1f}GB). "
                "Log rotation and DB vacuum needed immediately.",
                free_gb, min_free_gb,
            )
            return False
        log.debug("Disk space OK: {:.2f}GB free", free_gb)
        return True

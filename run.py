#!/usr/bin/env python3
"""
QuantBot — Single entry point.

Usage:
  python run.py                          # Paper trading, default config
  python run.py --mode paper             # Explicit paper mode
  python run.py --mode live              # Live trading (requires API keys)
  python run.py --capital 500000         # Override capital (INR)
  python run.py --scan                   # One-shot opportunity scan
  python run.py --backtest               # Run walk-forward backtest
  python run.py --report                 # Print last saved report
  python run.py --check                  # Pre-flight system check

Environment variables (set in .env):
  BINANCE_API_KEY      Binance API key
  BINANCE_API_SECRET   Binance API secret
  TELEGRAM_BOT_TOKEN   Telegram bot token
  TELEGRAM_CHAT_ID     Telegram chat ID

To get Telegram alerts:
  1. Message @BotFather on Telegram → create bot → get token
  2. Get your chat ID from @userinfobot
  3. Set both in .env file
"""
import asyncio
import argparse
import sys
import os
import json
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# ── Add project root to path ──────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from infrastructure.logging.logger import get_logger, setup_logging
from config import settings

log = get_logger("run")


# ─────────────────────────────────────────────
# PRE-FLIGHT CHECKS
# ─────────────────────────────────────────────

def preflight_checks(mode: str) -> bool:
    """
    Validate system is ready to trade.
    Fail loudly on missing dependencies or config errors.
    """
    print("\n" + "=" * 60)
    print("  QUANTBOT PRE-FLIGHT CHECKS")
    print("=" * 60)

    all_ok = True

    # ── 1. Python dependencies ────────────────────────────
    required = {
        "ccxt":       "pip install ccxt",
        "pandas":     "pip install pandas",
        "numpy":      "pip install numpy",
        "scipy":      "pip install scipy",
        "lightgbm":   "pip install lightgbm",
        "xgboost":    "pip install xgboost",
        "sklearn":    "pip install scikit-learn",
        "loguru":     "pip install loguru",
        "pydantic":   "pip install pydantic",
        "yaml":       "pip install pyyaml",
        "dotenv":     "pip install python-dotenv",
        "apscheduler":"pip install apscheduler",
        "ta":         "pip install ta",
        "statsmodels":"pip install statsmodels",
        "shap":       "pip install shap",
        "optuna":     "pip install optuna",
    }

    missing = []
    for pkg, install_cmd in required.items():
        try:
            __import__(pkg)
            print(f"  ✓ {pkg}")
        except ImportError:
            print(f"  ✗ {pkg}  →  {install_cmd}")
            missing.append(pkg)

    if missing:
        print(f"\n  FAIL: {len(missing)} missing packages. Install and retry.")
        all_ok = False

    # ── 2. Config file ────────────────────────────────────
    config_path = Path("config/config.yaml")
    if config_path.exists():
        print(f"\n  ✓ config/config.yaml")
    else:
        print(f"\n  ✗ config/config.yaml missing")
        all_ok = False

    # ── 3. API Keys (optional for paper, required for live) ──
    print("\n  API Keys:")
    binance_key    = os.getenv("BINANCE_API_KEY", "")
    binance_secret = os.getenv("BINANCE_API_SECRET", "")
    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    telegram_chat  = os.getenv("TELEGRAM_CHAT_ID", "")

    if binance_key and binance_secret:
        print(f"  ✓ Binance API  (key={binance_key[:8]}...)")
    else:
        status = "WARN (paper mode uses public endpoints)" if mode == "paper" else "FAIL"
        print(f"  {'⚠' if mode == 'paper' else '✗'} Binance API key not set  → {status}")
        if mode == "live":
            all_ok = False

    if telegram_token and telegram_chat:
        print(f"  ✓ Telegram bot (chat={telegram_chat})")
    else:
        print(f"  ⚠ Telegram not configured → alerts will be log-only")

    # ── 4. Live mode extra checks ──────────────────────────
    if mode == "live":
        print("\n  LIVE MODE CHECKS:")
        print("  ⚠ You are about to trade with REAL money.")
        confirm = input("  Type 'CONFIRM LIVE' to proceed: ").strip()
        if confirm != "CONFIRM LIVE":
            print("  Aborted.")
            sys.exit(0)

    # ── 5. Directory setup ────────────────────────────────
    for d in ["logs", "logs/reports", "models", "data_cache"]:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("\n  ✓ Directory structure OK")

    print("=" * 60)
    if all_ok:
        print("  ALL CHECKS PASSED — System ready\n")
    else:
        print("  PRE-FLIGHT FAILED — Fix errors above\n")

    return all_ok


# ─────────────────────────────────────────────
# ONE-SHOT COMMANDS
# ─────────────────────────────────────────────

def run_scan():
    """Quick funding rate opportunity scan."""
    from infrastructure.data.ingestion.ccxt_feed import CryptoDataFeed
    from strategies.phase1_arb.funding_rate_arb import FundingRateArb
    from risk.engine import RiskEngine

    print("\nScanning funding rates...\n")
    feed = CryptoDataFeed("binance")
    risk = RiskEngine(total_capital=1_000_000)
    arb  = FundingRateArb(feed, risk, paper_mode=True)

    opps = arb.scan_opportunities()
    all_rates = feed.fetch_funding_rates()

    print(f"{'Symbol':<22} {'Rate/yr':>9} {'Status':>12}")
    print("─" * 46)
    for _, row in all_rates.iterrows():
        viable = any(o.symbol == row["symbol"] for o in opps)
        rate   = row["funding_rate_annualised"]
        status = "✓ VIABLE" if viable else ("BELOW THRESHOLD" if rate > 0 else "NEGATIVE")
        print(f"{row['symbol']:<22} {rate:>8.2%}  {status}")

    if opps:
        best = opps[0]
        print(f"\n→ Best: {best.symbol} at {best.funding_rate_annualised:.2%}/yr")
        print(f"  Net yield after fees: {best.estimated_annual_yield:.2%}/yr")
    else:
        print("\nNo viable opportunities above 15% threshold.")

    feed.close()


def run_backtest():
    """Walk-forward backtest."""
    import warnings; warnings.filterwarnings("ignore")
    from infrastructure.data.ingestion.ccxt_feed import CryptoDataFeed
    from infrastructure.data.quality.validator import validate_ohlcv
    from strategies.phase3_ml.ml_signals import MLSignalEnsemble

    print("\nRunning walk-forward backtest...\n")
    feed = CryptoDataFeed("binance")

    btc = feed.fetch_ohlcv("BTC/USDT", "1d", 500)
    btc, quality = validate_ohlcv(btc, "BTC/USDT", "1d")
    print(f"Data: {len(btc)} bars, quality={quality.quality_score:.1%}")

    ensemble = MLSignalEnsemble()
    results  = ensemble.walk_forward_backtest(btc, train_days=180, test_days=45)

    print("\n" + "=" * 55)
    print("WALK-FORWARD RESULTS")
    print("=" * 55)
    print(f"Windows tested:     {results.get('windows', 0)}")
    print(f"Mean val AUC:       {results.get('mean_val_auc', 0):.3f}")
    print(f"Mean OOS Sharpe:    {results.get('mean_oos_sharpe', 0):.2f}")
    print(f"Mean OOS Accuracy:  {results.get('mean_oos_accuracy', 0):.2%}")
    print(f"\nVerdict: {results.get('verdict', 'N/A')}")
    print("=" * 55)
    feed.close()


def run_kill():
    """Emergency kill switch — cancel all orders, close all positions."""
    import asyncio
    from infrastructure.persistence.state_db import StateDB
    from execution.broker import BinanceBroker
    from execution.reconciliation import KillSwitch

    print("\n" + "!" * 60)
    print("  KILL SWITCH ACTIVATED")
    print("!" * 60)
    confirm = input("  Type CONFIRM to close all positions: ").strip()
    if confirm != "CONFIRM":
        print("  Aborted.")
        return

    db     = StateDB()
    broker = BinanceBroker(
        api_key=os.getenv("BINANCE_API_KEY", ""),
        api_secret=os.getenv("BINANCE_API_SECRET", ""),
        paper_mode=(os.getenv("ENVIRONMENT", "paper") == "paper"),
        db=db,
    )
    ks = KillSwitch(broker, db)

    async def _kill():
        result = await ks.execute("manual kill switch via run.py --kill")
        print(f"\n  Cancelled orders: {result['cancelled_orders']}")
        print(f"  Closed positions: {result['closed_positions']}")
        print(f"  Total P&L:        {result['total_realised_pnl']:+,.2f}")
        if result["errors"]:
            print(f"  Errors ({len(result['errors'])}):")
            for e in result["errors"]:
                print(f"    {e}")
        await broker.close()

    asyncio.run(_kill())


def run_db_status():
    """Print current DB state — positions, orders, equity."""
    from infrastructure.persistence.state_db import StateDB
    db = StateDB()
    summary = db.get_summary()
    open_pos = db.get_open_positions()
    equity   = db.get_equity_curve(hours=24)

    print("\n" + "=" * 55)
    print("  DATABASE STATUS")
    print("=" * 55)
    print(f"  Open positions:    {summary['open_positions']}")
    print(f"  Total positions:   {summary['total_positions']}")
    print(f"  Total orders:      {summary['total_orders']}")
    print(f"  Realised P&L:      {summary['total_realised_pnl']:+,.2f}")
    if summary['latest_equity']:
        print(f"  Latest equity:     {summary['latest_equity']:,.2f}")
    if open_pos:
        print(f"\n  Open positions:")
        for p in open_pos:
            print(f"    [{p['strategy']}] {p['symbol']} {p['side']} "
                  f"qty={p['quantity']:.4f} @ {p['entry_price']:.2f}")
    if equity:
        first = equity[0]["equity"]
        last  = equity[-1]["equity"]
        ret   = (last - first) / first if first > 0 else 0
        print(f"\n  24h equity: {first:,.0f} → {last:,.0f} ({ret:+.2%})")
    print("=" * 55)


def run_events():
    """Show upcoming market events that will block strategies."""
    from utils.event_calendar import get_calendar
    cal = get_calendar()
    cal.print_upcoming(days=21)


def _toggle_strategy(strategy: str, enabled: bool):
    """Hot-enable or disable a strategy without restarting."""
    valid = {"funding_rate_arb", "pairs_trading", "options_theta", "ml_signals"}
    if strategy not in valid:
        print(f"  Unknown strategy: {strategy}")
        print(f"  Valid: {', '.join(sorted(valid))}")
        return

    from infrastructure.persistence.state_db import StateDB
    db = StateDB()
    key_map = {
        "funding_rate_arb": "strategy_enabled_arb",
        "pairs_trading":    "strategy_enabled_pairs",
        "options_theta":    "strategy_enabled_options",
        "ml_signals":       "strategy_enabled_ml",
    }
    db.set_state(key_map[strategy], enabled)
    action = "ENABLED" if enabled else "DISABLED"
    print(f"\n  ✓ {strategy} {action}")
    print(f"  The running orchestrator will pick up this change on its next loop iteration.")
    print(f"  To verify: python run.py --db\n")


def run_tearsheet():
    """Print performance tearsheet from DB history."""
    import numpy as np
    from infrastructure.persistence.state_db import StateDB

    db = StateDB()
    equity  = db.get_equity_curve(hours=24 * 90)  # Last 90 days

    if not equity or len(equity) < 10:
        print("  Insufficient data for tearsheet. Run paper trading for at least 2 weeks.")
        return

    import pandas as pd
    df = pd.DataFrame(equity)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp').sort_index()

    returns = df['equity'].pct_change().dropna()
    if len(returns) < 5:
        print("  Not enough equity points yet.")
        return

    # Metrics
    total_ret  = (df['equity'].iloc[-1] / df['equity'].iloc[0]) - 1
    ann_ret    = (1 + total_ret) ** (252 / max(len(returns), 1)) - 1
    ann_vol    = returns.std() * np.sqrt(252)
    sharpe     = ann_ret / max(ann_vol, 1e-10)
    roll_max   = df['equity'].expanding().max()
    drawdowns  = (df['equity'] - roll_max) / roll_max
    max_dd     = float(drawdowns.min())
    calmar     = ann_ret / abs(max_dd) if max_dd < 0 else float('inf')
    win_rate   = (returns > 0).mean()

    # Monthly returns
    monthly    = df['equity'].resample('ME').last().pct_change().dropna()

    print(f"\n{'═' * 60}")
    print(f"  PERFORMANCE TEARSHEET")
    print(f"  Period: {df.index[0].date()} → {df.index[-1].date()}")
    print(f"{'═' * 60}")
    print(f"  Total Return:       {total_ret:+.2%}")
    print(f"  Ann. Return:        {ann_ret:+.2%}")
    print(f"  Ann. Volatility:    {ann_vol:.2%}")
    print(f"  Sharpe Ratio:       {sharpe:.2f}")
    print(f"  Max Drawdown:       {max_dd:.2%}")
    print(f"  Calmar Ratio:       {calmar:.2f}")
    print(f"  Win Rate (daily):   {win_rate:.1%}")
    print(f"  Periods:            {len(returns)}")

    if len(monthly) > 0:
        print(f"\n  Monthly Returns:")
        for month, ret in monthly.items():
            bar = "▓" * int(abs(ret) * 200)
            sign = "+" if ret >= 0 else ""
            print(f"    {month.strftime('%Y-%m')}  {sign}{ret:.2%}  {bar}")

    # Per-strategy P&L
    summary = db.get_summary()
    print(f"\n  DB Summary: {summary}")
    print(f"{'═' * 60}\n")


def run_monthly_statement():
    """Print monthly P&L statement."""
    import numpy as np
    from infrastructure.persistence.state_db import StateDB
    from datetime import datetime, timezone
    import calendar

    db     = StateDB()
    now    = datetime.now(timezone.utc)
    month  = now.strftime("%Y-%m")

    # Get this month's P&L per strategy
    strategies = ["funding_rate_arb", "pairs_trading", "options_theta", "ml_signals"]
    total_pnl  = 0.0

    print(f"\n{'═' * 60}")
    print(f"  MONTHLY STATEMENT — {month}")
    print(f"{'═' * 60}")

    for strat in strategies:
        history = db.get_strategy_pnl_history(strat, days=35)
        month_records = [r for r in history if r["date"].startswith(now.strftime("%Y-%m"))]
        if not month_records:
            continue
        strat_pnl  = sum(r["realised_pnl"] for r in month_records)
        strat_trades = sum(r["trades"] for r in month_records)
        strat_wins   = sum(r["wins"] for r in month_records)
        total_pnl += strat_pnl
        win_rate   = strat_wins / max(strat_trades, 1)
        print(f"  {strat:<25}  ₹{strat_pnl:>+12,.0f}  "
              f"trades={strat_trades}  win={win_rate:.0%}")

    # Equity curve this month
    equity = db.get_equity_curve(hours=24 * 35)
    if equity:
        import pandas as pd
        df  = pd.DataFrame(equity)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        month_eq = df[df['timestamp'].dt.strftime('%Y-%m') == month]
        if len(month_eq) >= 2:
            start = float(month_eq['equity'].iloc[0])
            end   = float(month_eq['equity'].iloc[-1])
            ret   = (end - start) / start if start > 0 else 0
            dd    = float(((month_eq['equity'].expanding().max() - month_eq['equity']) /
                           month_eq['equity'].expanding().max()).max())
            print(f"\n  Equity:  ₹{start:,.0f} → ₹{end:,.0f}  ({ret:+.2%})")
            print(f"  Max DD:  {dd:.2%}")

    print(f"\n  Total P&L:  ₹{total_pnl:>+12,.0f}")
    print(f"  Tax (30%):  ₹{max(0, total_pnl) * 0.30:>12,.0f}")
    print(f"{'═' * 60}\n")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def acquire_instance_lock() -> bool:
    """
    Prevent two instances running simultaneously.
    Creates a PID file; fails if one already exists with a live PID.
    Works on both Windows and Linux/Mac.
    """
    lock_path = Path("./data/quantbot.lock")
    lock_path.parent.mkdir(exist_ok=True)

    import sys
    if sys.platform == "win32":
        # Windows: use msvcrt for file locking
        import msvcrt
        try:
            lock_fd = open(lock_path, "w")
            msvcrt.locking(lock_fd.fileno(), msvcrt.LK_NBLCK, 1)
            lock_fd.write(str(os.getpid()))
            lock_fd.flush()
            acquire_instance_lock._fd = lock_fd
            return True
        except (IOError, OSError):
            try:
                existing_pid = open(lock_path).read().strip()
                print(f"\n  ERROR: Another QuantBot instance is already running (PID {existing_pid}).")
                print(f"  If it crashed, delete {lock_path} and retry.")
            except Exception:
                print(f"\n  ERROR: Could not acquire instance lock ({lock_path})")
            return False
    else:
        # Linux/Mac: use fcntl
        import fcntl
        try:
            lock_fd = open(lock_path, "w")
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_fd.write(str(os.getpid()))
            lock_fd.flush()
            acquire_instance_lock._fd = lock_fd
            return True
        except (IOError, OSError):
            try:
                existing_pid = open(lock_path).read().strip()
                print(f"\n  ERROR: Another QuantBot instance is already running (PID {existing_pid}).")
                print(f"  If it crashed, delete {lock_path} and retry.")
            except Exception:
                print(f"\n  ERROR: Could not acquire instance lock ({lock_path})")
            return False


def main():
    parser = argparse.ArgumentParser(
        description="QuantBot — Unified Algo Trading System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--mode",     choices=["paper", "live"], default="paper")
    parser.add_argument("--capital",  type=float, default=None,  help="Capital in INR")
    parser.add_argument("--scan",     action="store_true",        help="Opportunity scan")
    parser.add_argument("--backtest", action="store_true",        help="Walk-forward backtest")
    parser.add_argument("--report",   action="store_true",        help="Print last report")
    parser.add_argument("--check",    action="store_true",        help="Pre-flight check only")
    parser.add_argument("--kill",     action="store_true",        help="Emergency kill switch")
    parser.add_argument("--db",       action="store_true",        help="Show DB state")
    parser.add_argument("--events",   action="store_true",        help="Show upcoming events")
    parser.add_argument("--no-check", action="store_true",        help="Skip pre-flight")
    parser.add_argument("--disable",  type=str, default=None,
                        metavar="STRATEGY",
                        help="Hot-disable a strategy without restart: funding_rate_arb | pairs_trading | options_theta | ml_signals")
    parser.add_argument("--enable",   type=str, default=None,
                        metavar="STRATEGY",
                        help="Re-enable a strategy: funding_rate_arb | pairs_trading | options_theta | ml_signals")
    parser.add_argument("--tearsheet", action="store_true",       help="Print performance tearsheet")
    parser.add_argument("--monthly",   action="store_true",       help="Print monthly P&L statement")
    args = parser.parse_args()

    setup_logging(level="INFO")

    print(f"""
╔══════════════════════════════════════════════════════╗
║          QUANTBOT  v1.0  —  Algo Trading System      ║
║  Phase 1: Funding Rate Arb                           ║
║  Phase 2: Pairs Trading + Options Theta              ║
║  Phase 3: ML Signals + OBI + Kelly Portfolio         ║
╚══════════════════════════════════════════════════════╝
  Mode: {args.mode.upper()}   Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
""")

    # One-shot commands (no pre-flight needed)
    if args.kill:
        run_kill(); return
    if args.db:
        run_db_status(); return
    if args.events:
        run_events(); return
    if args.scan:
        run_scan(); return
    if args.backtest:
        run_backtest(); return
    if args.report:
        run_report(); return

    if args.disable:
        _toggle_strategy(args.disable, enabled=False); return
    if args.enable:
        _toggle_strategy(args.enable, enabled=True); return
    if args.tearsheet:
        run_tearsheet(); return
    if args.monthly:
        run_monthly_statement(); return

    # Pre-flight
    if args.check or not args.no_check:
        ok = preflight_checks(args.mode)
        if args.check:
            return
        if not ok and args.mode == "live":
            sys.exit(1)

    # Capital
    capital = args.capital or settings.get("capital.total", 1_000_000)

    # Secrets from .env
    telegram_token   = os.getenv("TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID", "")

    print(f"  Starting orchestrator in {args.mode.upper()} mode")
    print(f"  Capital: ₹{capital:,.0f}")
    if telegram_token:
        print(f"  Telegram: ENABLED (chat {telegram_chat_id})")
    else:
        print(f"  Telegram: DISABLED (set TELEGRAM_BOT_TOKEN in .env to enable)")
    print()

    # Single-instance lock — prevent double-run accidents
    if not acquire_instance_lock():
        sys.exit(1)

    # Build and run orchestrator
    from orchestrator import TradingOrchestrator

    orch = TradingOrchestrator(
        mode=args.mode,
        capital=capital,
        telegram_token=telegram_token,
        telegram_chat_id=telegram_chat_id,
    )

    try:
        asyncio.run(orch.run())
    except KeyboardInterrupt:
        print("\n\nStopped by user.")


if __name__ == "__main__":
    main()

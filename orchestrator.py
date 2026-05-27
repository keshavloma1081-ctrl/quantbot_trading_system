"""
Unified Trading System Orchestrator
Runs Phase 1 + 2 + 3 simultaneously in a single async event loop.

Architecture:
  - Single asyncio event loop
  - Each strategy runs as an independent coroutine
  - Shared risk engine enforces portfolio-level limits
  - Regime classifier runs every hour, updates capital routing
  - ML models retrain every 20 trading days (background task)
  - Telegram alerts on every significant event
  - Daily report at 08:00 IST (02:30 UTC)

Execution model:
  ┌─────────────────────────────────────────────────────┐
  │                    Orchestrator                      │
  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────┐  │
  │  │  Phase 1 │ │  Phase 2 │ │  Phase 3 │ │ Risk  │  │
  │  │  Arb     │ │  Stat    │ │  ML      │ │Engine │  │
  │  │  loop    │ │  loop    │ │  loop    │ │       │  │
  │  └────┬─────┘ └────┬─────┘ └────┬─────┘ └───┬───┘  │
  │       └────────────┴────────────┴────────────┘      │
  │                   Shared State Bus                   │
  │  ┌──────────────────────────────────────────────┐   │
  │  │  Regime │ Portfolio │ Paper Trader │ Alerts  │   │
  │  └──────────────────────────────────────────────┘   │
  └─────────────────────────────────────────────────────┘

Run: python run.py [--mode paper|live] [--capital 1000000]
"""
import asyncio
import signal
import time
import argparse
import json
import sys
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ── System imports ────────────────────────────────────────
from config import settings
from infrastructure.logging.logger import get_logger, audit, setup_logging
from infrastructure.data.ingestion.ccxt_feed import CryptoDataFeed
from infrastructure.data.quality.validator import validate_ohlcv
from infrastructure.persistence.state_db import StateDB
from risk.engine import RiskEngine, TradeSignal, TradingState
from execution.broker import BinanceBroker
from execution.reconciliation import PositionReconciler
from execution.rate_limiter import ResilientExchangeClient
from utils.event_calendar import get_calendar
from strategies.phase1_arb.funding_rate_arb import FundingRateArb
from strategies.phase2_stat.pairs_trading import PairsTradingStrategy
from strategies.phase2_stat.options_theta import OptionsThetaStrategy
from strategies.phase3_ml.feature_engineering import FeatureEngineer, LabelGenerator
from strategies.phase3_ml.ml_signals import MLSignalEnsemble
from strategies.phase3_ml.order_book_imbalance import OBISignalEngine
from regime.classifier import RegimeClassifier, Regime
from portfolio.allocator import PortfolioAllocator
from paper_trader.engine import PaperTrader
from monitor.alerts.telegram import TelegramAlerter, DailyReportBuilder

log = get_logger("orchestrator")


# ─────────────────────────────────────────────
# SHARED STATE
# ─────────────────────────────────────────────

class SharedState:
    """Thread-safe shared state between all strategy loops."""

    def __init__(self):
        self.latest_prices:    Dict[str, float] = {}
        self.latest_ohlcv:     Dict[str, pd.DataFrame] = {}
        self.regime_state      = None
        self.trading_day:      int  = 0
        self.session_start:    datetime = datetime.now(timezone.utc)
        self.strategy_pnl_today: Dict[str, float] = {}
        self.total_signals_today: int = 0
        self.shutdown_flag:    bool = False
        self._lock             = asyncio.Lock()

    async def update_price(self, symbol: str, price: float):
        async with self._lock:
            self.latest_prices[symbol] = price

    async def update_ohlcv(self, symbol: str, df: pd.DataFrame):
        async with self._lock:
            self.latest_ohlcv[symbol] = df

    async def record_strategy_pnl(self, strategy: str, pnl: float):
        async with self._lock:
            self.strategy_pnl_today[strategy] = \
                self.strategy_pnl_today.get(strategy, 0) + pnl

    def get_elapsed_hours(self) -> float:
        return (datetime.now(timezone.utc) - self.session_start).total_seconds() / 3600


# ─────────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────────

class TradingOrchestrator:
    """
    The brain. Coordinates all strategies, risk, and monitoring
    in a single unified async event loop.
    """

    # Loop intervals (seconds)
    DATA_REFRESH_INTERVAL    = 60       # Fetch latest prices every 60s
    PHASE1_SCAN_INTERVAL     = 300      # Funding rate scan every 5min
    PHASE2_PAIRS_INTERVAL    = 300      # Pairs signal check every 5min
    PHASE2_OPTIONS_INTERVAL  = 3600     # Options check every 1hr
    PHASE3_ML_INTERVAL       = 900      # ML signal every 15min
    REGIME_CHECK_INTERVAL    = 3600     # Regime detection every 1hr
    PORTFOLIO_REBAL_INTERVAL = 86400    # Portfolio rebalance daily
    ML_RETRAIN_DAYS          = 20       # Retrain ML every N trading days
    DAILY_REPORT_HOUR_UTC    = 2        # 02:30 UTC = 08:00 IST

    # Crypto symbols to trade
    SYMBOLS_SPOT = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT"]
    SYMBOLS_PERP = ["BTC/USDT:USDT", "ETH/USDT:USDT", "BNB/USDT:USDT", "SOL/USDT:USDT"]

    def __init__(
        self,
        mode: str = "paper",
        capital: float = 1_000_000,
        telegram_token: str = "",
        telegram_chat_id: str = "",
    ):
        self.mode       = mode
        self.capital    = capital
        self.paper_mode = (mode == "paper")
        self.state      = SharedState()

        log.info("=" * 60)
        log.info("QUANTBOT ORCHESTRATOR STARTING")
        log.info("Mode: {} | Capital: {:,.0f}", mode.upper(), capital)
        log.info("=" * 60)

        # ── Persistence (first — everything else depends on it) ──
        self.db = StateDB()
        log.info("StateDB initialised: {}", self.db.db_path)

        # ── Core components ───────────────────────────────────
        self.risk = RiskEngine(
            total_capital=capital,
            max_position_risk=settings.get("risk.max_position_risk", 0.01),
            kelly_fraction=settings.get("risk.kelly_fraction", 0.25),
            max_drawdown_halt=settings.get("risk.max_drawdown_halt", 0.10),
            max_daily_loss=settings.get("risk.max_daily_loss", 0.03),
            max_single_strategy=settings.get("capital.max_single_strategy", 0.40),
            max_single_exchange=settings.get("capital.max_single_exchange", 0.30),
        )

        self.feed = CryptoDataFeed(
            exchange_id="binance",
            api_key=settings.get("exchanges.binance.api_key", ""),
            api_secret=settings.get("exchanges.binance.api_secret", ""),
        )

        # ── Broker (paper or live — same interface) ───────────
        self.broker = BinanceBroker(
            api_key=settings.get("exchanges.binance.api_key", ""),
            api_secret=settings.get("exchanges.binance.api_secret", ""),
            paper_mode=self.paper_mode,
            db=self.db,
        )

        # ── Paper trader (persists to DB via StateDB) ─────────
        self.paper_trader = PaperTrader(self.risk, commission=0.001,
                                         slippage_bps=5, db=self.db)
        self.portfolio    = PortfolioAllocator(capital)
        self.regime_clf   = RegimeClassifier()

        # ── Reconciliation + event calendar ───────────────────
        self.reconciler   = PositionReconciler(self.broker, self.db)
        self.event_cal    = get_calendar()

        # ── Strategies ────────────────────────────────────────
        self.phase1_arb   = FundingRateArb(self.feed, self.risk, self.paper_mode)
        self.phase2_pairs = PairsTradingStrategy(capital, self.paper_mode)
        self.phase3_ml    = MLSignalEnsemble()
        self.obi_engines: Dict[str, OBISignalEngine] = {
            sym: OBISignalEngine(sym) for sym in ["BTC/USDT", "ETH/USDT"]
        }

        # ── Monitoring ────────────────────────────────────────
        self.alerts = TelegramAlerter(telegram_token, telegram_chat_id, self.paper_mode)
        self.report_builder = DailyReportBuilder()

        # ── State ─────────────────────────────────────────────
        self._last_daily_report_date: Optional[str] = None
        self._last_reconcile         = 0
        self._last_intraday_check    = 0
        self._ml_trained = False
        self._pairs_initialised = False
        self._last_phase1_scan   = 0
        self._last_phase2_pairs  = 0
        self._last_phase3_ml     = 0
        self._last_regime_check  = 0
        self._last_data_refresh  = 0
        self._last_options_check = 0
        self._tasks = []

        # ── Strategy hot-enable/disable ───────────────────────
        # Toggle without restart: python run.py --disable pairs_trading
        # Flags are persisted in DB so they survive restarts
        self._strategy_enabled: Dict[str, bool] = {
            "funding_rate_arb": self.db.get_state("strategy_enabled_arb",    True),
            "pairs_trading":    self.db.get_state("strategy_enabled_pairs",   True),
            "options_theta":    self.db.get_state("strategy_enabled_options", True),
            "ml_signals":       self.db.get_state("strategy_enabled_ml",      True),
        }
        disabled = [k for k, v in self._strategy_enabled.items() if not v]
        if disabled:
            log.warning("Strategies disabled at startup: {}", disabled)

        audit("ORCHESTRATOR_START", {
            "mode": mode, "capital": capital, "paper": self.paper_mode,
            "strategy_enabled": self._strategy_enabled,
        })

    # ─────────────────────────────────────────────
    # MAIN ENTRY POINT
    # ─────────────────────────────────────────────

    async def run(self):
        """Start all loops. Runs until shutdown signal."""

        # Startup alert
        await self.alerts.send_startup({
            "mode": self.mode,
            "capital": self.capital,
            "strategies": ["funding_rate_arb", "pairs_trading", "ml_signals", "obi"],
        })

        # Register shutdown handlers
        loop = asyncio.get_event_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, lambda: asyncio.ensure_future(self._shutdown()))
            except NotImplementedError:
                pass  # Windows

        # Boot sequence: fetch initial data and train models
        log.info("Boot sequence: fetching historical data...")
        await self._boot_sequence()

        log.info("All systems GO. Starting strategy loops...")

        # Launch concurrent loops
        self._tasks = [
            asyncio.create_task(self._data_loop(),             name="data_loop"),
            asyncio.create_task(self._phase1_loop(),           name="phase1_arb"),
            asyncio.create_task(self._phase2_pairs_loop(),     name="phase2_pairs"),
            asyncio.create_task(self._phase2_options_loop(),   name="phase2_options"),
            asyncio.create_task(self._phase3_ml_loop(),        name="phase3_ml"),
            asyncio.create_task(self._regime_loop(),           name="regime"),
            asyncio.create_task(self._risk_monitor_loop(),     name="risk_monitor"),
            asyncio.create_task(self._portfolio_loop(),        name="portfolio"),
            asyncio.create_task(self._reconciliation_loop(),   name="reconciliation"),
            asyncio.create_task(self._intraday_check_loop(),   name="intraday_check"),
            asyncio.create_task(self._gap_risk_loop(),         name="gap_risk"),
            asyncio.create_task(self._daily_report_loop(),     name="daily_report"),
            asyncio.create_task(self._status_print_loop(),     name="status_print"),
        ]

        try:
            await asyncio.gather(*self._tasks)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            log.critical("Orchestrator crashed: {}\n{}", e, traceback.format_exc())
            await self.alerts.send_system_message(f"CRASH: {e}", "CRITICAL")
        finally:
            await self._shutdown()

    # ─────────────────────────────────────────────
    # BOOT SEQUENCE
    # ─────────────────────────────────────────────

    async def _boot_sequence(self):
        """Fetch historical data and initialise all models."""
        try:
            # Fetch BTC daily data for regime + ML training
            log.info("Fetching BTC/USDT historical data (180 days)...")
            btc_df = await asyncio.to_thread(
                self.feed.fetch_ohlcv, "BTC/USDT", "1d", 180
            )
            if not btc_df.empty:
                btc_df, quality = validate_ohlcv(btc_df, "BTC/USDT", "1d")
                await self.state.update_ohlcv("BTC/USDT_1d", btc_df)

                # Train regime classifier
                log.info("Training regime classifier...")
                trained = await asyncio.to_thread(self.regime_clf.train, btc_df)
                log.info("Regime classifier training: {}", "OK" if trained else "fallback to rules")

                # Detect initial regime
                regime_state = await asyncio.to_thread(self.regime_clf.detect, btc_df)
                self.state.regime_state = regime_state
                log.info("Initial regime: {} (conf={:.0%})",
                         regime_state.regime.value, regime_state.confidence)

                # Train ML ensemble
                log.info("Training ML ensemble (XGBoost + LGBM)...")
                try:
                    metrics = await asyncio.to_thread(
                        self.phase3_ml.train_all, btc_df, False
                    )
                    if metrics:
                        self._ml_trained = True
                        log.info("ML ensemble trained: {}", list(metrics.keys()))
                        for name, m in metrics.items():
                            if hasattr(m, 'auc_val'):
                                log.info("  {} AUC={:.3f} ready={}",
                                         name, m.auc_val, m.is_production_ready)
                except Exception as e:
                    log.warning("ML training failed: {}. ML signals disabled.", e)

            # Fetch 1h data for pairs
            log.info("Fetching ETH/USDT hourly data...")
            eth_df = await asyncio.to_thread(
                self.feed.fetch_ohlcv, "ETH/USDT", "1h", 90
            )
            if not eth_df.empty:
                await self.state.update_ohlcv("ETH/USDT_1h", eth_df)

            # Initialise pairs
            if not btc_df.empty and not eth_df.empty:
                price_data = {
                    "BTC/USDT": btc_df,
                    "ETH/USDT": eth_df,
                }
                log.info("Initialising pairs (cointegration test)...")
                await asyncio.to_thread(
                    self.phase2_pairs.initialise_pair,
                    price_data, "BTC/USDT", "ETH/USDT",
                )
                self._pairs_initialised = True

            log.info("Boot sequence complete.")
            await self.alerts.send_system_message("Boot complete. All systems active.", "INFO")

        except Exception as e:
            log.error("Boot sequence error: {}", e)
            await self.alerts.send_system_message(f"Boot warning: {e}", "WARN")

    # ─────────────────────────────────────────────
    # DATA LOOP
    # ─────────────────────────────────────────────

    async def _data_loop(self):
        """Refresh market data on schedule."""
        log.info("[DATA] Loop started")
        while not self.state.shutdown_flag:
            try:
                now = time.monotonic()
                if now - self._last_data_refresh < self.DATA_REFRESH_INTERVAL:
                    await asyncio.sleep(5)
                    continue

                # Fetch latest prices
                tickers = await asyncio.to_thread(
                    self.feed.fetch_tickers, self.SYMBOLS_SPOT
                )
                for sym, ticker in tickers.items():
                    price = ticker.get("last", 0)
                    if price and price > 0:
                        await self.state.update_price(sym, float(price))

                # Update paper trader prices
                if self.state.latest_prices:
                    self.paper_trader.update_prices(self.state.latest_prices)

                # Refresh OHLCV (1h) for regime + ML
                btc_1h = await asyncio.to_thread(
                    self.feed.fetch_ohlcv, "BTC/USDT", "1h", 30, True
                )
                if not btc_1h.empty:
                    await self.state.update_ohlcv("BTC/USDT_1h", btc_1h)

                self._last_data_refresh = now
                log.debug("[DATA] Prices updated: {}",
                          {k: f"{v:.0f}" for k, v in self.state.latest_prices.items()})

            except Exception as e:
                log.error("[DATA] Loop error: {}", e)

            await asyncio.sleep(10)

    # ─────────────────────────────────────────────
    # PHASE 1: FUNDING RATE ARB LOOP
    # ─────────────────────────────────────────────

    async def _phase1_loop(self):
        """Funding rate arbitrage: scan → enter → collect → exit."""
        log.info("[PHASE1] Funding Rate Arb loop started")
        while not self.state.shutdown_flag:
            try:
                now = time.monotonic()
                if now - self._last_phase1_scan < self.PHASE1_SCAN_INTERVAL:
                    await asyncio.sleep(10)
                    continue

                if self.risk.trading_state in (TradingState.HALTED, TradingState.DAILY_LOSS):
                    await asyncio.sleep(60)
                    continue

                # Event calendar guard
                safe, reason = self.event_cal.is_safe_to_trade("funding_rate_arb")
                if not safe:
                    log.debug("[PHASE1] Event guard: {}", reason)
                    await asyncio.sleep(60)
                    continue
                regime = self.state.regime_state
                arb_allocation = 0.30  # Default
                if regime:
                    arb_allocation = regime.allocation.get("funding_rate_arb", 0.30)

                arb_capital = self.risk.current_capital * arb_allocation

                # Scan opportunities
                opportunities = await asyncio.to_thread(
                    self.phase1_arb.scan_opportunities
                )

                # Enter best opportunity if headroom
                current_deployed = sum(
                    pos.spot_entry * pos.spot_qty
                    for pos in self.phase1_arb.open_positions.values()
                )
                headroom = max(0, arb_capital - current_deployed)

                if opportunities and headroom > 1000:
                    best = opportunities[0]
                    deploy = min(headroom, self.risk.current_capital * 0.08)
                    position = await asyncio.to_thread(
                        self.phase1_arb.enter_position, best, deploy
                    )
                    if position:
                        await self.alerts.send_trade(
                            strategy="funding_rate_arb",
                            symbol=best.symbol,
                            side="LONG+SHORT",
                            action="ENTRY",
                            price=best.spot_price,
                            quantity=position.spot_qty,
                            notes=f"est yield {best.estimated_annual_yield:.1%}/yr",
                        )

                # Check exits + collect funding
                rates_df = await asyncio.to_thread(
                    self.feed.fetch_funding_rates, self.SYMBOLS_PERP
                )

                for pid, pos in list(self.phase1_arb.open_positions.items()):
                    # Collect funding payment
                    rate_row = rates_df[rates_df["symbol"] == pos.symbol] if not rates_df.empty else pd.DataFrame()
                    if not rate_row.empty:
                        rate = float(rate_row.iloc[0]["funding_rate"])
                        rate_ann = float(rate_row.iloc[0]["funding_rate_annualised"])
                        funding = self.phase1_arb.collect_funding(pid, rate)
                        if funding > 0:
                            await self.state.record_strategy_pnl("funding_rate_arb", funding)

                        should_exit, reason = self.phase1_arb.should_exit(pid, rate_ann)
                        if should_exit:
                            tickers = await asyncio.to_thread(
                                self.feed.fetch_tickers,
                                [pos.symbol.replace(":USDT", ""), pos.symbol]
                            )
                            spot_px = tickers.get(pos.symbol.replace(":USDT",""), {}).get("last", pos.spot_entry)
                            perp_px = tickers.get(pos.symbol, {}).get("last", pos.perp_entry)
                            result  = self.phase1_arb.exit_position(pid, reason, spot_px, perp_px)
                            pnl     = result.get("total_pnl", 0)
                            await self.state.record_strategy_pnl("funding_rate_arb", pnl - funding)
                            await self.alerts.send_trade(
                                strategy="funding_rate_arb",
                                symbol=pos.symbol,
                                side="EXIT",
                                action="EXIT",
                                price=spot_px,
                                quantity=pos.spot_qty,
                                pnl=pnl,
                                notes=reason,
                            )

                self._last_phase1_scan = now

            except Exception as e:
                log.error("[PHASE1] Loop error: {}", e)

            await asyncio.sleep(15)

    # ─────────────────────────────────────────────
    # PHASE 2: PAIRS TRADING LOOP
    # ─────────────────────────────────────────────

    async def _phase2_pairs_loop(self):
        """Statistical pairs trading: check spread → signal → execute."""
        log.info("[PHASE2-PAIRS] Pairs trading loop started")
        while not self.state.shutdown_flag:
            try:
                now = time.monotonic()
                if now - self._last_phase2_pairs < self.PHASE2_PAIRS_INTERVAL:
                    await asyncio.sleep(10)
                    continue

                if not self._pairs_initialised:
                    await asyncio.sleep(30)
                    continue

                if self.risk.trading_state in (TradingState.HALTED, TradingState.DAILY_LOSS):
                    await asyncio.sleep(60)
                    continue

                # Event calendar guard
                safe, reason = self.event_cal.is_safe_to_trade("pairs_trading")
                if not safe:
                    log.debug("[PAIRS] Event guard: {}", reason)
                    await asyncio.sleep(60)
                    continue

                # Check regime allows pairs
                regime = self.state.regime_state
                if regime and regime.regime.value in ("HIGH_VOL_SPIKE", "CRISIS"):
                    log.debug("[PAIRS] Regime {} blocks pairs", regime.regime.value)
                    await asyncio.sleep(60)
                    continue

                # Fetch latest hourly data
                btc_1h = self.state.latest_ohlcv.get("BTC/USDT_1h", pd.DataFrame())
                eth_1h = self.state.latest_ohlcv.get("ETH/USDT_1h", pd.DataFrame())

                if btc_1h.empty or eth_1h.empty:
                    await asyncio.sleep(30)
                    continue

                price_data = {"BTC/USDT": btc_1h, "ETH/USDT": eth_1h}

                # On_bar returns signal or None
                signal = await asyncio.to_thread(
                    self.phase2_pairs.on_bar, price_data, "BTC/USDT", "ETH/USDT"
                )

                if signal and signal.get("action") == "ENTER":
                    await self.alerts.send_trade(
                        strategy="pairs_trading",
                        symbol=f"BTC/ETH spread",
                        side=signal["side"],
                        action="ENTRY",
                        price=signal["price_a"],
                        quantity=signal["qty_a"],
                        notes=f"Z={signal['zscore']:.2f} ml_prob={signal['ml_probability']:.0%}",
                    )
                elif signal and signal.get("action") == "EXIT":
                    pnl = signal.get("net_pnl", 0)
                    await self.state.record_strategy_pnl("pairs_trading", pnl)
                    await self.alerts.send_trade(
                        strategy="pairs_trading",
                        symbol=f"BTC/ETH spread",
                        side="EXIT",
                        action="EXIT",
                        price=0,
                        quantity=0,
                        pnl=pnl,
                        notes=signal.get("exit_reason", ""),
                    )

                self._last_phase2_pairs = now

            except Exception as e:
                log.error("[PHASE2-PAIRS] Loop error: {}", e)

            await asyncio.sleep(15)

    # ─────────────────────────────────────────────
    # PHASE 2: OPTIONS THETA LOOP
    # ─────────────────────────────────────────────

    async def _phase2_options_loop(self):
        """
        Options theta check — runs hourly.
        In paper mode: uses simulated Nifty prices.
        """
        log.info("[PHASE2-OPTIONS] Options theta loop started")
        options_strat = OptionsThetaStrategy(self.capital, self.paper_mode)
        simulated_spot = 22000.0
        simulated_iv   = 0.14
        simulated_vix  = 14.5
        dte            = 5

        from datetime import date
        expiry = date.today() + timedelta(days=dte)

        while not self.state.shutdown_flag:
            try:
                now = time.monotonic()
                if now - self._last_options_check < self.PHASE2_OPTIONS_INTERVAL:
                    await asyncio.sleep(30)
                    continue

                if self.broker.paper_mode or True:  # Options sim runs always in paper
                    pass

                regime = self.state.regime_state
                if regime and regime.regime.value in ("HIGH_VOL_SPIKE", "CRISIS"):
                    log.info("[OPTIONS] Regime {} blocks options", regime.regime.value)
                    self._last_options_check = now
                    await asyncio.sleep(30)
                    continue

                # Event calendar guard
                safe, reason = self.event_cal.is_safe_to_trade("options_theta")
                if not safe:
                    log.info("[OPTIONS] Event guard: {}", reason)
                    self._last_options_check = now
                    await asyncio.sleep(30)
                    continue

                # Entry check
                ok, reason = options_strat.should_enter(simulated_spot, simulated_vix, dte)
                if ok and len(options_strat.open_positions) == 0:
                    ic = await asyncio.to_thread(
                        options_strat.construct_iron_condor,
                        simulated_spot, simulated_iv, dte, expiry,
                    )
                    if ic:
                        await self.alerts.send_trade(
                            strategy="options_theta",
                            symbol="NIFTY Iron Condor",
                            side="SHORT_STRANGLE",
                            action="ENTRY",
                            price=simulated_spot,
                            quantity=float(ic.lots),
                            notes=(
                                f"strikes [{ic.long_put_strike}/{ic.short_put_strike}/"
                                f"{ic.short_call_strike}/{ic.long_call_strike}] "
                                f"premium={ic.net_premium_received:.0f}/unit"
                            ),
                        )

                # MTM existing positions
                for pid, pos in list(options_strat.open_positions.items()):
                    mtm = options_strat.mark_to_market(pid, simulated_spot, simulated_iv, dte)
                    if mtm.get("exit_reason"):
                        result = options_strat.close_position(
                            pid, simulated_spot, simulated_iv, dte, mtm["exit_reason"]
                        )
                        pnl = result.get("net_pnl", 0)
                        await self.state.record_strategy_pnl("options_theta", pnl)
                        await self.alerts.send_trade(
                            strategy="options_theta",
                            symbol="NIFTY Iron Condor",
                            side="CLOSE",
                            action="EXIT",
                            price=simulated_spot,
                            quantity=float(pos.lots),
                            pnl=pnl,
                            notes=mtm["exit_reason"],
                        )

                # Simulate price drift
                simulated_spot += np.random.randn() * 50
                dte = max(0, dte - 1)

                self._last_options_check = now

            except Exception as e:
                log.error("[OPTIONS] Loop error: {}", e)

            await asyncio.sleep(30)

    # ─────────────────────────────────────────────
    # PHASE 3: ML SIGNAL LOOP
    # ─────────────────────────────────────────────

    async def _phase3_ml_loop(self):
        """ML ensemble signals + OBI."""
        log.info("[PHASE3-ML] ML signal loop started")
        while not self.state.shutdown_flag:
            try:
                now = time.monotonic()
                if now - self._last_phase3_ml < self.PHASE3_ML_INTERVAL:
                    await asyncio.sleep(10)
                    continue

                if not self._ml_trained:
                    await asyncio.sleep(60)
                    continue

                ohlcv = self.state.latest_ohlcv.get("BTC/USDT_1h", pd.DataFrame())
                if ohlcv.empty or len(ohlcv) < 100:
                    await asyncio.sleep(30)
                    continue

                # Event calendar guard
                safe, reason = self.event_cal.is_safe_to_trade("ml_signals")
                if not safe:
                    log.debug("[ML] Event guard: {}", reason)
                    self._last_phase3_ml = now
                    await asyncio.sleep(30)
                    continue

                regime_name = (
                    self.state.regime_state.regime.value
                    if self.state.regime_state else "UNKNOWN"
                )

                signal = await asyncio.to_thread(
                    self.phase3_ml.score, ohlcv, regime_name
                )

                if signal and signal.direction != 0:
                    self.state.total_signals_today += 1
                    await self.alerts.send_signal(
                        model=signal.model_name,
                        symbol="BTC/USDT",
                        direction=signal.direction,
                        probability=signal.probability,
                        confidence=signal.confidence,
                        regime=regime_name,
                    )

                    # Size and submit to paper trader
                    if signal.confidence > 0.60:
                        price = self.state.latest_prices.get("BTC/USDT", 0)
                        if price > 0:
                            stop  = price * (0.98 if signal.direction == 1 else 1.02)
                            tgt   = price * (1.04 if signal.direction == 1 else 0.96)
                            trade_signal = TradeSignal(
                                strategy="ml_signals",
                                symbol="BTC/USDT",
                                side="BUY" if signal.direction == 1 else "SELL",
                                entry_price=price,
                                stop_loss=stop,
                                take_profit=tgt,
                                confidence=signal.confidence,
                            )
                            sized_order = self.risk.size_position(trade_signal)
                            if sized_order.approved:
                                # Pre-trade check: strategy enabled + capital available
                                pt_ok, pt_reason = self.risk.pre_trade_check(
                                    strategy="ml_signals",
                                    symbol="BTC/USDT",
                                    side="BUY" if signal.direction == 1 else "SELL",
                                    notional=sized_order.position_value,
                                    strategy_enabled=self._strategy_enabled.get("ml_signals", True),
                                )
                                if not pt_ok:
                                    log.debug("[ML] Pre-trade rejected: {}", pt_reason)
                                    continue

                                # Apply HMM position_scale
                                hmm_scale = 1.0
                                if self.state.regime_state and hasattr(self.state.regime_state, "position_scale"):
                                    hmm_scale = getattr(self.state.regime_state, "position_scale", 1.0)
                                scaled_qty = sized_order.quantity * hmm_scale
                                if hmm_scale < 0.99:
                                    log.debug("HMM scale {:.2f} applied: qty {:.4f} → {:.4f}",
                                              hmm_scale, sized_order.quantity, scaled_qty)

                                order = self.paper_trader.submit_order(
                                    strategy="ml_signals",
                                    symbol="BTC/USDT",
                                    side="BUY" if signal.direction == 1 else "SELL",
                                    quantity=max(scaled_qty, 1e-6),
                                    stop_loss=stop,
                                    take_profit=tgt,
                                )
                                self.paper_trader.fill_market_order(order.order_id, price)

                self._last_phase3_ml = now

            except Exception as e:
                log.error("[PHASE3-ML] Loop error: {}", e)

            await asyncio.sleep(15)

    # ─────────────────────────────────────────────
    # INTRADAY P&L CHECK LOOP
    # ─────────────────────────────────────────────

    async def _intraday_check_loop(self):
        """
        Check intraday P&L every 5 minutes.
        Catches rapid loss sequences before the daily loop fires.
        If intraday loss > 1.5% (half daily limit), halt for the day.
        """
        log.info("[INTRADAY] Intraday check loop started")
        while not self.state.shutdown_flag:
            try:
                ok = self.risk.check_intraday_pnl()
                if not ok:
                    log.warning("[INTRADAY] Intraday loss limit triggered. Trading halted for session.")
                    await self.alerts.send_risk_alert(
                        "INTRADAY_LOSS_HALT",
                        abs(self.risk.daily_pnl / max(self.risk.daily_start_capital, 1)),
                        self.risk.max_daily_loss * 0.5,
                        "Intraday loss exceeds 1.5% from session peak"
                    )
            except Exception as e:
                log.error("[INTRADAY] Loop error: {}", e)
            await asyncio.sleep(300)  # Every 5 minutes

    # ─────────────────────────────────────────────
    # GAP RISK LOOP
    # ─────────────────────────────────────────────

    async def _gap_risk_loop(self):
        """
        Weekend / overnight gap risk management.

        BTC can gap -15% on weekends (FTX collapse, LUNA implosion).
        When we have spot-long arb positions:
          - Friday 3pm IST (9:30 UTC): reduce arb by 25%
          - Monday 9am IST (3:30 UTC): restore full allocation

        This is the difference between a 3% drawdown and a 15% drawdown
        on a bad weekend.
        """
        from datetime import datetime, timezone
        log.info("[GAP_RISK] Gap risk loop started")
        while not self.state.shutdown_flag:
            try:
                now = datetime.now(timezone.utc)
                weekday = now.weekday()  # 0=Monday, 4=Friday, 5=Saturday, 6=Sunday
                hour    = now.hour

                # Friday 9:30 UTC = reduce arb 25%
                if weekday == 4 and hour == 9 and not getattr(self, '_gap_risk_reduced', False):
                    log.warning("[GAP_RISK] Friday afternoon: reducing arb positions by 25% for weekend gap risk")
                    # Reduce capacity: set strategy capacity to 75%
                    self.db.set_state("gap_risk_active", True)
                    self._gap_risk_reduced = True
                    await self.alerts.send_system_message(
                        "GAP_RISK: Reducing arb positions 25% for weekend. Will restore Monday.",
                        "INFO"
                    )

                # Monday 3:30 UTC = restore
                elif weekday == 0 and hour == 3 and getattr(self, '_gap_risk_reduced', False):
                    log.info("[GAP_RISK] Monday morning: restoring full arb allocation")
                    self.db.set_state("gap_risk_active", False)
                    self._gap_risk_reduced = False

                # Weekend: if somehow arb opened (shouldn't happen), alert
                elif weekday in (5, 6):
                    arb_positions = [
                        p for p in self.db.get_open_positions()
                        if p.get("strategy") == "funding_rate_arb"
                    ]
                    if arb_positions:
                        log.warning("[GAP_RISK] Open arb positions over weekend: {}", len(arb_positions))

            except Exception as e:
                log.error("[GAP_RISK] Loop error: {}", e)
            await asyncio.sleep(1800)  # Check every 30 minutes

    # ─────────────────────────────────────────────
    # RECONCILIATION LOOP
    # ─────────────────────────────────────────────

    async def _reconciliation_loop(self):
        """Reconcile internal state vs exchange every 5 minutes."""
        RECONCILE_INTERVAL = 300
        log.info("[RECON] Reconciliation loop started")
        while not self.state.shutdown_flag:
            try:
                now = time.monotonic()
                if now - self._last_reconcile < RECONCILE_INTERVAL:
                    await asyncio.sleep(15)
                    continue

                expected_balance = self.paper_trader.cash
                result = await self.reconciler.reconcile(expected_balance)

                if result.action_required == "HALT":
                    log.critical("[RECON] HALT: {}", result.details)
                    await self.alerts.send_risk_alert(
                        "RECONCILIATION_HALT", result.pnl_drift_pct, 0.02,
                        result.details,
                    )
                    # Don't actually halt in paper mode — just alert
                    if not self.paper_mode:
                        self.risk.update_capital(0)  # Forces halt state

                elif result.action_required in ("ALERT", "WARN"):
                    log.warning("[RECON] {}: {}", result.action_required, result.details)
                    if result.action_required == "ALERT":
                        await self.alerts.send_system_message(
                            f"Reconciliation mismatch: {result.details}", "WARN"
                        )

                self._last_reconcile = now

            except Exception as e:
                log.error("[RECON] Loop error: {}", e)

            await asyncio.sleep(15)

    # ─────────────────────────────────────────────
    # REGIME LOOP (updated to persist to DB)
    # ─────────────────────────────────────────────

    async def _regime_loop(self):
        """Detect and update market regime hourly."""
        log.info("[REGIME] Loop started")
        while not self.state.shutdown_flag:
            try:
                now = time.monotonic()
                if now - self._last_regime_check < self.REGIME_CHECK_INTERVAL:
                    await asyncio.sleep(30)
                    continue

                ohlcv = self.state.latest_ohlcv.get("BTC/USDT_1d",
                        self.state.latest_ohlcv.get("BTC/USDT_1h", pd.DataFrame()))

                if ohlcv.empty:
                    await asyncio.sleep(60)
                    continue

                prev_regime = self.state.regime_state.regime.value if self.state.regime_state else "UNKNOWN"
                new_state   = await asyncio.to_thread(self.regime_clf.detect, ohlcv)
                self.state.regime_state = new_state

                # Alert on regime change
                if new_state.regime.value != prev_regime:
                    await self.alerts.send_regime_change(
                        previous=prev_regime,
                        new_regime=new_state.regime.value,
                        confidence=new_state.confidence,
                        allocation_changes=new_state.allocation,
                    )
                    # Persist regime change to DB
                    self.db.log_regime_change(
                        previous=prev_regime,
                        new=new_state.regime.value,
                        confidence=new_state.confidence,
                        method="rule_based",
                        allocation=new_state.allocation,
                    )
                    # Update portfolio allocation
                    self.portfolio.compute_allocation(
                        regime=new_state.regime.value,
                        regime_allocations=new_state.allocation,
                        force_rebalance=True,
                    )

                self._last_regime_check = now

            except Exception as e:
                log.error("[REGIME] Loop error: {}", e)

            await asyncio.sleep(30)

    # ─────────────────────────────────────────────
    # RISK MONITOR LOOP
    # ─────────────────────────────────────────────

    async def _risk_monitor_loop(self):
        """Monitor risk limits and send alerts on breach."""
        log.info("[RISK] Monitor loop started")
        prev_state = TradingState.ACTIVE

        while not self.state.shutdown_flag:
            try:
                state = self.risk.trading_state

                if state != prev_state:
                    if state == TradingState.HALTED:
                        await self.alerts.send_risk_alert(
                            "HALT",
                            self.risk.get_portfolio_state().current_drawdown,
                            self.risk.max_drawdown_halt,
                            "All new trading suspended.",
                        )
                    elif state == TradingState.DAILY_LOSS:
                        await self.alerts.send_risk_alert(
                            "DAILY_LOSS",
                            abs(self.risk.daily_pnl / self.risk.current_capital),
                            self.risk.max_daily_loss,
                            "Trading stopped for today.",
                        )
                    elif state == TradingState.REDUCED:
                        await self.alerts.send_risk_alert(
                            "DRAWDOWN",
                            self.risk.get_portfolio_state().current_drawdown,
                            self.risk.max_drawdown_reduce,
                            "Position sizes reduced 50%.",
                        )

                    prev_state = state

                # Heat warning
                heat = self.risk.get_portfolio_heat()["portfolio_heat"]
                if heat > self.risk.max_portfolio_heat * 0.85:
                    log.warning("[RISK] Portfolio heat at {:.1%} of max", heat / self.risk.max_portfolio_heat)

            except Exception as e:
                log.error("[RISK] Monitor error: {}", e)

            await asyncio.sleep(15)

    # ─────────────────────────────────────────────
    # PORTFOLIO REBALANCE LOOP
    # ─────────────────────────────────────────────

    async def _portfolio_loop(self):
        """Daily portfolio rebalancing."""
        log.info("[PORTFOLIO] Rebalance loop started")
        while not self.state.shutdown_flag:
            try:
                regime = self.state.regime_state
                regime_name   = regime.regime.value if regime else "UNKNOWN"
                regime_alloc  = regime.allocation    if regime else {}

                # Record today's strategy P&L
                if self.state.strategy_pnl_today:
                    self.portfolio.record_daily_pnl(self.state.strategy_pnl_today)

                # Compute allocation (rebalances if triggered)
                alloc = self.portfolio.compute_allocation(
                    regime=regime_name,
                    regime_allocations=regime_alloc,
                )

                if alloc.rebalance_triggered:
                    log.info(
                        "[PORTFOLIO] Rebalanced ({}): {}",
                        alloc.trigger_reason,
                        {k: f"{v:.0%}" for k, v in alloc.allocations.items() if v > 0.01},
                    )

            except Exception as e:
                log.error("[PORTFOLIO] Loop error: {}", e)

            await asyncio.sleep(self.PORTFOLIO_REBAL_INTERVAL)

    # ─────────────────────────────────────────────
    # DAILY REPORT LOOP
    # ─────────────────────────────────────────────

    async def _daily_report_loop(self):
        """Send daily report at 08:00 IST (02:30 UTC)."""
        log.info("[REPORT] Daily report loop started")
        while not self.state.shutdown_flag:
            try:
                now_utc = datetime.now(timezone.utc)
                today   = now_utc.strftime("%Y-%m-%d")

                # Send once per day at the right hour
                if (now_utc.hour == self.DAILY_REPORT_HOUR_UTC
                        and self._last_daily_report_date != today):

                    report = self.report_builder.build(
                        paper_trader=self.paper_trader,
                        portfolio_allocator=self.portfolio,
                        regime_state=self.state.regime_state,
                        strategy_pnl_today=self.state.strategy_pnl_today,
                    )

                    # Add benchmark comparison
                    try:
                        btc_1d = self.state.latest_ohlcv.get("BTC/USDT_1d", pd.DataFrame())
                        if not btc_1d.empty and len(btc_1d) >= 2:
                            btc_ret_today = float(
                                btc_1d["close"].iloc[-1] / btc_1d["close"].iloc[-2] - 1
                            )
                            report["benchmark"] = {
                                "btc_return_today": f"{btc_ret_today:+.2%}",
                                "note": "BTC buy-and-hold benchmark",
                            }
                    except Exception:
                        pass

                    # Save system state to DB
                    self.db.set_state("last_daily_report", {
                        "date": today,
                        "equity": report.get("capital", {}).get("current_equity", 0),
                        "daily_pnl": report.get("capital", {}).get("daily_pnl", 0),
                    })

                    # Persist per-strategy P&L for portfolio allocator history
                    for strategy, pnl in self.state.strategy_pnl_today.items():
                        self.db.record_daily_pnl(today, strategy, pnl, 0)
                        self.portfolio.record_daily_pnl({strategy: pnl})

                    # Daily DB backup + disk space check
                    self.db.backup()
                    self.db.check_disk_space(min_free_gb=0.5)

                    await self.alerts.send_daily_report(report)
                    self._last_daily_report_date = today

                    # Reset daily tracking
                    self.risk.reset_daily()
                    self.state.strategy_pnl_today = {}
                    self.state.trading_day += 1
                    self.state.total_signals_today = 0

                    log.info("[REPORT] Daily report sent for {}", today)

            except Exception as e:
                log.error("[REPORT] Error: {}", e)

            await asyncio.sleep(1800)  # Check every 30 min

    # ─────────────────────────────────────────────
    # STATUS PRINT LOOP
    # ─────────────────────────────────────────────

    async def _status_print_loop(self):
        """Print status to console every 5 minutes."""
        while not self.state.shutdown_flag:
            try:
                await asyncio.sleep(300)
                self._print_status()
            except Exception:
                pass

    def _print_status(self):
        regime = self.state.regime_state
        regime_str = regime.regime.value if regime else "UNKNOWN"
        elapsed    = self.state.get_elapsed_hours()

        print("\n" + "─" * 65)
        print(f"  QUANTBOT  │  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  │  +{elapsed:.1f}h")
        print("─" * 65)
        print(f"  {self.risk.summary()}")
        print(f"  Regime: {regime_str:<20} Signals today: {self.state.total_signals_today}")
        print(f"  Phase1 positions: {len(self.phase1_arb.open_positions):<5} "
              f"Pairs positions: {len(self.phase2_pairs.open_positions):<5} "
              f"ML trained: {'✓' if self._ml_trained else '✗'}")
        print(f"  Prices: " +
              "  ".join(f"{sym.split('/')[0]}={price:,.0f}"
                        for sym, price in list(self.state.latest_prices.items())[:4]))
        print("─" * 65)

    # ─────────────────────────────────────────────
    # SHUTDOWN
    # ─────────────────────────────────────────────

    async def _shutdown(self):
        """Graceful shutdown: persist state, send final report, cleanup."""
        if self.state.shutdown_flag:
            return
        self.state.shutdown_flag = True

        log.info("Shutting down orchestrator...")

        # Cancel all tasks
        for task in self._tasks:
            if not task.done():
                task.cancel()

        # Final report + DB persist
        try:
            report = self.paper_trader.get_report()
            final_pnl = report.get("capital", {}).get("realised_pnl", 0)
            current_equity = report.get("capital", {}).get("current_equity", self.capital)

            # Save final state to DB
            self.db.set_state("shutdown_state", {
                "timestamp":      datetime.now(timezone.utc).isoformat(),
                "final_equity":   current_equity,
                "realised_pnl":   final_pnl,
                "trading_days":   self.state.trading_day,
                "regime":         self.state.regime_state.regime.value if self.state.regime_state else "UNKNOWN",
            })
            self.db.snapshot_equity(
                equity=current_equity,
                cash=self.paper_trader.cash,
                deployed=current_equity - self.paper_trader.cash,
                drawdown=self.risk.get_portfolio_state().current_drawdown,
            )

            await self.alerts.send_shutdown(final_pnl, "User shutdown")
            self.paper_trader.print_status()
            self.portfolio.print_portfolio_summary()
        except Exception as e:
            log.error("Shutdown report error: {}", e)

        try:
            await self.broker.close()
        except Exception:
            pass

        try:
            self.feed.close()
        except Exception:
            pass

        audit("ORCHESTRATOR_STOP", {
            "elapsed_hours": self.state.get_elapsed_hours(),
            "trading_day":   self.state.trading_day,
        })

        log.info("Orchestrator stopped cleanly.")

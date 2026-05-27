"""
Main Trading System Orchestrator.
Ties together all modules: data → strategies → risk → execution → monitoring.

Run modes:
  python main.py --mode scan          # Scan for opportunities
  python main.py --mode backtest      # Run backtests
  python main.py --mode paper         # Start paper trading loop
  python main.py --mode report        # Print current status
"""
import argparse
import asyncio
import time
import json
from datetime import datetime, timezone
from pathlib import Path

from infrastructure.logging.logger import get_logger, audit
from infrastructure.data.ingestion.ccxt_feed import CryptoDataFeed
from infrastructure.data.quality.validator import validate_ohlcv
from risk.engine import RiskEngine, TradeSignal
from strategies.phase1_arb.funding_rate_arb import FundingRateArb
from backtester.engine import BacktestEngine, WalkForwardValidator, BacktestOrder, OrderType
from paper_trader.engine import PaperTrader
from config import settings

log = get_logger("main")


def build_components(paper_mode: bool = True):
    """Initialise all system components."""
    capital = settings.get("capital.total", 1_000_000)

    risk = RiskEngine(
        total_capital=capital,
        max_position_risk=settings.get("risk.max_position_risk", 0.01),
        kelly_fraction=settings.get("risk.kelly_fraction", 0.25),
        max_drawdown_halt=settings.get("risk.max_drawdown_halt", 0.10),
        max_daily_loss=settings.get("risk.max_daily_loss", 0.03),
        max_single_strategy=settings.get("capital.max_single_strategy", 0.40),
        max_single_exchange=settings.get("capital.max_single_exchange", 0.30),
    )

    feed = CryptoDataFeed(
        exchange_id="binance",
        api_key=settings.get("exchanges.binance.api_key", ""),
        api_secret=settings.get("exchanges.binance.api_secret", ""),
    )

    arb_strategy = FundingRateArb(feed=feed, risk_engine=risk, paper_mode=paper_mode)
    paper_trader = PaperTrader(risk_engine=risk, commission=0.001, slippage_bps=5)

    return risk, feed, arb_strategy, paper_trader


# ─────────────────────────────────────────────
# MODE: SCAN
# ─────────────────────────────────────────────

def run_scan():
    """Scan for current funding rate arb opportunities."""
    log.info("=" * 60)
    log.info("OPPORTUNITY SCAN — {}", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    log.info("=" * 60)

    _, feed, arb_strategy, _ = build_components()

    opportunities = arb_strategy.scan_opportunities()

    if not opportunities:
        print("\nNo viable opportunities found right now.")
        print("Market is either in low-funding regime or all rates below threshold.")
        return

    print(f"\n{'Symbol':<20} {'Ann. Rate':>10} {'Basis bps':>10} {'Next Funding':>15} {'Viable':>8}")
    print("-" * 70)

    all_rates = feed.fetch_funding_rates()
    for _, row in all_rates.iterrows():
        viable = any(o.symbol == row["symbol"] for o in opportunities)
        print(
            f"{row['symbol']:<20} "
            f"{row['funding_rate_annualised']:>9.2%} "
            f"{'N/A':>10} "
            f"{str(row.get('next_funding_time', 'N/A'))[:15]:>15} "
            f"{'✓ VIABLE' if viable else '-':>8}"
        )

    print(f"\n{len(opportunities)} viable opportunities above {arb_strategy.MIN_ANNUALISED_RATE:.0%} threshold")
    if opportunities:
        best = opportunities[0]
        print(f"\nBest opportunity: {best.symbol}")
        print(f"  Funding rate:    {best.funding_rate_annualised:.2%} annualised")
        print(f"  Basis:           {best.basis_bps:.1f} bps")
        print(f"  Estimated yield: {best.estimated_annual_yield:.2%}/yr (after fees)")

    feed.close()


# ─────────────────────────────────────────────
# MODE: BACKTEST
# ─────────────────────────────────────────────

def run_backtest():
    """Run a sample momentum strategy backtest with walk-forward validation."""
    log.info("Starting backtest with walk-forward validation...")

    _, feed, _, _ = build_components()

    # Fetch data
    log.info("Fetching historical data...")
    btc_data = feed.fetch_ohlcv("BTC/USDT", timeframe="1d", days=730)
    btc_data, quality = validate_ohlcv(btc_data, "BTC/USDT", "1d")

    if not quality.passed:
        log.error("Data quality check failed. Backtest aborted.")
        return

    log.info("Data quality: {:.2%} | {} rows", quality.quality_score, len(btc_data))

    # Simple momentum strategy for demonstration
    def momentum_strategy_factory(train_data):
        """Fit and return a momentum strategy function."""
        # In production: fit your ML model here on train_data
        # For demo: simple 20/50 MA crossover

        def strategy_fn(bar_data, positions, capital, timestamp):
            orders = []
            symbol = "BTC/USDT"
            if symbol not in bar_data or len(bar_data[symbol]) < 55:
                return orders

            df = bar_data[symbol]
            close = df["close"]
            ma_fast = close.rolling(20).mean().iloc[-1]
            ma_slow = close.rolling(50).mean().iloc[-1]
            current_price = close.iloc[-1]

            pos_key = f"{symbol}_momentum"
            in_position = pos_key in positions

            # Entry: fast MA crosses above slow MA
            if ma_fast > ma_slow and not in_position:
                qty = (capital * 0.95) / current_price  # 95% of capital
                orders.append(BacktestOrder(
                    timestamp=timestamp, symbol=symbol,
                    side="BUY", order_type=OrderType.MARKET,
                    quantity=qty, price=0, strategy="momentum",
                ))

            # Exit: fast MA crosses below slow MA
            elif ma_fast < ma_slow and in_position:
                pos = positions[pos_key]
                orders.append(BacktestOrder(
                    timestamp=timestamp, symbol=symbol,
                    side="SELL", order_type=OrderType.MARKET,
                    quantity=pos.quantity, price=0, strategy="momentum",
                ))

            return orders

        return strategy_fn

    # Run walk-forward validation
    wf = WalkForwardValidator(train_days=252, test_days=63, step_days=21)
    results = wf.validate(
        data={"BTC/USDT": btc_data},
        strategy_factory=momentum_strategy_factory,
        engine_kwargs={"initial_capital": 100_000, "commission": 0.001, "slippage_bps": 5},
    )

    print("\n" + "=" * 60)
    print("WALK-FORWARD VALIDATION RESULTS")
    print("=" * 60)
    print(f"Windows tested:    {results['windows']}")
    print(f"IS Sharpe (avg):   {results['mean_is_sharpe']:.2f}")
    print(f"OOS Sharpe (avg):  {results['mean_oos_sharpe']:.2f}")
    print(f"Sharpe decay:      {results['sharpe_decay']:.0%}")
    print(f"OOS Return (avg):  {results['mean_oos_return']:.2%}")
    print(f"OOS Max DD (avg):  {results['mean_oos_max_dd']:.2%}")
    print(f"\nVERDICT: {results['verdict']}")
    print("=" * 60)

    feed.close()


# ─────────────────────────────────────────────
# MODE: PAPER TRADING LOOP
# ─────────────────────────────────────────────

def run_paper_trading(duration_minutes: int = 60):
    """
    Run paper trading loop.
    Scans for opportunities, executes on paper, monitors positions.
    """
    log.info("Starting paper trading loop for {}min...", duration_minutes)
    audit("PAPER_TRADING_START", {"duration_minutes": duration_minutes})

    risk, feed, arb_strategy, paper_trader = build_components(paper_mode=True)

    start_time = time.time()
    scan_interval = 300     # Scan every 5 minutes
    price_update_interval = 30  # Update prices every 30 seconds
    last_scan = 0
    last_price_update = 0
    cycle = 0

    try:
        while time.time() - start_time < duration_minutes * 60:
            now = time.time()
            cycle += 1

            # ── Price updates (every 30s) ──────────────
            if now - last_price_update >= price_update_interval:
                symbols_to_watch = list(set(
                    [p.symbol.replace(":USDT", "") for p in arb_strategy.open_positions.values()]
                ))
                if symbols_to_watch:
                    tickers = feed.fetch_tickers(symbols_to_watch)
                    prices = {sym: t.get("last", 0) for sym, t in tickers.items()}
                    paper_trader.update_prices(prices)
                    log.debug("Prices updated: {}", {k: f"{v:.2f}" for k, v in prices.items()})
                last_price_update = now

            # ── Strategy scan (every 5min) ─────────────
            if now - last_scan >= scan_interval:
                log.info("─" * 40)
                log.info("Cycle #{} | Elapsed: {:.0f}min", cycle, (now - start_time) / 60)

                # Check trading state
                if risk.trading_state.value in ("HALTED", "DAILY_LOSS"):
                    log.warning("Trading {}. Skipping scan.", risk.trading_state.value)
                else:
                    # Scan for arb opportunities
                    opportunities = arb_strategy.scan_opportunities()

                    # Capital allocation for arb (30% of total)
                    arb_capital_limit = risk.current_capital * 0.30
                    current_arb_deployed = sum(
                        pos.spot_entry * pos.spot_qty
                        for pos in arb_strategy.open_positions.values()
                    )
                    arb_headroom = max(0, arb_capital_limit - current_arb_deployed)

                    # Enter best opportunity if we have headroom
                    if opportunities and arb_headroom > 1000:
                        best = opportunities[0]
                        deploy_amount = min(arb_headroom, risk.current_capital * 0.10)  # Max 10% per symbol
                        position = arb_strategy.enter_position(best, deploy_amount)
                        if position:
                            log.info(
                                "Entered arb: {} deployed={:.0f} est_yield={:.2%}/yr",
                                best.symbol, deploy_amount, best.estimated_annual_yield,
                            )

                    # Check existing positions for exit
                    for pid, pos in list(arb_strategy.open_positions.items()):
                        # Simulate current funding rate (in production: fetch real-time)
                        current_rates = feed.fetch_funding_rates([pos.symbol])
                        if not current_rates.empty:
                            current_rate_ann = current_rates.iloc[0]["funding_rate_annualised"]

                            # Simulate funding collection (every 8h = 28,800 seconds)
                            # In production: exchange handles this automatically
                            arb_strategy.collect_funding(pid, current_rates.iloc[0]["funding_rate"])

                            should_exit, reason = arb_strategy.should_exit(pid, current_rate_ann)
                            if should_exit:
                                tickers = feed.fetch_tickers([pos.symbol.replace(":USDT", ""), pos.symbol])
                                spot_price = tickers.get(pos.symbol.replace(":USDT", ""), {}).get("last", pos.spot_entry)
                                perp_price = tickers.get(pos.symbol, {}).get("last", pos.perp_entry)
                                result = arb_strategy.exit_position(pid, reason, spot_price, perp_price)
                                log.info("Exited {}: pnl={:.4f} reason={}", pos.symbol, result.get("total_pnl", 0), reason)

                last_scan = now

            # ── Status print (every 10 cycles) ─────────
            if cycle % 10 == 0:
                paper_trader.print_status()
                arb_status = arb_strategy.get_status()
                log.info(
                    "Arb status: {} positions | total_funding={:.4f}",
                    arb_status["open_positions"],
                    arb_status["total_funding_collected"],
                )

            time.sleep(10)  # 10s main loop tick

    except KeyboardInterrupt:
        log.info("Paper trading stopped by user")

    finally:
        paper_trader.print_status()
        report = paper_trader.get_report()

        # Save report
        report_path = Path("./logs/paper_trading_report.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        log.info("Report saved to {}", report_path)
        feed.close()


# ─────────────────────────────────────────────
# MODE: REPORT
# ─────────────────────────────────────────────

def run_report():
    """Print current system status and any saved reports."""
    report_path = Path("./logs/paper_trading_report.json")
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)
        print("\n" + "=" * 60)
        print("LAST PAPER TRADING REPORT")
        print("=" * 60)
        print(json.dumps(report, indent=2))
    else:
        print("No report found. Run paper trading first.")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QuantBot Trading System")
    parser.add_argument(
        "--mode",
        choices=["scan", "backtest", "paper", "report"],
        default="scan",
        help="Run mode",
    )
    parser.add_argument("--duration", type=int, default=60, help="Paper trading duration (minutes)")
    args = parser.parse_args()

    if args.mode == "scan":
        run_scan()
    elif args.mode == "backtest":
        run_backtest()
    elif args.mode == "paper":
        run_paper_trading(duration_minutes=args.duration)
    elif args.mode == "report":
        run_report()

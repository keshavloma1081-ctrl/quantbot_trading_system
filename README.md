# QuantBot — Algorithmic Trading System

Multi-strategy automated trading system: funding rate arbitrage, statistical pairs trading, options theta, and ML directional signals. Built for the Indian market (NSE) and crypto (Binance).

---

## Quick Start

```bash
# 1. Clone and install
git clone <repo>
cd quantbot
pip install -r requirements.txt

# 2. Configure
cp .env.template .env
# Edit .env with your API keys (see Configuration section)

# 3. Check everything is wired correctly
make check

# 4. Start paper trading
make paper
```

That's it. Telegram alerts will start flowing if configured. The system runs indefinitely until you stop it with `Ctrl+C` or `make kill`.

---

## Architecture

```
run.py                    ← Entry point. CLI flags: --mode, --kill, --db, --events
  └── orchestrator.py     ← 11 async loops running concurrently
        ├── data_loop             Fetches OHLCV + orderbook every 60s
        ├── phase1_loop           Funding rate arb (scans every 30min)
        ├── phase2_pairs_loop     Pairs trading signals (every 15min)
        ├── phase2_options_loop   Options theta / Iron Condor (daily)
        ├── phase3_ml_loop        XGBoost direction signals (every 15min)
        ├── regime_loop           Market regime detection (every 5min)
        ├── risk_monitor_loop     Portfolio heat + drawdown check (every 1min)
        ├── portfolio_loop        Kelly allocation rebalancing (every 6h)
        ├── reconciliation_loop   State vs exchange sync (every 5min)
        ├── daily_report_loop     Telegram report (8am IST)
        └── status_print_loop     Console status (every 5min)
```

**Key modules:**

| Module | Purpose |
|---|---|
| `risk/engine.py` | Position sizing (quarter-Kelly), circuit breaker, drawdown halt |
| `infrastructure/persistence/state_db.py` | SQLite WAL — survives restarts |
| `execution/broker.py` | Binance REST with idempotency, fill confirmation, retry |
| `execution/reconciliation.py` | Position sync + kill switch |
| `execution/rate_limiter.py` | Token bucket + circuit breaker for exchange calls |
| `regime/markov_model.py` | HMM regime detection with transition probabilities |
| `portfolio/allocator.py` | Multi-strategy Kelly portfolio optimisation |
| `utils/event_calendar.py` | RBI/Fed/NSE expiry guards — blocks strategies automatically |
| `utils/tax_ledger.py` | FIFO cost basis, 30% India tax, CSV export for ITR |
| `monitor/drift_detector.py` | PSI + ADWIN model drift detection |

---

## Strategies

### Phase 1: Funding Rate Arbitrage ✅ Deploy Now
- **Edge**: Perpetual futures pay 8-hourly funding to maintain price anchor to spot
- **Trade**: Long spot + Short perp when annualised rate > 15% APY
- **Risk**: ~3% max drawdown (basis risk only). Exchange insolvency risk.
- **Filter**: Rate must be elevated for 7+ consecutive days (spike protection)
- **Expected**: 15-40% APY depending on market regime

### Phase 2: Pairs Trading ⚠️ Needs Real Data
- **Edge**: BTC/ETH share cointegrated long-run equilibrium
- **Trade**: Enter when spread Z-score > 2.0, exit at < 0.3
- **Filter**: ADF p-value < 0.05, structural break detection, weekly retest
- **Status**: FAIL on synthetic data. Re-test with real Binance data.

### Phase 2: Options Theta ⚠️ Needs Zerodha API
- **Edge**: Short-dated options decay faster than they move (theta > gamma)
- **Trade**: Weekly Iron Condors on Nifty at 15-delta short strikes
- **Filter**: VIX < 18, event calendar (no RBI/Fed week entries)
- **Status**: Requires real NSE IV data via Zerodha/Dhan

### Phase 3: ML Direction Signals ⚠️ Needs More Data
- **Edge**: XGBoost on 87 engineered features predicts 5-day BTC direction
- **Filter**: Only signals with confidence > 0.55, regime confirmation
- **Status**: Needs 3000+ hourly bars. Currently have ~2000.

---

## Configuration

Copy `.env.template` to `.env` and fill in:

```bash
# Exchange APIs (read + trade permissions only — no withdrawals)
BINANCE_API_KEY=your_key_here
BINANCE_API_SECRET=your_secret_here

# Telegram alerts
TELEGRAM_BOT_TOKEN=your_bot_token    # Get from @BotFather
TELEGRAM_CHAT_ID=your_chat_id        # Get from @userinfobot

# Environment
ENVIRONMENT=paper                    # paper | live
```

Risk parameters are in `config/config.yaml`:
```yaml
capital:
  total: 1000000              # Starting capital in INR/USDT

risk:
  max_position_risk: 0.01     # 1% max risk per trade
  kelly_fraction: 0.25        # Quarter Kelly
  max_drawdown_halt: 0.10     # 10% drawdown = halt all trading
  max_daily_loss: 0.03        # 3% daily loss = stop for day
```

---

## Commands

```bash
make paper          # Start paper trading
make live           # Start live trading
make kill           # Emergency stop (closes all positions)
make db             # Show current DB state (positions, equity)
make events         # Show upcoming market events (RBI, Fed, NSE expiry)
make check          # Pre-flight check (all deps, API keys)
make test           # Run unit tests
make backup         # Manual DB backup
make docker         # Build and run in Docker
make logs           # Tail live logs
```

Or with python directly:
```bash
python run.py --mode paper
python run.py --kill               # Emergency stop
python run.py --db                 # DB status
python run.py --events             # Upcoming events
python run.py --check              # Pre-flight
python run.py --backtest           # Run backtests
```

---

## Deployment

### Option A: Direct (VPS)
```bash
# On a ₹500-1000/month VPS (Singapore region for Binance latency)
git clone <repo> /opt/quantbot
cd /opt/quantbot
pip install -r requirements.txt
cp .env.template .env && nano .env

# Install systemd service (auto-restart on reboot)
sudo cp quantbot.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable quantbot
sudo systemctl start quantbot

# Start watchdog (auto-restart on crash)
chmod +x watchdog.sh
nohup ./watchdog.sh >> logs/watchdog.log 2>&1 &
```

### Option B: Docker
```bash
cp .env.template .env && nano .env
make docker
docker-compose logs -f    # View logs
```

---

## Monitoring

**Telegram** (primary): Daily report at 8am IST with P&L, regime, benchmark vs BTC.  
Alert types: regime change, drawdown warning, reconciliation mismatch, kill switch.

**Console status** (every 5min):
```
[STATUS] Capital: ₹1,023,450 | Daily P&L: +₹2,340 (+0.23%)
         Regime: LOW_VOL_RANGING (conf=0.72) | State: ACTIVE
         Positions: 3 open | Arb: 2 | Pairs: 1
```

**DB status** (`make db`):
```
Open positions:  3
Total P&L:      +₹23,450
Latest equity:  ₹1,023,450
24h equity:     ₹1,021,110 → ₹1,023,450 (+0.23%)
```

---

## Data & Privacy

- All state stored locally in `data/trading_state.db` (SQLite)
- Daily backups to `data/backups/`
- Logs rotated at 500MB, 10 files max
- No data sent anywhere except Binance API calls and your own Telegram bot
- Tax ledger exports to `data/tax/` — see `make tax-export`

---

## Running Tests

```bash
make test
# or
python -m pytest tests/ -v
```

34 tests covering: position sizing, circuit breaker (halt/reduce/daily loss), DB persistence, crash recovery, order idempotency, kill switch, funding rate stability filter, structural break detection, memory leak guard.

**All 34 must pass before going live.**

---

## Known Limitations

1. **No WebSocket** — Using REST polling (60s). Acceptable for Phase 1 arb. Phase 3 ML signals will benefit from WebSocket when implemented.
2. **No NSE live options** — `options_theta` is simulated. Requires Zerodha Kite API for live NSE trading.
3. **Network-restricted in CI** — Backtests run on synthetic data. Re-run with real data: `python run.py --backtest` when Binance is accessible.
4. **ML needs more data** — Phase 3 signals require 3000+ hourly bars. Accumulates automatically after ~125 days of paper trading.

---

## Tax

The system tracks FIFO cost basis for every trade automatically. At year end:

```bash
python -c "
from utils.tax_ledger import TaxLedger
ledger = TaxLedger()
ledger.fy_summary('2024-25')
ledger.export_csv()
"
```

Produces a CSV with every disposal, cost basis, gain, and 30% tax amount. Give to your CA for ITR-2/ITR-3 Schedule VDA filing.

# QuantBot — Operational Runbook

**For use when something goes wrong. Keep this open on your phone.**

---

## 1. EMERGENCY: Uncontrolled Losses

**Symptoms**: Large unexpected P&L drop, Telegram says "TRADING HALTED", positions moving against you

```bash
# Step 1: Kill everything immediately
make kill
# or if make isn't available:
python run.py --kill
# or if Python is down:
cd /opt/quantbot && python3 run.py --kill
```

If `--kill` doesn't work (Python down, disk full, etc.):
1. **Log into Binance manually**: Cancel all open orders → Close all positions at market
2. **Log into Zerodha manually**: Do the same for NSE positions
3. Then fix the system

**After kill**: Check `make db` to verify all positions show as CLOSED.

---

## 2. System Crashed / Not Running

**Symptoms**: No Telegram alerts for > 2 hours, server shows no quantbot process

```bash
# Check if process is running
ps aux | grep run.py
# or
systemctl status quantbot   # if using systemd

# Check why it crashed
tail -100 logs/quantbot.log
# Look for: CRITICAL, ERROR, Traceback, MemoryError, OSError

# Restart
make paper
# or
systemctl restart quantbot  # if using systemd
```

**Common crash causes and fixes:**

| Log message | Cause | Fix |
|---|---|---|
| `OSError: No space left on device` | Disk full | `make vacuum` then `make clean` then delete old logs |
| `ccxt.NetworkError` | Exchange unreachable | Wait 5 min, restart. Check Binance status page |
| `sqlite3.OperationalError: database is locked` | Two instances running | `make kill`, delete `data/quantbot.lock`, restart |
| `MemoryError` | RAM exhausted | Restart server, check for memory leak in logs |
| `ImportError` | Bad deploy | `pip install -r requirements.txt` then restart |

---

## 3. Reconciliation Alert Received

**Symptoms**: Telegram says "RECONCILIATION MISMATCH" or "drift=X%"

```bash
# See current state
make db

# Compare with what exchange shows
# Log into Binance → Portfolio → check positions manually
```

**If drift < 2%**: Usually a timing issue (order filled mid-reconciliation). Monitor for 1 hour. If it persists, close the affected position manually on the exchange and update the DB:
```bash
python3 -c "
from infrastructure.persistence.state_db import StateDB
db = StateDB()
db.close_position('POS_ID_HERE', exit_price=65000, realised_pnl=-500, reason='MANUAL_RECONCILE')
"
```

**If drift > 2%**: Kill switch, then investigate. Do not restart until you understand the mismatch.

---

## 4. Trading Halted by Circuit Breaker

**Symptoms**: Telegram says "TRADING HALTED" or "DAILY LOSS LIMIT HIT"

```bash
make db  # Check current drawdown and daily P&L
```

**DAILY_LOSS halt** (daily P&L > -3%):
- This is correct behavior. Do nothing until tomorrow.
- The system will auto-resume at midnight UTC when `reset_daily()` is called.
- Review which positions caused the loss in `logs/quantbot.log`

**HALTED halt** (drawdown > 10%):
- This is serious. Do NOT override.
- Close open positions manually if market conditions look bad
- Investigate what went wrong before restarting
- Change `max_drawdown_halt` in `config/config.yaml` only if you understand why it triggered

**To resume after investigating:**
```bash
python3 -c "
from risk.engine import RiskEngine
# Only do this if you are sure it's safe
"
# Better: just restart the system with make paper — it reads fresh capital from DB
```

---

## 5. Telegram Alerts Stopped

**Symptoms**: No daily report, no alerts, but system appears to be running

```bash
# Check bot token still works
curl "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/getMe"
# Should return your bot info

# Check chat ID
curl "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/getUpdates"
```

**Common causes:**
- Bot was blocked → Start a new conversation with your bot
- Chat ID changed (group chat) → Get new ID from @userinfobot
- Token expired → Create new bot via @BotFather, update .env

**The system continues trading even if Telegram is down.** Alerts are non-blocking.

---

## 6. Funding Rate Arb Position Stuck Open

**Symptoms**: Arb position open for > 7 days, funding rate has dropped below 8%

```bash
# Check current position state
make db

# Check current funding rate manually
python3 -c "
import ccxt
ex = ccxt.binance()
rates = ex.fetch_funding_rates(['BTC/USDT:USDT'])
print(rates)
"
```

**If rate < 8% APY**: The position should exit automatically (monitoring loop checks this). If it hasn't, close manually:
```bash
python3 -c "
# The arb position close requires closing BOTH legs (spot + perp)
# Log into Binance and close:
# 1. Sell your spot BTC position
# 2. Buy back your short perp position
# Do these within 30 seconds of each other to minimise basis risk
print('Close both legs on Binance UI')
"
```

---

## 7. Database Corruption

**Symptoms**: `sqlite3.DatabaseError`, integrity check failing, `make db` crashes

```bash
# Run integrity check
python3 -c "
from infrastructure.persistence.state_db import StateDB
db = StateDB()
ok = db.integrity_check()
print('DB OK' if ok else 'DB CORRUPTED')
"

# If corrupted, restore from backup
ls data/backups/  # Find most recent
cp data/backups/trading_state_2024-XX-XX.db data/trading_state.db

# Verify restore
python3 -c "
from infrastructure.persistence.state_db import StateDB
db = StateDB()
print(db.get_summary())
"
```

**After restoring from backup**: Reconcile positions manually with exchange before restarting. Some trades since the backup may not be in the DB.

---

## 8. High Memory Usage

**Symptoms**: Server slowing down, `free -h` shows < 200MB available

```bash
# Check process memory
ps aux --sort=-%mem | head -5

# Restart quantbot (safe — positions persist in DB)
systemctl restart quantbot  # or make kill && make paper

# If recurring, check logs for the growth pattern
grep "equity_snapshots" logs/quantbot.log | tail -20
```

The equity snapshots cap at 500 entries in memory. If memory keeps growing, there's a different leak — share the log with the developer.

---

## 9. Disk Space Low

**Symptoms**: "LOW DISK SPACE" in Telegram, writes failing

```bash
df -h  # Check usage

# Clean up
make vacuum          # Compact SQLite (reclaim WAL space)
make clean           # Remove __pycache__, .pyc files

# Remove old logs (keep last 7 days)
find logs/ -name "*.log" -mtime +7 -delete

# Remove old backups (keep last 30)
ls -t data/backups/ | tail -n +31 | xargs -I {} rm data/backups/{}

# Check what's taking space
du -sh logs/ data/ models/ data_cache/
```

---

## 10. NSE Options Position: Unexpected Move

**Symptoms**: Iron Condor breached, large unrealised loss

```bash
# Current position state
make db

# Options theta loss is capped by wings (max loss = wing_width - premium_received)
# e.g. 100-pt wings, 30 pts premium = max loss 70 pts per lot
# Check your max loss in the logs:
grep "max_loss" logs/quantbot.log | tail -5
```

**Action**: Do NOT close early unless:
- Loss exceeds your pre-defined max (check `config.yaml` → `risk.max_position_risk`)
- Market is showing continuation (gap + trend, not reversion)
- VIX spike suggests regime change

The system has automatic stop-loss built in. Let it work unless you have strong reason to override.

---

## 11. Pairs Trade Diverging

**Symptoms**: Z-score moving further from 0, paper P&L declining

```bash
grep "structural_break\|PAUSED\|ADF" logs/quantbot.log | tail -20
```

**If structural break detected** (logged): The system will automatically close and pause. Trust the algorithm.

**If NOT detected but you're uncomfortable**: You can manually pause:
```bash
python3 -c "
from strategies.phase2_stat.pairs_trading import PairsTradingStrategy
# The strategy instance is in the running orchestrator — restart will reset it
# To force close: use kill switch on the specific position
from infrastructure.persistence.state_db import StateDB
db = StateDB()
positions = db.get_open_positions()
for p in positions:
    if p['strategy'] == 'pairs_trading':
        print(p)
"
```

---

## Daily Checklist (30 seconds)

Every morning, glance at Telegram report and confirm:
- [ ] System is running (report arrived at 8am IST)
- [ ] Daily P&L is within expected range (arb: +0.04% to +0.20% per day)
- [ ] No "RECONCILIATION MISMATCH" or "TRADING HALTED" messages
- [ ] Drawdown < 5% (at 10% it halts automatically)
- [ ] Disk space > 2GB free

If anything looks wrong: `make db` first, `make kill` if needed.

---

## Contact / Escalation

If you can't resolve an issue:
1. Run `make db` and screenshot the output
2. Copy the last 100 lines of `logs/quantbot.log`
3. Note what Telegram said and when the issue started
4. Kill the system (`make kill`) to prevent further exposure

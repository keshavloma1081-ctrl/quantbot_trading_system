#!/bin/bash
# QuantBot Watchdog
# Monitors the trading system and auto-restarts if it crashes.
# Run as a separate process: nohup ./watchdog.sh &
#
# Usage:
#   chmod +x watchdog.sh
#   nohup ./watchdog.sh >> logs/watchdog.log 2>&1 &

LOCK_FILE="./data/quantbot.lock"
LOG_FILE="./logs/watchdog.log"
RESTART_DELAY=30          # Seconds between restart attempts
MAX_RESTARTS=10           # Give up after this many restarts in 1h
HEALTH_INTERVAL=60        # Check every N seconds
ALERT_WEBHOOK=""          # Optional: Slack/Discord webhook URL

restart_count=0
window_start=$(date +%s)

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

alert() {
    log "ALERT: $1"
    if [ -n "$ALERT_WEBHOOK" ]; then
        curl -s -X POST "$ALERT_WEBHOOK" \
            -H "Content-Type: application/json" \
            -d "{\"text\": \"QuantBot Watchdog: $1\"}" > /dev/null 2>&1
    fi
}

is_running() {
    # Check if lock file exists and PID is alive
    if [ ! -f "$LOCK_FILE" ]; then
        return 1
    fi
    pid=$(cat "$LOCK_FILE" 2>/dev/null)
    if [ -z "$pid" ]; then
        return 1
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
        # PID file exists but process is dead — stale lock
        rm -f "$LOCK_FILE"
        return 1
    fi
    return 0
}

start_bot() {
    log "Starting QuantBot..."
    nohup python run.py --mode paper --no-check >> logs/quantbot.log 2>&1 &
    sleep 5
    if is_running; then
        log "QuantBot started successfully (PID $(cat $LOCK_FILE))"
        return 0
    else
        log "QuantBot failed to start"
        return 1
    fi
}

log "Watchdog started"

while true; do
    now=$(date +%s)

    # Reset restart counter every hour
    if [ $((now - window_start)) -gt 3600 ]; then
        restart_count=0
        window_start=$now
    fi

    if ! is_running; then
        if [ $restart_count -ge $MAX_RESTARTS ]; then
            alert "Max restarts ($MAX_RESTARTS) reached in 1h. Manual intervention required."
            log "GIVING UP after $MAX_RESTARTS restarts. Watchdog exiting."
            exit 1
        fi

        restart_count=$((restart_count + 1))
        alert "QuantBot is DOWN. Restart attempt $restart_count/$MAX_RESTARTS"
        log "QuantBot not running. Restarting in ${RESTART_DELAY}s..."
        sleep "$RESTART_DELAY"
        start_bot
    fi

    sleep "$HEALTH_INTERVAL"
done

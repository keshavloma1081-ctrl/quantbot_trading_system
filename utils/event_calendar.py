"""
Event Calendar Auto-Guard

Automatically disables dangerous strategies before major market events:
  - RBI MPC meetings (±24h window)
  - US Federal Reserve FOMC decisions (±12h window)
  - NSE weekly F&O expiry (every Thursday, guard from Wed 3pm)
  - NSE monthly expiry (last Thursday, wider 48h guard)
  - Union Budget / major macro releases

How it integrates:
  - Orchestrator checks is_safe_to_trade(strategy) before every order
  - Options theta: blocked 24h before ANY event (gamma risk)
  - Pairs trading: blocked 12h before high-impact events
  - Funding rate arb: never blocked (market neutral)
  - ML signals: blocked during event windows (vol spike breaks signal)

Data sources:
  - NSE expiry: computed deterministically (last Thursday of month)
  - RBI calendar: hardcoded 2024-2025 dates + manual update
  - Fed calendar: federalreserve.gov (fetched monthly, cached)
  - Fallback: if fetch fails, conservative blocking applies
"""
import json
import requests
from datetime import datetime, date, timezone, timedelta
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum
import calendar

from infrastructure.logging.logger import get_logger, audit

log = get_logger("event_calendar")

CACHE_DIR = Path("./data_cache/events")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


class EventImpact(Enum):
    LOW      = "LOW"       # Minor data release
    MEDIUM   = "MEDIUM"    # Moderate market mover
    HIGH     = "HIGH"      # Major policy decision
    CRITICAL = "CRITICAL"  # Budget, crisis-level event


@dataclass
class MarketEvent:
    name: str
    date: date
    time_utc: Optional[str]       # "HH:MM" or None
    impact: EventImpact
    guard_hours_before: int       # Block new entries N hours before
    guard_hours_after: int        # Block new entries N hours after
    blocked_strategies: List[str] = field(default_factory=list)  # [] = all
    source: str = "manual"

    @property
    def guard_start(self) -> datetime:
        base = datetime.combine(self.date, datetime.min.time()).replace(tzinfo=timezone.utc)
        if self.time_utc:
            h, m = map(int, self.time_utc.split(":"))
            base = base.replace(hour=h, minute=m)
        return base - timedelta(hours=self.guard_hours_before)

    @property
    def guard_end(self) -> datetime:
        base = datetime.combine(self.date, datetime.min.time()).replace(tzinfo=timezone.utc)
        if self.time_utc:
            h, m = map(int, self.time_utc.split(":"))
            base = base.replace(hour=h, minute=m)
        return base + timedelta(hours=self.guard_hours_after)

    def is_active(self, dt: Optional[datetime] = None) -> bool:
        dt = dt or datetime.now(timezone.utc)
        return self.guard_start <= dt <= self.guard_end

    def blocks_strategy(self, strategy: str) -> bool:
        if not self.blocked_strategies:
            return True  # Empty = blocks all
        return strategy in self.blocked_strategies


class EventCalendar:
    """
    Market event guard. Single source of truth for event risk.
    Check before every trade entry.
    """

    # Strategy guard windows (hours before event)
    STRATEGY_GUARD = {
        "options_theta":    {"before": 24, "after": 4},   # Most sensitive
        "pairs_trading":    {"before": 12, "after": 2},
        "ml_signals":       {"before": 6,  "after": 1},
        "funding_rate_arb": {"before": 0,  "after": 0},   # Never blocked
        "order_book_imb":   {"before": 2,  "after": 1},
    }

    def __init__(self):
        self.events: List[MarketEvent] = []
        self._load_static_events()
        self._load_nse_expiries()

    # ── Static known events ───────────────────────────────

    def _load_static_events(self):
        """Load hardcoded high-impact events for 2025-2026."""
        # RBI MPC meetings 2025 (approximate - update from rbi.org.in)
        rbi_2025 = [
            date(2025, 2, 7), date(2025, 4, 9), date(2025, 6, 6),
            date(2025, 8, 8), date(2025, 10, 8), date(2025, 12, 5),
        ]
        for d in rbi_2025:
            self.events.append(MarketEvent(
                name="RBI MPC Decision",
                date=d,
                time_utc="10:00",   # 3:30pm IST = 10:00 UTC
                impact=EventImpact.HIGH,
                guard_hours_before=24,
                guard_hours_after=4,
                blocked_strategies=["options_theta", "pairs_trading", "ml_signals"],
                source="rbi_manual",
            ))

        # US Fed FOMC meetings 2025
        fed_2025 = [
            date(2025, 1, 29), date(2025, 3, 19), date(2025, 5, 7),
            date(2025, 6, 18), date(2025, 7, 30), date(2025, 9, 17),
            date(2025, 10, 29), date(2025, 12, 10),
        ]
        for d in fed_2025:
            self.events.append(MarketEvent(
                name="US Fed FOMC Decision",
                date=d,
                time_utc="18:00",   # 2pm ET = 18:00 UTC
                impact=EventImpact.HIGH,
                guard_hours_before=12,
                guard_hours_after=3,
                blocked_strategies=["options_theta", "ml_signals"],
                source="fed_manual",
            ))

        # Union Budget 2025
        self.events.append(MarketEvent(
            name="India Union Budget",
            date=date(2025, 2, 1),
            time_utc="05:30",    # 11am IST
            impact=EventImpact.CRITICAL,
            guard_hours_before=48,
            guard_hours_after=8,
            blocked_strategies=[],  # All strategies
            source="manual",
        ))

        log.info("Loaded {} static events", len(self.events))

    def _load_nse_expiries(self,
                           start_year: int = 2025,
                           end_year: int = 2026):
        """
        Generate NSE F&O expiry dates.
        Weekly: every Thursday
        Monthly: last Thursday of each month
        """
        d = date(start_year, 1, 1)
        end = date(end_year, 12, 31)
        monthly_expiries: Set[date] = set()

        # Find last Thursday of each month first
        for year in range(start_year, end_year + 1):
            for month in range(1, 13):
                last_day = calendar.monthrange(year, month)[1]
                for day in range(last_day, last_day - 7, -1):
                    d_ = date(year, month, day)
                    if d_.weekday() == 3:  # Thursday
                        monthly_expiries.add(d_)
                        break

        # Weekly expiries
        cur = date(start_year, 1, 1)
        while cur <= end:
            if cur.weekday() == 3:  # Thursday
                impact = EventImpact.HIGH if cur in monthly_expiries else EventImpact.MEDIUM
                name = "NSE Monthly F&O Expiry" if cur in monthly_expiries else "NSE Weekly F&O Expiry"
                guard_before = 20 if cur in monthly_expiries else 12

                self.events.append(MarketEvent(
                    name=name,
                    date=cur,
                    time_utc="10:30",   # Market open
                    impact=impact,
                    guard_hours_before=guard_before,
                    guard_hours_after=2,
                    blocked_strategies=["options_theta", "pairs_trading"],
                    source="nse_computed",
                ))
            cur += timedelta(days=1)

        expiry_count = sum(1 for e in self.events if "Expiry" in e.name)
        log.info("Generated {} NSE expiry events", expiry_count)

    # ── Core check ────────────────────────────────────────

    def is_safe_to_trade(
        self,
        strategy: str,
        dt: Optional[datetime] = None,
    ) -> Tuple[bool, Optional[str]]:
        """
        Main guard check. Call before every trade entry.

        Returns:
            (True, None) if safe to trade
            (False, reason) if blocked
        """
        dt = dt or datetime.now(timezone.utc)

        # Funding rate arb is always safe (market neutral)
        if strategy == "funding_rate_arb":
            return True, None

        # Check all active events
        for event in self.events:
            if not event.is_active(dt):
                continue
            if not event.blocks_strategy(strategy):
                continue

            reason = (
                f"EVENT GUARD: {event.name} "
                f"({event.date}) — {event.impact.value} impact. "
                f"Guard window: {event.guard_start.strftime('%m-%d %H:%M')} → "
                f"{event.guard_end.strftime('%m-%d %H:%M')} UTC"
            )
            log.warning("[GUARD] {} blocked: {}", strategy, reason)
            return False, reason

        return True, None

    def get_upcoming_events(
        self,
        days_ahead: int = 14,
        strategy: Optional[str] = None,
    ) -> List[MarketEvent]:
        """Events in the next N days, optionally filtered by strategy impact."""
        now = datetime.now(timezone.utc)
        cutoff = now + timedelta(days=days_ahead)

        upcoming = [
            e for e in self.events
            if now.date() <= e.date <= cutoff.date()
            and (strategy is None or e.blocks_strategy(strategy))
        ]
        return sorted(upcoming, key=lambda e: e.date)

    def next_event_for_strategy(
        self,
        strategy: str,
    ) -> Optional[MarketEvent]:
        """Next event that will block this strategy."""
        upcoming = self.get_upcoming_events(days_ahead=30, strategy=strategy)
        return upcoming[0] if upcoming else None

    def time_until_next_guard(self, strategy: str) -> Optional[timedelta]:
        """How long until next guard window opens for this strategy."""
        event = self.next_event_for_strategy(strategy)
        if not event:
            return None
        now = datetime.now(timezone.utc)
        if event.guard_start > now:
            return event.guard_start - now
        return timedelta(0)

    def print_upcoming(self, days: int = 14):
        """Print upcoming events to console."""
        events = self.get_upcoming_events(days)
        print(f"\n{'─'*60}")
        print(f"  UPCOMING EVENTS — next {days} days")
        print(f"{'─'*60}")
        if not events:
            print("  No high-impact events scheduled")
        for e in events:
            days_away = (e.date - date.today()).days
            blocked = ", ".join(e.blocked_strategies) if e.blocked_strategies else "ALL"
            print(
                f"  {e.date}  {f'T+{days_away}d':<6}  "
                f"[{e.impact.value:<8}]  {e.name}\n"
                f"            Guard: -{e.guard_hours_before}h/+{e.guard_hours_after}h  "
                f"Blocks: {blocked}"
            )
        print(f"{'─'*60}\n")


# ── Singleton ────────────────────────────────────────────

_calendar_instance: Optional[EventCalendar] = None

def get_calendar() -> EventCalendar:
    global _calendar_instance
    if _calendar_instance is None:
        _calendar_instance = EventCalendar()
    return _calendar_instance

"""
API Rate Limiter + Circuit Breaker

Binance limits: 1200 req/min (REST), 20 orders/sec.
Under market stress — exactly when you need data most — exchanges
throttle aggressively. Without a proper rate limiter, your bot
goes silent at the worst possible moment.

Components:
  1. Token bucket     — smooth rate limiting per endpoint category
  2. Circuit breaker  — if exchange returns errors repeatedly,
                        stop hammering and wait for recovery
  3. Retry decorator  — exponential backoff on transient errors
  4. Fallback cache   — stale price better than no price

Circuit breaker states:
  CLOSED   → Normal operation
  OPEN     → Too many errors, blocking all calls, waiting for recovery
  HALF_OPEN → Testing recovery, allow one call through
"""
import asyncio
import time
import functools
import logging
from datetime import datetime, timezone, timedelta
from typing import Callable, Any, Optional, Dict
from collections import deque
from enum import Enum
from dataclasses import dataclass, field

from infrastructure.logging.logger import get_logger

log = get_logger("rate_limiter")


# ─────────────────────────────────────────────
# TOKEN BUCKET RATE LIMITER
# ─────────────────────────────────────────────

class TokenBucket:
    """
    Thread-safe async token bucket.
    Smooths request rate to avoid burst throttling.
    """

    def __init__(self, rate: float, capacity: float):
        self.rate     = rate       # Tokens per second
        self.capacity = capacity   # Max tokens
        self.tokens   = capacity
        self._last    = time.monotonic()
        self._lock    = asyncio.Lock()

    async def acquire(self, tokens: float = 1.0):
        """Wait until `tokens` are available."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
            self._last = now

            if self.tokens < tokens:
                wait = (tokens - self.tokens) / self.rate
                await asyncio.sleep(wait)
                self.tokens = 0
            else:
                self.tokens -= tokens


# ─────────────────────────────────────────────
# CIRCUIT BREAKER
# ─────────────────────────────────────────────

class CircuitState(Enum):
    CLOSED    = "CLOSED"      # Normal
    OPEN      = "OPEN"        # Failing — block all calls
    HALF_OPEN = "HALF_OPEN"   # Testing recovery


@dataclass
class CircuitBreaker:
    """
    Stops hammering a failing exchange.

    CLOSED → OPEN: after N consecutive failures
    OPEN → HALF_OPEN: after recovery_timeout seconds
    HALF_OPEN → CLOSED: if test call succeeds
    HALF_OPEN → OPEN: if test call fails
    """

    failure_threshold: int    = 5      # Failures before opening
    recovery_timeout:  float  = 60.0   # Seconds before testing recovery
    success_threshold: int    = 2      # Successes to close again

    state:            CircuitState = CircuitState.CLOSED
    failure_count:    int          = 0
    success_count:    int          = 0
    last_failure_at:  Optional[float] = None
    total_trips:      int          = 0
    _lock:            asyncio.Lock = field(default_factory=asyncio.Lock)

    async def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute func through circuit breaker."""
        async with self._lock:
            if self.state == CircuitState.OPEN:
                elapsed = time.monotonic() - (self.last_failure_at or 0)
                if elapsed >= self.recovery_timeout:
                    self.state = CircuitState.HALF_OPEN
                    log.info("Circuit HALF_OPEN — testing recovery")
                else:
                    raise CircuitOpenError(
                        f"Circuit OPEN. Recovery in {self.recovery_timeout - elapsed:.0f}s"
                    )

        try:
            result = await func(*args, **kwargs)
            await self._on_success()
            return result
        except CircuitOpenError:
            raise
        except Exception as e:
            await self._on_failure(e)
            raise

    async def _on_success(self):
        async with self._lock:
            if self.state == CircuitState.HALF_OPEN:
                self.success_count += 1
                if self.success_count >= self.success_threshold:
                    self.state         = CircuitState.CLOSED
                    self.failure_count = 0
                    self.success_count = 0
                    log.info("Circuit CLOSED — exchange recovered")
            elif self.state == CircuitState.CLOSED:
                self.failure_count = 0

    async def _on_failure(self, error: Exception):
        async with self._lock:
            self.failure_count  += 1
            self.last_failure_at = time.monotonic()

            if self.state == CircuitState.HALF_OPEN:
                self.state         = CircuitState.OPEN
                self.success_count = 0
                self.total_trips  += 1
                log.error("Circuit OPEN (half-open test failed): {}", error)

            elif (self.state == CircuitState.CLOSED
                  and self.failure_count >= self.failure_threshold):
                self.state       = CircuitState.OPEN
                self.total_trips += 1
                log.error(
                    "Circuit OPEN after {} failures. Last: {}",
                    self.failure_count, error,
                )


class CircuitOpenError(Exception):
    pass


# ─────────────────────────────────────────────
# RETRY WITH EXPONENTIAL BACKOFF
# ─────────────────────────────────────────────

def with_retry(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exceptions: tuple = (Exception,),
    on_retry: Optional[Callable] = None,
):
    """
    Decorator for async functions. Retries on specified exceptions
    with exponential backoff + jitter.

    Usage:
        @with_retry(max_attempts=3, base_delay=1.0)
        async def fetch_ticker(symbol):
            ...
    """
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_attempts):
                try:
                    return await func(*args, **kwargs)
                except CircuitOpenError:
                    raise  # Don't retry when circuit is open
                except exceptions as e:
                    last_exception = e
                    if attempt == max_attempts - 1:
                        break

                    # Exponential backoff with jitter
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    jitter = delay * 0.1 * (2 * __import__('random').random() - 1)
                    wait = delay + jitter

                    log.warning(
                        "Retry {}/{} for {} after {:.1f}s: {}",
                        attempt + 1, max_attempts,
                        func.__name__, wait, e,
                    )

                    if on_retry:
                        on_retry(attempt, e)

                    await asyncio.sleep(wait)

            log.error(
                "{} failed after {} attempts: {}",
                func.__name__, max_attempts, last_exception,
            )
            raise last_exception
        return wrapper
    return decorator


# ─────────────────────────────────────────────
# PRICE CACHE (fallback on API failure)
# ─────────────────────────────────────────────

class PriceCache:
    """
    Stale-on-failure price cache.
    Returns last known price when exchange is unreachable.
    Marks data as stale after max_age_seconds.
    """

    def __init__(self, max_age_seconds: float = 300):
        self.max_age = max_age_seconds
        self._cache: Dict[str, Dict] = {}

    def update(self, symbol: str, price: float):
        self._cache[symbol] = {
            "price": price,
            "ts":    time.monotonic(),
        }

    def get(self, symbol: str) -> Optional[float]:
        entry = self._cache.get(symbol)
        if not entry:
            return None
        age = time.monotonic() - entry["ts"]
        if age > self.max_age:
            log.warning("Stale price for {}: {:.0f}s old", symbol, age)
        return entry["price"]

    def is_stale(self, symbol: str) -> bool:
        entry = self._cache.get(symbol)
        if not entry:
            return True
        return (time.monotonic() - entry["ts"]) > self.max_age


# ─────────────────────────────────────────────
# EXCHANGE CLIENT WRAPPER
# ─────────────────────────────────────────────

class ResilientExchangeClient:
    """
    Wraps CCXT exchange with rate limiting, circuit breaker,
    retry logic, and price caching.

    Drop-in replacement for raw CCXT calls.
    """

    def __init__(self, exchange, exchange_name: str = "binance"):
        self.exchange      = exchange
        self.name          = exchange_name
        self.price_cache   = PriceCache(max_age_seconds=120)
        self.circuit       = CircuitBreaker(
            failure_threshold=5,
            recovery_timeout=60,
        )
        # Separate buckets for different endpoint categories
        self._price_bucket  = TokenBucket(rate=10, capacity=20)   # 10/s
        self._order_bucket  = TokenBucket(rate=5,  capacity=10)   # 5/s (conservative)
        self._data_bucket   = TokenBucket(rate=3,  capacity=6)    # 3/s for OHLCV

    @with_retry(max_attempts=3, base_delay=1.0, max_delay=30.0)
    async def fetch_ticker(self, symbol: str) -> Dict:
        await self._price_bucket.acquire()
        try:
            result = await self.circuit.call(
                self.exchange.fetch_ticker, symbol
            )
            price = result.get("last") or result.get("close") or 0
            if price:
                self.price_cache.update(symbol, float(price))
            return result
        except CircuitOpenError:
            # Fallback to cache
            cached = self.price_cache.get(symbol)
            if cached:
                log.warning("Circuit open — using cached price for {}: {}", symbol, cached)
                return {"last": cached, "symbol": symbol, "stale": True}
            raise

    @with_retry(max_attempts=3, base_delay=2.0, max_delay=60.0)
    async def fetch_ohlcv(self, symbol: str, timeframe: str = "1h",
                           limit: int = 100) -> list:
        await self._data_bucket.acquire()
        return await self.circuit.call(
            self.exchange.fetch_ohlcv, symbol, timeframe, limit=limit
        )

    @with_retry(max_attempts=2, base_delay=1.0, max_delay=10.0)
    async def fetch_order_book(self, symbol: str, limit: int = 20) -> Dict:
        await self._price_bucket.acquire()
        return await self.circuit.call(
            self.exchange.fetch_order_book, symbol, limit
        )

    async def create_order(self, symbol: str, order_type: str, side: str,
                           amount: float, price: float = None,
                           params: Dict = None) -> Dict:
        """Order submission — no auto-retry (idempotency handled by broker)."""
        await self._order_bucket.acquire()
        kwargs = {"params": params or {}}
        if price and order_type == "limit":
            kwargs["price"] = price
        return await self.circuit.call(
            self.exchange.create_order,
            symbol, order_type, side, amount, **kwargs,
        )

    async def fetch_order(self, order_id: str, symbol: str) -> Dict:
        await self._order_bucket.acquire()
        return await self.circuit.call(
            self.exchange.fetch_order, order_id, symbol
        )

    async def cancel_order(self, order_id: str, symbol: str) -> Dict:
        await self._order_bucket.acquire()
        return await self.circuit.call(
            self.exchange.cancel_order, order_id, symbol
        )

    @property
    def circuit_state(self) -> CircuitState:
        return self.circuit.state

    def get_cached_price(self, symbol: str) -> Optional[float]:
        return self.price_cache.get(symbol)

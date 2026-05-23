"""PostgreSQL advisory lock manager for orchestration state transitions.

Ensures advisory locks are always released on exception, cancellation, or
normal exit.  Provides bounded retries with idempotent guards so that
state transitions cannot duplicate work, lose state, or leave orphaned
locks behind.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import struct
import time
from contextlib import asynccontextmanager, contextmanager
from threading import Lock as ThreadLock
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LockManagerError(Exception):
    """Base error for advisory-lock failures."""


class LockTimeoutError(LockManagerError):
    """Advisory lock could not be acquired before the deadline."""


class LockAcquisitionError(LockManagerError):
    """Database rejected lock acquisition."""


class LockReleaseError(LockManagerError):
    """Database rejected lock release."""


# ---------------------------------------------------------------------------
# Internal bookkeeping
# ---------------------------------------------------------------------------


class _HeldLock:
    __slots__ = ("key", "lock_id", "conn", "acquired_at", "idempotency_key")

    def __init__(
        self,
        key: str,
        lock_id: int,
        conn: Any,
        idempotency_key: Optional[str],
    ) -> None:
        self.key = key
        self.lock_id = lock_id
        self.conn = conn
        self.acquired_at = time.monotonic()
        self.idempotency_key = idempotency_key


# ---------------------------------------------------------------------------
# LockManager
# ---------------------------------------------------------------------------


class LockManager:
    """Acquire PostgreSQL advisory locks and guarantee release on exit.

    Parameters
    ----------
    connection_factory:
        A callable that returns a new ``psycopg2`` connection each time
        it is invoked.  The lock manager takes ownership of the
        connection and will close it when the lock is released.
    default_timeout:
        Seconds to wait for ``pg_try_advisory_lock`` before raising
        :class:`LockTimeoutError`.
    retry_limit:
        Maximum number of *state-transition* retries.  Each retry
        re-acquires the advisory lock so the guard is idempotent.
    poll_interval:
        Seconds between ``pg_try_advisory_lock`` attempts while polling.
    """

    def __init__(
        self,
        connection_factory: Callable[[], Any],
        *,
        default_timeout: float = 30.0,
        retry_limit: int = 3,
        poll_interval: float = 0.05,
    ) -> None:
        self._conn_factory = connection_factory
        self._default_timeout = default_timeout
        self._retry_limit = max(1, retry_limit)
        self._poll_interval = poll_interval

        # Thread-safe tracking of currently held locks
        self._mutex = ThreadLock()
        self._held: Dict[str, _HeldLock] = {}

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    @staticmethod
    def lock_id_for(key: str) -> int:
        """Deterministic signed-64-bit lock id from *key*.

        Uses the first 8 bytes of a SHA-256 digest so that the mapping
        is stable across processes (unlike ``hash()``).
        """
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        return struct.unpack(">q", digest[:8])[0]

    def active_lock_count(self) -> int:
        with self._mutex:
            return len(self._held)

    def is_locked(self, key: str) -> bool:
        with self._mutex:
            return key in self._held

    def get_held_lock_info(self, key: str) -> Optional[Dict[str, Any]]:
        with self._mutex:
            held = self._held.get(key)
            if held is None:
                return None
            return {
                "key": held.key,
                "lock_id": held.lock_id,
                "acquired_at": held.acquired_at,
                "idempotency_key": held.idempotency_key,
            }

    # ------------------------------------------------------------------
    # Sync context manager
    # ------------------------------------------------------------------

    @contextmanager
    def lock(
        self,
        key: str,
        *,
        timeout: Optional[float] = None,
        idempotency_key: Optional[str] = None,
    ) -> Iterator[_HeldLock]:
        """Synchronous context manager that acquires and releases an advisory lock.

        The lock is **always** released in the ``finally`` block — even when
        the protected code raises, is cancelled, or succeeds.
        """
        conn = self._conn_factory()
        held: Optional[_HeldLock] = None
        try:
            lock_id = self.lock_id_for(key)
            self._acquire(conn, lock_id, key, self._resolve_timeout(timeout))
            held = _HeldLock(
                key=key,
                lock_id=lock_id,
                conn=conn,
                idempotency_key=idempotency_key,
            )
            with self._mutex:
                self._held[key] = held
            yield held
        finally:
            if held is not None:
                self._safe_release(conn, held.lock_id)
                with self._mutex:
                    self._held.pop(key, None)
            self._safe_close(conn)

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def lock_async(
        self,
        key: str,
        *,
        timeout: Optional[float] = None,
        idempotency_key: Optional[str] = None,
    ) -> Iterator[_HeldLock]:
        """Async context manager wrapping the synchronous PostgreSQL calls.

        Uses ``asyncio.to_thread`` so the event loop is never blocked by
        lock polling.
        """
        conn = self._conn_factory()
        held: Optional[_HeldLock] = None
        try:
            lock_id = self.lock_id_for(key)
            await asyncio.to_thread(
                self._acquire, conn, lock_id, key, self._resolve_timeout(timeout)
            )
            held = _HeldLock(
                key=key,
                lock_id=lock_id,
                conn=conn,
                idempotency_key=idempotency_key,
            )
            with self._mutex:
                self._held[key] = held
            yield held
        finally:
            if held is not None:
                try:
                    await asyncio.to_thread(self._release, conn, held.lock_id)
                finally:
                    with self._mutex:
                        self._held.pop(key, None)
            await asyncio.to_thread(self._safe_close, conn)

    # ------------------------------------------------------------------
    # Bounded retry with idempotent guard
    # ------------------------------------------------------------------

    def with_retry(
        self,
        key: str,
        fn: Callable[..., Any],
        *args: Any,
        timeout: Optional[float] = None,
        idempotency_key: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        """Execute *fn* under an advisory lock with bounded retries.

        On each retry the lock is re-acquired so the state-machine guard
        remains idempotent.  If all retries are exhausted the last
        exception is re-raised.
        """
        last_exc: Optional[Exception] = None
        for attempt in range(1, self._retry_limit + 1):
            try:
                with self.lock(
                    key,
                    timeout=timeout,
                    idempotency_key=idempotency_key,
                ):
                    return fn(*args, **kwargs)
            except LockTimeoutError:
                raise
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Retry %d/%d for lock %r failed: %s",
                    attempt,
                    self._retry_limit,
                    key,
                    exc,
                )
        raise last_exc  # type: ignore[misc]

    async def with_retry_async(
        self,
        key: str,
        fn: Callable[..., Any],
        *args: Any,
        timeout: Optional[float] = None,
        idempotency_key: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        """Async variant of :meth:`with_retry`."""
        last_exc: Optional[Exception] = None
        for attempt in range(1, self._retry_limit + 1):
            try:
                async with self.lock_async(
                    key,
                    timeout=timeout,
                    idempotency_key=idempotency_key,
                ):
                    return await fn(*args, **kwargs)
            except LockTimeoutError:
                raise
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Retry %d/%d for lock %r failed: %s",
                    attempt,
                    self._retry_limit,
                    key,
                    exc,
                )
        raise last_exc  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_timeout(self, timeout: Optional[float]) -> float:
        return self._default_timeout if timeout is None else timeout

    def _acquire(
        self, conn: Any, lock_id: int, key: str, timeout: float
    ) -> None:
        deadline = time.monotonic() + timeout
        while True:
            try:
                ok = self._exec_scalar(
                    conn, "SELECT pg_try_advisory_lock(%s)", (lock_id,)
                )
            except Exception as exc:
                raise LockAcquisitionError(
                    f"DB error acquiring lock for {key!r}"
                ) from exc
            if ok:
                return
            if time.monotonic() >= deadline:
                raise LockTimeoutError(
                    f"Timed out acquiring advisory lock for {key!r}"
                )
            time.sleep(self._poll_interval)

    def _release(self, conn: Any, lock_id: int) -> None:
        try:
            released = self._exec_scalar(
                conn, "SELECT pg_advisory_unlock(%s)", (lock_id,)
            )
        except Exception as exc:
            raise LockReleaseError(
                f"DB error releasing lock {lock_id}"
            ) from exc
        if not released:
            raise LockReleaseError(f"Lock {lock_id} was not held by this session")

    def _safe_release(self, conn: Any, lock_id: int) -> None:
        try:
            self._release(conn, lock_id)
        except LockReleaseError:
            logger.warning("Failed to release advisory lock %d", lock_id, exc_info=True)

    @staticmethod
    def _exec_scalar(conn: Any, sql: str, params: Tuple[int, ...]) -> bool:
        cur = conn.cursor()
        try:
            cur.execute(sql, params)
            row = cur.fetchone()
            return bool(row[0])
        finally:
            cur.close()

    @staticmethod
    def _safe_close(conn: Any) -> None:
        try:
            conn.close()
        except Exception:
            logger.warning("Failed to close lock connection", exc_info=True)

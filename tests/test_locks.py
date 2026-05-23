"""Tests for the advisory lock manager and engine integration.

Covers: exception-safe release, timeout fail-closed, retry with
idempotency, cancellation, concurrency, and state-machine guards.
"""

from __future__ import annotations

import asyncio
import threading
from typing import List, Optional, Tuple

import pytest

from src.common.locks import (
    LockAcquisitionError,
    LockManager,
    LockManagerError,
    LockReleaseError,
    LockTimeoutError,
)
from src.orchestrator.engine import OrchestrationEngine


# ---------------------------------------------------------------------------
# Fake PostgreSQL connection helpers
# ---------------------------------------------------------------------------


class FakeCursor:
    def __init__(self, conn: "FakeConnection") -> None:
        self._conn = conn
        self._value: Optional[bool] = None
        self.closed = False

    def execute(self, sql: str, params: Tuple[int, ...]) -> None:
        self._conn.calls.append((sql, params))
        if "pg_try_advisory_lock" in sql:
            self._value = self._conn.pop_acquire()
        elif "pg_advisory_unlock" in sql:
            self._value = self._conn.pop_release()
        else:
            raise AssertionError(f"unexpected SQL: {sql}")

    def fetchone(self) -> Tuple[Optional[bool]]:
        return (self._value,)

    def close(self) -> None:
        self.closed = True


class FakeConnection:
    """Simulates a psycopg2 connection with controllable results."""

    def __init__(
        self,
        *,
        acquire_results: Optional[List[Optional[bool]]] = None,
        release_results: Optional[List[Optional[bool]]] = None,
    ) -> None:
        self.acquire_results = list(acquire_results or [True])
        self.release_results = list(release_results or [True])
        self.calls: List[Tuple[str, Tuple[int, ...]]] = []
        self.closed = False

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def close(self) -> None:
        self.closed = True

    def pop_acquire(self) -> Optional[bool]:
        return self.acquire_results.pop(0) if self.acquire_results else False

    def pop_release(self) -> Optional[bool]:
        return self.release_results.pop(0) if self.release_results else True

    @property
    def acquire_count(self) -> int:
        return sum(1 for sql, _ in self.calls if "pg_try_advisory_lock" in sql)

    @property
    def release_count(self) -> int:
        return sum(1 for sql, _ in self.calls if "pg_advisory_unlock" in sql)


def _make_manager(
    conn: FakeConnection,
    *,
    timeout: float = 0.0,
    poll: float = 0.0,
    retry_limit: int = 3,
) -> LockManager:
    return LockManager(
        lambda: conn,
        default_timeout=timeout,
        poll_interval=poll,
        retry_limit=retry_limit,
    )


# ===================================================================
# 1. Basic lock lifecycle
# ===================================================================


class TestLockLifecycle:
    def test_acquire_and_release_on_success(self) -> None:
        conn = FakeConnection()
        mgr = _make_manager(conn)

        with mgr.lock("run:1") as held:
            assert held.key == "run:1"
            assert mgr.is_locked("run:1")
            assert mgr.active_lock_count() == 1

        assert conn.acquire_count == 1
        assert conn.release_count == 1
        assert conn.closed
        assert mgr.active_lock_count() == 0
        assert not mgr.is_locked("run:1")

    def test_lock_id_deterministic_and_signed_64(self) -> None:
        a = LockManager.lock_id_for("run:123")
        b = LockManager.lock_id_for("run:123")
        assert a == b
        assert -(2**63) <= a < 2**63

    def test_different_keys_different_ids(self) -> None:
        assert LockManager.lock_id_for("a") != LockManager.lock_id_for("b")

    def test_get_held_lock_info(self) -> None:
        conn = FakeConnection()
        mgr = _make_manager(conn)

        with mgr.lock("run:1", idempotency_key="abc"):
            info = mgr.get_held_lock_info("run:1")
            assert info is not None
            assert info["key"] == "run:1"
            assert info["idempotency_key"] == "abc"

        assert mgr.get_held_lock_info("run:1") is None


# ===================================================================
# 2. Exception-safe release
# ===================================================================


class TestExceptionSafeRelease:
    def test_lock_released_on_exception(self) -> None:
        conn = FakeConnection()
        mgr = _make_manager(conn)

        with pytest.raises(RuntimeError, match="worker crash"):
            with mgr.lock("run:x"):
                raise RuntimeError("worker crash")

        assert conn.release_count == 1
        assert conn.closed
        assert mgr.active_lock_count() == 0

    def test_lock_released_on_base_exception(self) -> None:
        conn = FakeConnection()
        mgr = _make_manager(conn)

        with pytest.raises(KeyboardInterrupt):
            with mgr.lock("run:kb"):
                raise KeyboardInterrupt

        assert conn.release_count == 1
        assert conn.closed
        assert mgr.active_lock_count() == 0

    def test_release_error_does_not_suppress_original(self) -> None:
        conn = FakeConnection(release_results=[False])
        mgr = _make_manager(conn)

        with pytest.raises(RuntimeError, match="original"):
            with mgr.lock("run:e"):
                raise RuntimeError("original")

        # Release was attempted even though it failed
        assert conn.release_count == 1
        assert mgr.active_lock_count() == 0


# ===================================================================
# 3. Timeout and fail-closed behavior
# ===================================================================


class TestTimeoutFailClosed:
    def test_timeout_raises_without_release(self) -> None:
        conn = FakeConnection(acquire_results=[False, False, False])
        mgr = _make_manager(conn)

        with pytest.raises(LockTimeoutError):
            with mgr.lock("run:busy"):
                pass

        # Lock was never acquired so release should NOT be called
        assert conn.acquire_count >= 1
        assert conn.release_count == 0
        assert conn.closed
        assert mgr.active_lock_count() == 0

    def test_db_error_during_acquire_fails_closed(self) -> None:
        class BrokenConnection(FakeConnection):
            def cursor(self):
                raise ConnectionError("db down")

        mgr = LockManager(lambda: BrokenConnection(), default_timeout=1.0)

        with pytest.raises(LockAcquisitionError):
            with mgr.lock("run:down"):
                pass

        assert mgr.active_lock_count() == 0


# ===================================================================
# 4. Async lock
# ===================================================================


class TestAsyncLock:
    def test_async_acquire_release(self) -> None:
        conn = FakeConnection()
        mgr = _make_manager(conn)

        async def go():
            async with mgr.lock_async("run:a") as held:
                assert held.key == "run:a"
                assert mgr.is_locked("run:a")

        asyncio.run(go())

        assert conn.acquire_count == 1
        assert conn.release_count == 1
        assert conn.closed
        assert mgr.active_lock_count() == 0

    def test_async_releases_on_exception(self) -> None:
        conn = FakeConnection()
        mgr = _make_manager(conn)

        async def fail():
            async with mgr.lock_async("run:a"):
                raise ValueError("transition error")

        with pytest.raises(ValueError, match="transition error"):
            asyncio.run(fail())

        assert conn.release_count == 1
        assert conn.closed
        assert mgr.active_lock_count() == 0

    def test_async_releases_on_cancellation(self) -> None:
        conn = FakeConnection()
        mgr = _make_manager(conn)

        async def cancel_mid_lock():
            async with mgr.lock_async("run:c"):
                raise asyncio.CancelledError("simulated cancel")

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(cancel_mid_lock())

        assert conn.release_count == 1
        assert conn.closed
        assert mgr.active_lock_count() == 0


# ===================================================================
# 5. Bounded retry
# ===================================================================


class TestBoundedRetry:
    def test_retry_succeeds_on_second_attempt(self) -> None:
        mgr = LockManager(
            FakeConnection,
            default_timeout=1.0,
            retry_limit=3,
        )
        call_count = 0

        def flaky():
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise RuntimeError("transient")
            return "ok"

        result = mgr.with_retry("run:r", flaky)
        assert result == "ok"
        assert call_count == 2

    def test_retry_exhausted_raises_last_error(self) -> None:
        mgr = LockManager(
            FakeConnection,
            default_timeout=1.0,
            retry_limit=2,
        )

        def always_fail():
            raise RuntimeError("persistent")

        with pytest.raises(RuntimeError, match="persistent"):
            mgr.with_retry("run:r", always_fail)

    def test_retry_timeout_not_retried(self) -> None:
        mgr = LockManager(
            lambda: FakeConnection(acquire_results=[False]),
            default_timeout=0.0,
            retry_limit=3,
        )

        def noop():
            return "never reached"

        with pytest.raises(LockTimeoutError):
            mgr.with_retry("run:busy", noop)

    def test_async_retry(self) -> None:
        mgr = LockManager(
            FakeConnection,
            default_timeout=1.0,
            retry_limit=3,
        )
        call_count = 0

        async def flaky():
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise RuntimeError("transient")
            return "ok"

        result = asyncio.run(mgr.with_retry_async("run:r", flaky))
        assert result == "ok"
        assert call_count == 2


# ===================================================================
# 6. Concurrency
# ===================================================================


class TestConcurrency:
    def test_concurrent_locks_different_keys(self) -> None:
        results: List[str] = []
        errors: List[Exception] = []

        def worker(key: str) -> None:
            conn = FakeConnection()
            mgr = _make_manager(conn, timeout=1.0)
            try:
                with mgr.lock(key):
                    results.append(key)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(f"run:{i}",)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert len(results) == 10

    def test_lock_id_collision_resistance(self) -> None:
        ids = {LockManager.lock_id_for(f"run:{i}") for i in range(1000)}
        # 1000 distinct keys should produce distinct lock ids
        assert len(ids) == 1000


# ===================================================================
# 7. Engine integration — state machine guard
# ===================================================================


class TestEngineIntegration:
    def _make_engine(self, conn: FakeConnection) -> OrchestrationEngine:
        mgr = LockManager(lambda: conn, default_timeout=1.0)
        engine = OrchestrationEngine(lock_manager=mgr)
        engine.registry.register("test-agent", "worker.processor")
        return engine

    def test_engine_releases_lock_on_success(self) -> None:
        conn = FakeConnection()
        engine = self._make_engine(conn)
        engine.registry.register("test-agent", "worker.processor")

        task = {
            "id": "t1",
            "target_agent": list(engine.registry._agents.keys())[0],
        }
        agent_id = task["target_agent"]

        async def go():
            await engine._execute_task(task)

        asyncio.run(go())

        assert engine.lock_manager.active_lock_count() == 0
        agent = engine.registry.get(agent_id)
        assert agent["status"] in ("paused", "running")

    def test_engine_releases_lock_on_agent_not_found(self) -> None:
        conn = FakeConnection()
        engine = self._make_engine(conn)

        task = {"id": "t2", "target_agent": "nonexistent"}

        async def go():
            await engine._execute_task(task)

        asyncio.run(go())

        assert engine.lock_manager.active_lock_count() == 0

    def test_engine_records_terminal_outcome_on_failure(self) -> None:
        conn = FakeConnection()
        engine = self._make_engine(conn)
        engine.registry.register("fail-agent", "worker.processor")
        engine.agent_timeout = 0  # force timeout

        agent_id = list(engine.registry._agents.keys())[-1]
        task = {"id": "t3", "target_agent": agent_id}

        async def go():
            await engine._execute_task(task)

        asyncio.run(go())

        agent = engine.registry.get(agent_id)
        assert agent is not None
        assert agent["status"] == "failed"
        assert engine.lock_manager.active_lock_count() == 0

    def test_engine_no_lock_manager_still_works(self) -> None:
        engine = OrchestrationEngine()
        engine.registry.register("bare-agent", "worker.processor")

        agent_id = list(engine.registry._agents.keys())[0]
        task = {"id": "t4", "target_agent": agent_id}

        async def go():
            await engine._execute_task(task)

        asyncio.run(go())

        agent = engine.registry.get(agent_id)
        assert agent is not None


# ===================================================================
# 8. Lock hierarchy and error taxonomy
# ===================================================================


class TestErrorTaxonomy:
    def test_all_lock_errors_inherit_from_base(self) -> None:
        assert issubclass(LockTimeoutError, LockManagerError)
        assert issubclass(LockAcquisitionError, LockManagerError)
        assert issubclass(LockReleaseError, LockManagerError)
        assert issubclass(LockManagerError, Exception)

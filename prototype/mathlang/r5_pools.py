"""Independent LLM/Lean process pools for the R5 runner (OI-M2-006).

This module is the *only* place where a backend (LLM provider or Lean
verifier) executes in a child process.  The parent side implements the
existing ``CandidateProvider`` / ``Verifier`` protocols, so ``execute_unit``
and ``run_autoformalization`` are unchanged: the pools are injected at the
same dependency-injection point used by the M2-5 fake E2E tests.

Design invariants
-----------------
* LLM and Lean backends run in **different OS processes**; tests assert the
  two PID sets are disjoint and do not contain the parent PID.
* Every call is a pickled RPC over ``multiprocessing.Queue``.  A response
  carries either a result or a re-raisable exception descriptor, preserving
  the exception *type* because ``execute_unit`` branches on it.
* Scripted fake state stays inside its worker, so a scripted sequence is
  consumed exactly once and in order (pool size 1 for stateful fakes).
* ``install_network_guard`` makes ``socket.connect`` / ``create_connection``
  raise.  IPC uses pipes, so it is unaffected; any real network attempt from
  a worker fails loudly.  This is the in-process equivalent of a disconnection
  for the no-network smoke.

No real or paid endpoint is referenced here.  The only backends constructible
through this module are the deterministic doubles in :mod:`mathlang.r5_fakes`.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import queue
import socket
import traceback
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .autoformalize import Candidate
from .lean_verify import LeanVerificationResult

__all__ = [
    "LLMProcessPool",
    "LeanProcessPool",
    "NetworkAccessDenied",
    "PoolStats",
    "install_network_guard",
]

# ---------------------------------------------------------------------------
# network guard
# ---------------------------------------------------------------------------


class NetworkAccessDenied(RuntimeError):
    """Raised instead of performing any outbound socket operation."""


def install_network_guard() -> None:
    """Disable outbound socket calls in the current process.

    Idempotent.  ``multiprocessing`` on Windows uses named pipes for its
    queues and events, so pool IPC remains functional after the guard is
    installed.
    """

    def blocked(*_args: Any, **_kwargs: Any) -> Any:
        raise NetworkAccessDenied("outbound network access is disabled by R5")

    if getattr(socket, "_r5_network_guard", False):
        return
    socket.socket.connect = blocked  # type: ignore[assignment]
    socket.socket.connect_ex = blocked  # type: ignore[assignment]
    socket.create_connection = blocked  # type: ignore[assignment]
    socket._r5_network_guard = True  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# exception marshalling
# ---------------------------------------------------------------------------

_EXC_TYPES: dict[str, type[BaseException]] = {}


def _register_exc_types() -> None:
    from .lean_verify import LeanEnvironmentError
    from .llm_provider import LLMProviderError, LLMTruncationError
    from .r5_fakes import SimulatedCrash

    for cls in (
        LLMProviderError,
        LLMTruncationError,
        LeanEnvironmentError,
        SimulatedCrash,
        AssertionError,
        ValueError,
        TypeError,
        RuntimeError,
    ):
        _EXC_TYPES[cls.__name__] = cls


def _encode_exception(exc: BaseException) -> dict[str, Any]:
    return {
        "type": type(exc).__name__,
        "module": type(exc).__module__,
        "args": list(exc.args),
        "traceback": traceback.format_exc(),
    }


def _decode_exception(desc: Mapping[str, Any]) -> BaseException:
    if not _EXC_TYPES:
        _register_exc_types()
    cls = _EXC_TYPES.get(str(desc.get("type")))
    args = list(desc.get("args") or [])
    if cls is not None:
        try:
            return cls(*args)
        except Exception:  # noqa: BLE001 - fall back to annotated error
            pass
    return RuntimeError(f"pool worker raised {desc.get('type')}: {args}")


def _decode_item(item: Any) -> Any:
    """Decode a scripted response descriptor into a value or exception."""

    if isinstance(item, Mapping) and item.get("__r5_exception__"):
        return _decode_exception(item)
    return item


# ---------------------------------------------------------------------------
# worker side
# ---------------------------------------------------------------------------


def _build_backend(role: str, spec: Mapping[str, Any]) -> Any:
    if "real" in spec:
        if role == "llm":
            from .local_prover import LocalProver
            return LocalProver(**spec["real"])
        if role == "lean":
            from .lean_verify import LeanVerifier
            return LeanVerifier(**spec["real"])
        raise ValueError(f"unknown pool role: {role!r}")
    from .r5_fakes import FakeLeanVerifier, ScriptedLLM

    if role == "llm":
        return ScriptedLLM(
            [_decode_item(item) for item in spec["responses"]],
            prompt_tokens=int(spec.get("prompt_tokens", 100)),
            completion_tokens=int(spec.get("completion_tokens", 50)),
        )
    if role == "lean":
        return FakeLeanVerifier([_decode_item(item) for item in spec["outcomes"]])
    raise ValueError(f"unknown pool role: {role!r}")


def _worker_loop(
    role: str,
    backend_spec: Mapping[str, Any],
    requests: Any,
    responses: Any,
    network_guard: bool,
    ready: Any,
) -> None:
    """Persistent worker: consume requests until the sentinel is received."""

    if network_guard:
        install_network_guard()
    backend = _build_backend(role, backend_spec)
    ready.set()
    while True:
        try:
            request = requests.get()
        except (EOFError, KeyboardInterrupt):
            return
        if request is None:
            return
        call_id, method, args, kwargs = request
        try:
            if method == "__network_probe__":
                # Prove the guard is active inside THIS worker, not just in
                # the parent.  A real connect would be refused; the guard
                # must intercept it first with NetworkAccessDenied.
                import socket as _s

                refused = False
                try:
                    _s.create_connection(("127.0.0.1", 1), timeout=0.2)
                except NetworkAccessDenied as exc:
                    refused = True
                    detail = str(exc)
                except OSError as exc:
                    detail = f"unexpected OSError: {exc}"
                else:
                    detail = "connection succeeded (guard absent)"
                value = {
                    "pid": os.getpid(),
                    "guard_installed": bool(
                        getattr(_s, "_r5_network_guard", False)
                    ),
                    "connection_refused": refused,
                    "detail": detail,
                }
            else:
                value = getattr(backend, method)(*args, **kwargs)
            if method == "generate":
                usage = dict(getattr(backend, "usage_totals", {}) or {})
                value = {
                    "candidate": value,
                    "usage": usage,
                    "last_finish_reason": getattr(backend, "last_finish_reason", None),
                    "last_prompt_sha256": getattr(backend, "last_prompt_sha256", None),
                }
            responses.put(
                {
                    "call_id": call_id,
                    "ok": True,
                    "result": value,
                    "pid": os.getpid(),
                }
            )
        except BaseException as exc:  # noqa: BLE001 - marshal every failure
            err_payload: dict[str, Any] = {
                "call_id": call_id,
                "ok": False,
                "error": _encode_exception(exc),
                "pid": os.getpid(),
            }
            if method == "generate":
                err_payload["usage"] = dict(getattr(backend, "usage_totals", {}) or {})
                err_payload["last_finish_reason"] = getattr(
                    backend, "last_finish_reason", None
                )
                err_payload["last_prompt_sha256"] = getattr(
                    backend, "last_prompt_sha256", None
                )
            responses.put(err_payload)


@dataclass(frozen=True)
class PoolStats:
    """Auditable process identity for one pool."""

    role: str
    size: int
    worker_pids: tuple[int, ...]
    calls: int
    network_guard: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "size": self.size,
            "worker_pids": list(self.worker_pids),
            "parent_pid": os.getpid(),
            "calls": self.calls,
            "network_guard": self.network_guard,
        }


class _ProcessPoolBase:
    """Small persistent-worker RPC pool shared by the two adapters."""

    ROLE = ""

    def __init__(
        self,
        backend_spec: Mapping[str, Any],
        *,
        size: int = 1,
        network_guard: bool = False,
        timeout: float = 60.0,
    ) -> None:
        if size < 1:
            raise ValueError("pool size must be >= 1")
        self._size = int(size)
        self._guard = bool(network_guard)
        self._timeout = float(timeout)
        self._ids = itertools.count(1)
        self._pending: dict[int, dict[str, Any]] = {}
        self._calls = 0
        self._closed = False
        ctx = mp.get_context("spawn")
        self._requests = ctx.Queue()
        self._responses = ctx.Queue()
        ready_events = [ctx.Event() for _ in range(self._size)]
        self._workers = [
            ctx.Process(
                target=_worker_loop,
                args=(
                    self.ROLE,
                    dict(backend_spec),
                    self._requests,
                    self._responses,
                    self._guard,
                    ready,
                ),
                daemon=True,
                name=f"r5-{self.ROLE}-worker-{index}",
            )
            for index, ready in enumerate(ready_events)
        ]
        for worker in self._workers:
            worker.start()
        for ready in ready_events:
            if not ready.wait(30):
                self._stop(force=True)
                raise RuntimeError(f"{self.ROLE} worker failed to start")

    def _call_raw(self, method: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("pool is closed")
        call_id = next(self._ids)
        self._requests.put((call_id, method, args, kwargs))
        self._calls += 1
        while True:
            response = self._pending.pop(call_id, None)
            if response is None:
                try:
                    incoming = self._responses.get(timeout=self._timeout)
                except queue.Empty as exc:
                    raise RuntimeError(
                        f"{self.ROLE} worker did not respond to {method}"
                    ) from exc
                if incoming["call_id"] == call_id:
                    response = incoming
                else:
                    self._pending[incoming["call_id"]] = incoming
                    continue
            return response

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        response = self._call_raw(method, *args, **kwargs)
        if response["ok"]:
            return response["result"]
        raise _decode_exception(response["error"])

    def stats(self) -> PoolStats:
        return PoolStats(
            role=self.ROLE,
            size=self._size,
            worker_pids=tuple(int(p.pid or 0) for p in self._workers),
            calls=self._calls,
            network_guard=self._guard,
        )

    def _stop(self, *, force: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if not force:
            for _ in self._workers:
                self._requests.put(None)
        for worker in self._workers:
            if worker.is_alive():
                if force:
                    worker.terminate()
                worker.join(timeout=10)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=10)
        for q in (self._requests, self._responses):
            try:
                q.close()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass

    def probe_network_guard(self) -> dict[str, Any]:
        """Ask a worker (not the parent) whether outbound sockets are refused."""

        return self._call("__network_probe__")

    def close(self) -> None:
        self._stop()

    def __enter__(self) -> "_ProcessPoolBase":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class LLMProcessPool(_ProcessPoolBase):
    """CandidateProvider backed by a dedicated LLM worker process(es)."""

    ROLE = "llm"
    name = "pooled_fake_llm"

    def __init__(
        self,
        responses: Sequence[Any] = (),
        *,
        real: Mapping[str, Any] | None = None,
        prompt_tokens: int = 100,
        completion_tokens: int = 50,
        size: int = 1,
        network_guard: bool = False,
    ) -> None:
        if real is not None:
            if responses or size != 1:
                raise ValueError('real backend requires one worker and no scripted data')
            self.name = 'local_prover'
        super().__init__(
            {"real": dict(real)} if real is not None else {
                "responses": list(responses),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            timeout=float(real.get('timeout_sec', 3600)) + 60 if real is not None else 60,
            size=size,
            network_guard=network_guard,
        )
        self.usage_totals: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        self._last_finish_reason: str | None = None
        self._last_prompt_sha256: str | None = None

    @property
    def last_usage(self) -> dict[str, int]:
        return dict(self.usage_totals)

    @property
    def last_finish_reason(self) -> str | None:
        return self._last_finish_reason

    @property
    def last_prompt_sha256(self) -> str | None:
        return self._last_prompt_sha256

    def _sync_meta(self, meta: Mapping[str, Any]) -> None:
        usage = meta.get("usage") or {}
        for key in ("prompt_tokens", "completion_tokens"):
            if key in usage:
                self.usage_totals[key] = int(usage.get(key, 0))
        finish_reason = meta.get("last_finish_reason")
        self._last_finish_reason = (
            finish_reason if isinstance(finish_reason, str) and finish_reason else None
        )
        prompt_sha256 = meta.get("last_prompt_sha256")
        self._last_prompt_sha256 = (
            prompt_sha256 if isinstance(prompt_sha256, str) and prompt_sha256 else None
        )

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> Candidate:
        response = self._call_raw("generate", dict(problem), tuple(diagnostics))
        if not response["ok"]:
            self._sync_meta(response)
            raise _decode_exception(response["error"])
        payload: dict[str, Any] = response["result"]
        self._sync_meta(payload)
        return payload["candidate"]


class LeanProcessPool(_ProcessPoolBase):
    """Verifier backed by a dedicated Lean worker process(es)."""

    ROLE = "lean"
    name = "pooled_fake_lean"
    project_dir = None

    def __init__(
        self,
        outcomes: Sequence[Any] = (),
        *,
        real: Mapping[str, Any] | None = None,
        size: int = 1,
        network_guard: bool = False,
    ) -> None:
        if real is not None:
            if outcomes or size != 1:
                raise ValueError('real backend requires one worker and no scripted data')
            self.name = 'lean'
        super().__init__(
            {"real": dict(real)} if real is not None else {"outcomes": list(outcomes)},
            timeout=float(real.get('timeout_sec', 3600)) + 60 if real is not None else 60,
            size=size,
            network_guard=network_guard,
        )

    def verify(self, source: str, stem: str = "Candidate") -> LeanVerificationResult:
        return self._call("verify", source, stem)

    def find_missing_symbols(self, names: Sequence[str]) -> set[str]:
        return self._call("find_missing_symbols", list(names))

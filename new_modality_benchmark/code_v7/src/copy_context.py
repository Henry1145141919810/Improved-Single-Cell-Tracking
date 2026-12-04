"""Scope frame evidence and replay constraints to the current tracker invocation."""

from contextvars import ContextVar

capture = ContextVar("capture_forward_observations", default=False)
reverse = ContextVar("seeded_reverse_context", default=None)

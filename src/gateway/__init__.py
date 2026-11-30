"""Agent-aware hybrid inference gateway for local and OpenAI-compatible cloud providers.

Includes two-tier Provider/Target topology, 3-level bulkhead admission,
sliding-window Provider RPM pacing with Agent step priority, EWMA TTFT
half-open circuit breaking, prefix/KV-cache-aware routing, runtime backend
registration, and HTTP/SSE cancellation handling.
"""

__version__ = "0.5.0"

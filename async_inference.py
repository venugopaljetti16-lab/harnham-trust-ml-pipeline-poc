"""
Async ML Inference Pipeline
Demonstrates: request queuing, priority routing, batch aggregation,
SLA tracking, and backpressure — Harnham Contract ML Engineer POC.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class RequestPriority(Enum):
    HIGH = "high"       # real-time trust check (blocking user flow)
    MEDIUM = "medium"   # near-real-time (post-action review)
    LOW = "low"         # batch review, non-blocking


class InferenceStatus(Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    DROPPED = "dropped"     # dropped due to backpressure


@dataclass
class InferenceRequest:
    """An ML inference request to the async pipeline."""
    request_id: str
    model_name: str
    features: dict
    priority: RequestPriority = RequestPriority.MEDIUM
    max_latency_ms: float = 500.0   # SLA for this request
    status: InferenceStatus = InferenceStatus.QUEUED
    latency_ms: float = 0.0
    result: Optional[float] = None   # prediction score 0.0–1.0
    sla_met: bool = False

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "model_name": self.model_name,
            "priority": self.priority.value,
            "status": self.status.value,
            "latency_ms": round(self.latency_ms, 2),
            "result": round(self.result, 4) if self.result is not None else None,
            "sla_met": self.sla_met,
            "max_latency_ms": self.max_latency_ms,
        }


@dataclass
class BatchResult:
    """Result of processing a batch of inference requests."""
    batch_id: str
    requests_processed: int
    requests_dropped: int
    avg_latency_ms: float
    sla_violations: int
    model_name: str

    @property
    def sla_compliance_pct(self) -> float:
        total = self.requests_processed + self.requests_dropped
        if total == 0:
            return 100.0
        return (self.requests_processed - self.sla_violations) / total * 100.0


class AsyncInferencePipeline:
    """
    Simulates an asynchronous ML inference pipeline:
    - Priority-based request queuing (HIGH > MEDIUM > LOW)
    - Batch aggregation for efficient GPU/CPU utilisation
    - SLA tracking per request
    - Backpressure: drops LOW priority requests when queue is full
    - Monitoring: per-priority latency, SLA compliance, drop rate
    """

    HIGH_LATENCY_MS = 50.0      # simulated latency per priority tier
    MEDIUM_LATENCY_MS = 150.0
    LOW_LATENCY_MS = 400.0
    MAX_QUEUE_SIZE = 100

    def __init__(self, model_name: str, batch_size: int = 10):
        self.model_name = model_name
        self.batch_size = batch_size
        self._queue: list[InferenceRequest] = []
        self._completed: list[InferenceRequest] = []
        self._batch_counter = 0

    def _simulated_latency(self, req: InferenceRequest) -> float:
        base = {
            RequestPriority.HIGH: self.HIGH_LATENCY_MS,
            RequestPriority.MEDIUM: self.MEDIUM_LATENCY_MS,
            RequestPriority.LOW: self.LOW_LATENCY_MS,
        }[req.priority]
        # Simulate slight variance based on feature count
        return base + len(req.features) * 0.5

    def _mock_prediction(self, features: dict) -> float:
        """Deterministic mock: average of numeric feature values, clamped to [0,1]."""
        vals = [v for v in features.values() if isinstance(v, (int, float))]
        if not vals:
            return 0.5
        return min(1.0, max(0.0, sum(vals) / len(vals)))

    def enqueue(self, request: InferenceRequest) -> bool:
        """Add request to queue. Returns False if dropped due to backpressure."""
        if len(self._queue) >= self.MAX_QUEUE_SIZE:
            if request.priority == RequestPriority.LOW:
                request.status = InferenceStatus.DROPPED
                self._completed.append(request)
                return False
        self._queue.append(request)
        return True

    def _sort_queue(self) -> None:
        priority_order = {
            RequestPriority.HIGH: 0,
            RequestPriority.MEDIUM: 1,
            RequestPriority.LOW: 2,
        }
        self._queue.sort(key=lambda r: priority_order[r.priority])

    def process_batch(self) -> BatchResult:
        """Process up to batch_size requests in priority order."""
        self._sort_queue()
        batch = self._queue[: self.batch_size]
        self._queue = self._queue[self.batch_size:]

        self._batch_counter += 1
        sla_violations = 0
        latencies: list[float] = []

        for req in batch:
            req.status = InferenceStatus.PROCESSING
            latency = self._simulated_latency(req)
            req.latency_ms = latency
            req.result = self._mock_prediction(req.features)
            req.status = InferenceStatus.COMPLETED
            req.sla_met = latency <= req.max_latency_ms
            if not req.sla_met:
                sla_violations += 1
            latencies.append(latency)
            self._completed.append(req)

        dropped_in_this_batch = sum(1 for r in self._completed if r.status == InferenceStatus.DROPPED)

        return BatchResult(
            batch_id=f"batch-{self._batch_counter:04d}",
            requests_processed=len(batch),
            requests_dropped=dropped_in_this_batch,
            avg_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
            sla_violations=sla_violations,
            model_name=self.model_name,
        )

    def flush(self) -> list[BatchResult]:
        """Process all remaining queued requests."""
        results = []
        while self._queue:
            results.append(self.process_batch())
        return results

    def get_queue_depth(self) -> int:
        return len(self._queue)

    def get_completed(self) -> list[InferenceRequest]:
        return list(self._completed)

    def sla_compliance_summary(self) -> dict:
        done = [r for r in self._completed if r.status == InferenceStatus.COMPLETED]
        if not done:
            return {"total": 0, "sla_met": 0, "compliance_pct": 100.0}
        met = sum(1 for r in done if r.sla_met)
        return {
            "total": len(done),
            "sla_met": met,
            "compliance_pct": round(met / len(done) * 100, 1),
        }

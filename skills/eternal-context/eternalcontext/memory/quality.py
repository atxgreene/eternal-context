"""Quality monitoring — tracks retrieval precision, fidelity, and latency."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .store import MemoryStore

logger = logging.getLogger("eternalcontext.quality")


@dataclass
class QualityAlert:
    metric: str
    value: float
    threshold: float
    message: str


class QualityMonitor:
    """Monitors memory system quality and generates alerts."""

    def __init__(
        self,
        store: MemoryStore,
        min_precision: float = 0.85,
        min_fidelity: float = 0.95,
        max_latency_ms: float = 10.0,
    ):
        self.store = store
        self.min_precision = min_precision
        self.min_fidelity = min_fidelity
        self.max_latency_ms = max_latency_ms

    async def is_healthy(self) -> bool:
        """Check if all quality metrics are within thresholds."""
        alerts = await self.get_alerts()
        return len(alerts) == 0

    async def get_alerts(self) -> list[QualityAlert]:
        """Check quality metrics and return any threshold violations."""
        avgs = await self.store.get_quality_averages(window=100)
        alerts = []

        if avgs["precision"] > 0 and avgs["precision"] < self.min_precision:
            alerts.append(QualityAlert(
                metric="precision",
                value=avgs["precision"],
                threshold=self.min_precision,
                message=f"Retrieval precision {avgs['precision']:.3f} below threshold {self.min_precision}",
            ))

        if avgs["fidelity"] > 0 and avgs["fidelity"] < self.min_fidelity:
            alerts.append(QualityAlert(
                metric="fidelity",
                value=avgs["fidelity"],
                threshold=self.min_fidelity,
                message=f"Compression fidelity {avgs['fidelity']:.3f} below threshold {self.min_fidelity}",
            ))

        if avgs["latency_ms"] > 0 and avgs["latency_ms"] > self.max_latency_ms:
            alerts.append(QualityAlert(
                metric="latency",
                value=avgs["latency_ms"],
                threshold=self.max_latency_ms,
                message=f"Retrieval latency {avgs['latency_ms']:.1f}ms exceeds threshold {self.max_latency_ms}ms",
            ))

        return alerts

    async def get_report(self) -> str:
        """Generate a human-readable quality report."""
        avgs = await self.store.get_quality_averages()
        alerts = await self.get_alerts()

        lines = ["Quality Report:"]
        lines.append(f"  Precision:  {avgs['precision']:.3f} (min: {self.min_precision})")
        lines.append(f"  Fidelity:   {avgs['fidelity']:.3f} (min: {self.min_fidelity})")
        lines.append(f"  Latency:    {avgs['latency_ms']:.1f}ms (max: {self.max_latency_ms}ms)")

        if alerts:
            lines.append(f"\n  Alerts ({len(alerts)}):")
            for alert in alerts:
                lines.append(f"    WARN: {alert.message}")
        else:
            lines.append("\n  Status: All metrics healthy")

        return "\n".join(lines)

    @staticmethod
    def adaptive_compression_ratio(importance: float) -> float:
        """Suggest compression ratio based on content importance.

        High importance → gentle compression (2x)
        Low importance → aggressive compression (7.6x)
        """
        if importance > 0.8:
            return 2.0
        elif importance > 0.5:
            return 5.0
        else:
            return 7.6

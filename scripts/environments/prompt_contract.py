"""Keep reviewed measurement requests separate from deterministic delivery text."""

import re
from dataclasses import dataclass

from .delivery_contract import DeliveryContract, join_delivery
from .framing_rules import FramingScope, request_rejection

METRICS_SLOT = "[[METRICS]]"
_METRICS = re.escape(METRICS_SLOT)
_METRIC_TOKEN = re.compile(rf"(?<!\w){_METRICS}(?!\w)")
_OMIT_METRICS = re.compile(
    rf"\b(?:ignore|omit|drop|skip|exclude|disregard|do not (?:calculate|compute|report|measure))"
    rf"\s+(?:\w+\s+){{0,2}}{_METRICS}",
    re.I,
)


@dataclass(frozen=True)
class PromptContract:
    template: str
    metrics: tuple[str, ...]
    delivery: DeliveryContract
    scope: FramingScope

    def rejection(self, draft):
        """Return a hard failure before the measurement prose goes to review."""
        if draft.count(METRICS_SLOT) != 1 or not _METRIC_TOKEN.search(draft):
            return "expected exactly one metric placeholder"
        if _OMIT_METRICS.search(draft):
            return "metric omission"
        if re.search(rf"\bthe following\b[ :]+{_METRICS}", draft, re.I):
            return "introduce measurements as part of the sentence"
        wording = draft.replace(METRICS_SLOT, "")
        if self.scope.metrics.search(wording):
            return "metric outside placeholder"
        return request_rejection(self.scope, wording)

    def request(self, draft):
        if len(self.metrics) < 2:
            metrics = self.metrics[0]
        else:
            metrics = f"{', '.join(self.metrics[:-1])} and {self.metrics[-1]}"
        return draft.replace(METRICS_SLOT, metrics)

    @property
    def original_request(self):
        return self.request(f"{self.scope.source}\n\nRequested: {METRICS_SLOT}.")

    def prompt(self, request, *, request_only, delivery=None, placement="after"):
        return request if request_only else join_delivery(request, delivery or self.delivery.fallback, placement)

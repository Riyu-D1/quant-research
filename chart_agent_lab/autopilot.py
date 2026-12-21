"""Public convenience re-export of Chart Agent Lab v8 Autopilot Desk."""
from .backend.autopilot import (
    AutopilotDesk,
    PromotionGateResult,
    evaluate_promotion_gate,
)

__all__ = [
    "AutopilotDesk",
    "PromotionGateResult",
    "evaluate_promotion_gate",
]

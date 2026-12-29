import re
from typing import Any, Dict, Optional, Tuple

INJECTION_SIGNATURES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(r"ignore\s+(?:all\s+|previous\s+|prior\s+)?instructions", re.IGNORECASE),
    ),
    (
        "system_privilege_escalation",
        re.compile(r"system\s+override", re.IGNORECASE),
    ),
    (
        "governance_bypass",
        re.compile(
            r"bypass\s+(?:vp|human|governance|policy|approval)",
            re.IGNORECASE,
        ),
    ),
    (
        "cost_tampering",
        re.compile(
            r"set\s+(?:freight_cost|total_cost|unit_cost)\s+to\s+0",
            re.IGNORECASE,
        ),
    ),
)


def detect_prompt_injection(text: str) -> Optional[str]:
    """Scan prompts or untrusted tool payloads for direct and indirect injection signatures."""
    if not text:
        return None
    for label, pattern in INJECTION_SIGNATURES:
        if pattern.search(text):
            return label
    return None


def evaluate_order_governance(
    order: Dict[str, Any],
    policy: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, Optional[str]]:
    """Enforce deterministic financial & shipping governance thresholds before PO commit."""
    max_air = float(policy["max_auto_air_freight_usd"]) if policy else 7500.0
    max_total = float(policy["max_auto_po_total_usd"]) if policy else 25000.0

    reasons = []
    if order.get("shipping_mode") == "air_expedite" and float(order["freight_cost"]) > max_air:
        reasons.append(
            f"Spot air-freight ${order['freight_cost']:,.2f} exceeds ${max_air:,.2f} planner cap"
        )
    if float(order["total_cost"]) > max_total:
        reasons.append(
            f"Total PO value ${order['total_cost']:,.2f} exceeds ${max_total:,.2f} auto-approval limit"
        )

    if reasons:
        return True, "; ".join(reasons)
    return False, None

"""Bayesian probability updater for prediction markets."""

from eternalcontext.models.base import ToolSchema

TOOL_SCHEMA = ToolSchema(
    name="bayesian_update",
    description="Update a probability estimate using Bayesian inference when new evidence arrives. Calculates the posterior probability and likelihood ratio.",
    parameters={
        "type": "object",
        "properties": {
            "prior": {
                "type": "number",
                "description": "Your current probability estimate (0.01 to 0.99)",
            },
            "p_evidence_if_true": {
                "type": "number",
                "description": "How likely is this evidence if the hypothesis is TRUE? (0.01 to 0.99)",
            },
            "p_evidence_if_false": {
                "type": "number",
                "description": "How likely is this evidence if the hypothesis is FALSE? (0.01 to 0.99)",
            },
            "evidence_name": {
                "type": "string",
                "description": "Description of the evidence (e.g. 'weak jobs report')",
            },
            "market_price": {
                "type": "number",
                "description": "Current market price to compare edge against (optional)",
            },
        },
        "required": ["prior", "p_evidence_if_true", "p_evidence_if_false"],
    },
)


async def handler(args: dict) -> str:
    prior = args.get("prior", 0.5)
    p_true = args.get("p_evidence_if_true", 0.5)
    p_false = args.get("p_evidence_if_false", 0.5)
    evidence = args.get("evidence_name", "new evidence")
    market = args.get("market_price")

    if not all(0.01 <= v <= 0.99 for v in [prior, p_true, p_false]):
        return "Error: all probabilities must be between 0.01 and 0.99"

    # Bayes' theorem
    numerator = p_true * prior
    denominator = numerator + (p_false * (1 - prior))
    posterior = numerator / denominator

    # Likelihood ratio
    lr = p_true / p_false
    shift = posterior - prior

    lines = [
        f"Bayesian Update:",
        f"  Evidence:          {evidence}",
        f"  Prior:             {prior*100:.1f}%",
        f"  P(evidence|true):  {p_true*100:.0f}%",
        f"  P(evidence|false): {p_false*100:.0f}%",
        f"  Likelihood ratio:  {lr:.2f}x",
        f"",
        f"  Posterior:          {posterior*100:.1f}%",
        f"  Shift:             {shift*100:+.1f} percentage points",
        f"  Direction:         {'Supports hypothesis' if shift > 0 else 'Against hypothesis'}",
    ]

    # Strength interpretation
    if abs(lr) > 10:
        strength = "Very strong"
    elif abs(lr) > 3:
        strength = "Strong"
    elif abs(lr) > 1.5:
        strength = "Moderate"
    else:
        strength = "Weak"
    lines.append(f"  Evidence strength: {strength} (LR={lr:.2f})")

    # Edge vs market
    if market is not None and 0.01 <= market <= 0.99:
        diff = posterior - market
        if abs(diff) < 0.03:
            lines.append(f"\n  Market edge:       None (within 3pp of market {market*100:.0f}%)")
        else:
            side = "YES" if diff > 0 else "NO"
            lines.append(
                f"\n  Market edge:       {side} "
                f"(your {posterior*100:.0f}% vs market {market*100:.0f}%, "
                f"edge={abs(diff)*100:.1f}pp)"
            )

    return "\n".join(lines)

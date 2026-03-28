"""Kelly Criterion position sizer for prediction markets."""

from eternalcontext.models.base import ToolSchema

TOOL_SCHEMA = ToolSchema(
    name="kelly_criterion",
    description="Calculate optimal bet size using the Kelly Criterion. Determines what fraction of your bankroll to risk on a prediction market trade.",
    parameters={
        "type": "object",
        "properties": {
            "bankroll": {
                "type": "number",
                "description": "Total available capital",
            },
            "market_price": {
                "type": "number",
                "description": "Current YES price (0.01 to 0.99)",
            },
            "your_probability": {
                "type": "number",
                "description": "Your estimated true probability (0.01 to 0.99)",
            },
            "kelly_fraction": {
                "type": "number",
                "description": "Kelly fraction to use (0.25 = quarter Kelly, recommended)",
            },
            "max_bet_pct": {
                "type": "number",
                "description": "Hard cap per position as fraction of bankroll (default 0.05 = 5%)",
            },
        },
        "required": ["bankroll", "market_price", "your_probability"],
    },
)


async def handler(args: dict) -> str:
    bankroll = args.get("bankroll", 0)
    price = args.get("market_price", 0)
    prob = args.get("your_probability", 0)
    fraction = args.get("kelly_fraction", 0.25)
    max_pct = args.get("max_bet_pct", 0.05)

    if bankroll <= 0:
        return "Error: bankroll must be positive"
    if not (0.01 <= price <= 0.99) or not (0.01 <= prob <= 0.99):
        return "Error: price and probability must be between 0.01 and 0.99"

    # Kelly calculation for YES side
    b = (1 - price) / price  # Net odds
    q = 1 - prob
    full_kelly = (prob * b - q) / b

    # Check NO side if YES has no edge
    side = "YES"
    if full_kelly <= 0:
        no_price = 1 - price
        no_prob = 1 - prob
        no_b = (1 - no_price) / no_price
        no_kelly = (no_prob * no_b - prob) / no_b
        if no_kelly > 0:
            full_kelly = no_kelly
            price = no_price
            b = no_b
            side = "NO"
        else:
            return (
                f"Kelly Analysis:\n"
                f"  No edge on either side.\n"
                f"  Market price {args['market_price']:.2f} is fair at your {prob*100:.0f}% estimate.\n"
                f"  Recommendation: NO BET"
            )

    # Apply fraction and cap
    adjusted = full_kelly * fraction
    adjusted = min(adjusted, max_pct)
    bet = round(bankroll * adjusted, 2)
    contracts = int(bet / price)
    max_profit = round(contracts * (1 - price), 2)

    lines = [
        f"Kelly Criterion Analysis:",
        f"  Side:             {side}",
        f"  Contract price:   {price:.2f}",
        f"  Net odds:         {b:.2f}x",
        f"  Your probability: {prob*100:.0f}%",
        f"",
        f"  Full Kelly:       {full_kelly*100:.1f}% of bankroll",
        f"  {fraction:.0%} Kelly:       {adjusted*100:.1f}% of bankroll",
        f"  Hard cap:         {max_pct*100:.0f}%",
        f"",
        f"  Recommended bet:  ${bet:.2f}",
        f"  Contracts:        {contracts}",
        f"  Max profit:       ${max_profit:.2f}",
        f"  Max loss:         ${bet:.2f}",
        f"  Risk/reward:      {max_profit/max(bet,0.01):.1f}x",
    ]

    return "\n".join(lines)

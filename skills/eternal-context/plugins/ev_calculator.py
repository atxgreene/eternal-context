"""Expected Value Calculator for prediction markets."""

from eternalcontext.models.base import ToolSchema

TOOL_SCHEMA = ToolSchema(
    name="ev_calculator",
    description="Calculate the Expected Value of a prediction market bet. Determines if a trade is +EV or -EV based on your probability estimate vs market price.",
    parameters={
        "type": "object",
        "properties": {
            "market_price": {
                "type": "number",
                "description": "Current YES price (0.01 to 0.99)",
            },
            "your_probability": {
                "type": "number",
                "description": "Your estimated true probability (0.01 to 0.99)",
            },
            "position_size": {
                "type": "number",
                "description": "Number of contracts to buy (default 100)",
            },
        },
        "required": ["market_price", "your_probability"],
    },
)


async def handler(args: dict) -> str:
    price = args.get("market_price", 0)
    prob = args.get("your_probability", 0)
    size = args.get("position_size", 100)

    if not (0.01 <= price <= 0.99) or not (0.01 <= prob <= 0.99):
        return "Error: price and probability must be between 0.01 and 0.99"

    payout = 1.0 - price
    ev = (prob * payout) - ((1 - prob) * price)
    roi = ev / price * 100
    edge = prob - price

    # Position analysis
    cost = size * price
    expected_profit = size * ev
    max_profit = size * payout
    max_loss = cost

    lines = [
        f"Expected Value Analysis:",
        f"  Market price:     {price:.2f} (implies {price*100:.0f}% probability)",
        f"  Your estimate:    {prob*100:.0f}%",
        f"  Edge:             {edge*100:+.1f} percentage points",
        f"  EV per contract:  ${ev:+.4f}",
        f"  ROI:              {roi:+.1f}%",
        f"  Verdict:          {'BUY (positive EV)' if ev > 0 else 'SKIP (negative EV)'}",
        f"",
        f"  Position ({size} contracts):",
        f"    Cost:           ${cost:.2f}",
        f"    Expected P&L:   ${expected_profit:+.2f}",
        f"    Max profit:     ${max_profit:.2f}",
        f"    Max loss:       ${max_loss:.2f}",
    ]

    if ev > 0:
        lines.append(f"\n  Edge exists: market underprices this outcome by {edge*100:.1f}pp")
    else:
        lines.append(f"\n  No edge: market overprices this outcome by {abs(edge)*100:.1f}pp")

    return "\n".join(lines)

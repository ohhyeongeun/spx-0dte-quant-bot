"""SPX 0DTE Vertical Credit Spread Quant Bot.

Open-source reference implementation based on the specification published by 최하영:
https://arca.live/b/stock/191772600?category=Docs&p=1
"""

from spx_0dte_bot.config import StrategyConfig
from spx_0dte_bot.models import (
    Bar15m,
    Direction,
    ExitReason,
    MacroEventType,
    OptionQuote,
    Position,
    SignalStage,
    VerticalSpreadCandidate,
)

__all__ = [
    "Bar15m",
    "Direction",
    "ExitReason",
    "MacroEventType",
    "OptionQuote",
    "Position",
    "SignalStage",
    "StrategyConfig",
    "VerticalSpreadCandidate",
]

__version__ = "0.1.0"

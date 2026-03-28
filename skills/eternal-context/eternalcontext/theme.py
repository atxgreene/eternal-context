"""Mnemosyne theme -- the Owl of Memory. ASCII art, colors, and personality."""

from __future__ import annotations

# ANSI color codes
DIM = "\033[2m"
BOLD = "\033[1m"
CYAN = "\033[36m"
MAGENTA = "\033[35m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
BLUE = "\033[34m"
RED = "\033[31m"
WHITE = "\033[37m"
RESET = "\033[0m"

OWL_BANNER = f"""{MAGENTA}
                 ___
                (o o)
               (  V  )
              /--m-m--\\
             /  {CYAN}MNEMOSYNE{MAGENTA}  \\
            |  {DIM}Owl of Memory{RESET}{MAGENTA} |
             \\___________/
{RESET}"""

OWL_SMALL = f"{MAGENTA}(o.o){RESET}"

OWL_THINKING = f"""{DIM}
        ___
       (o.o)  ...
      (  >  )
     /--m-m--\\{RESET}"""

OWL_HAPPY = f"""{MAGENTA}
        ___
       (^.^)
      (  V  )
     /--m-m--\\{RESET}"""

OWL_ALERT = f"""{YELLOW}
        ___
       (O.O)  !
      (  V  )
     /--m-m--\\{RESET}"""

STARTUP_BANNER = f"""
{MAGENTA}================================================================{RESET}
{OWL_BANNER}
{CYAN}  Mnemosyne{RESET} {DIM}v0.2.0{RESET} -- {WHITE}The owl remembers everything.{RESET}
{DIM}  Near-sentient hybrid AI with infinite persistent memory{RESET}
{MAGENTA}================================================================{RESET}
"""

ONBOARDING_WELCOME = f"""
{MAGENTA}================================================================{RESET}
{OWL_BANNER}
{CYAN}{BOLD}  Welcome to Mnemosyne{RESET}
{WHITE}  The Owl of Memory -- she never forgets.{RESET}

{DIM}  Mnemosyne was the Greek Titan goddess of memory,
  mother of the nine Muses. In the underworld, those
  who drank from her river gained omniscience.

  Your owl learns from every conversation, reflects on
  what she's learned, and wakes each session remembering
  everything from before.{RESET}
{MAGENTA}================================================================{RESET}

{YELLOW}  Let's set up your owl.{RESET}
"""

GOODBYE = f"""
{DIM}  The owl rests, but remembers...{RESET}
{OWL_SMALL} {CYAN}Goodbye. Your memories are safe.{RESET}
"""

SESSION_WAKE = f"""
{OWL_SMALL} {CYAN}The owl awakens, memories intact.{RESET}
"""

REFLECTION_MSG = f"{OWL_SMALL} {DIM}reflecting on what was learned...{RESET}"

FIRST_RUN_MARKER = ".mnemosyne_initialized"


def styled(text: str, style: str = "") -> str:
    """Apply ANSI styling to text."""
    return f"{style}{text}{RESET}" if style else text


def header(text: str) -> str:
    return f"\n{CYAN}{BOLD}  {text}{RESET}\n"


def success(text: str) -> str:
    return f"  {GREEN}+{RESET} {text}"


def warning(text: str) -> str:
    return f"  {YELLOW}!{RESET} {text}"


def error(text: str) -> str:
    return f"  {RED}x{RESET} {text}"


def info(text: str) -> str:
    return f"  {DIM}{text}{RESET}"


def prompt_arrow() -> str:
    return f"{MAGENTA}>{RESET} "

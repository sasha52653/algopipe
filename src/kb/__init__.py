"""The research knowledge base: every run's and validation's results, the proposals behind them, and analyst notes,
growing across campaigns. Models read it only through a View that hides every result from windows that judge them.

  store     KB: the SQLite file and its sync from the governance registries, run folders and pilot logs
  view      View: visible windows, the digest that goes into prompts, prior ideas for the same-idea rule
  analyst   an analyst model writes notes into the knowledge base (scoped to what it saw)

  python -m kb sync|stats|digest|analyze --config pilots/hl_pilot_1.json
"""
from .store import KB
from .view import View, windows_for

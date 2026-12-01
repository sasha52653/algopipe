"""Pilot of the LLM strategy search: one model proposes strategies in bt's language, bt measures them on a development
window (shown to the model), and a frozen validation on later windows and another exchange judges the ones that pass
a gate (never shown to the model). A random proposer run through the same gates is the baseline.

  catalog    the strategy language as the model sees it (generated from bt's code)
  llm        OpenRouter client (key from OPENROUTER_API_KEY or a chmod-600 key file)
  proposers  LLM (one strategy per call, one repair), random baseline, scripted (tests)
  loop       the loop, governance checks, logging, resume, audit
  report     what a run tells us, and model vs baseline
"""

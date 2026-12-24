#!/bin/bash
# The user's last step: checks the key, the account and the money, then asks for the word START.
cd "$HOME/algopipe-live/code/live" && exec "$HOME/algopipe-live/venv/bin/python" run.py arm "$HOME/algopipe-live/modelc-live"

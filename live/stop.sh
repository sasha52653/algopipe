#!/bin/bash
# Closes every position of the live bot within a minute or two and leaves it off.
cd "$HOME/algopipe-live/code/live" && exec "$HOME/algopipe-live/venv/bin/python" run.py flatten "$HOME/algopipe-live/modelc-live"

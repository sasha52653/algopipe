#!/bin/sh
# One paper-test step: install deps, run, commit the updated ledger.
set -e
cd "$(dirname "$0")"
pip install -q --break-system-packages -r requirements.txt 2>/dev/null || pip install -q -r requirements.txt
python3 paper.py
git add state README.md
git -c user.name="hl-paper bot" -c user.email="hl-paper@users.noreply.github.com" commit -q -m "paper step $(date -u +%Y-%m-%dT%H:%MZ)" || echo "nothing to commit"
git push -q

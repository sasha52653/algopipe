#!/bin/bash
# Waits for the download to finish, then builds the account tables into the research store, snapshots it and runs the screen.
set -u
A=~/algopipe-research/hl_accounts; ST=/home/sasha/algopipe-research/btstore; cd ~/algopipe-import
while pgrep -f "hl_accounts/download.py" > /dev/null; do sleep 60; done
echo "$(date -u +%H:%M) download finished"; tail -2 $A/download.log
PYTHONPATH=src ~/algopipe/.venv/bin/python research/hl_accounts/build.py $A/days $ST || exit 1
PYTHONPATH=src ~/algopipe/.venv/bin/python -c "
from bt.data.store import Store; from bt.data import snapshot as S
print(S.create(Store('$ST'), 'research-20261211-hlacct', note='account-level Hyperliquid positioning (hl_acct, hl_aflow, hl_conc)').get('id'))" || exit 1
PYTHONPATH=src ~/algopipe/.venv/bin/python research/hl_accounts/screen.py pilots/council_acct_1.json $A/screen.json 4h 1h 1d
echo "$(date -u +%H:%M) done"

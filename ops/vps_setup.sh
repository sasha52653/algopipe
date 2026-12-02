#!/usr/bin/env bash
# One-time setup of the data store and the scheduled Hyperliquid collector on the VPS.
#   git clone https://github.com/sasha52653/algopipe.git ~/algopipe && bash ~/algopipe/ops/vps_setup.sh
# Re-running is safe (after a git pull, run it again). Needs Python 3.11+ with the venv module.
# Hyperliquid's API keeps only its latest 5,000 bars per interval (1m: 3.5 days, 1h: 208 days),
# so intraday history exists only if this collector keeps running.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
STORE="${BT_STORE:-$HOME/algopipe-store}"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "Python 3.11+ is required, found " + sys.version.split()[0])'
python3 -m venv "$REPO/.venv"
"$REPO/.venv/bin/pip" install -q --upgrade pip
# pinned versions (the ones the tests ran on); fall back to the open ranges if this Python cannot install them
"$REPO/.venv/bin/pip" install -q -c "$REPO/ops/constraints.txt" -e "$REPO[models]" \
  || { echo "WARNING: pinned versions not installable here, installing unpinned"; "$REPO/.venv/bin/pip" install -q -e "$REPO[models]"; }
BT_STORE="$STORE" "$REPO/.venv/bin/bt" data status >/dev/null     # fails here, not at 3am, if the install is broken
mkdir -p "$STORE/logs"
# two locks: funding (which a full-history backfill can hold for hours) and everything else. Jobs wait for their lock
# (up to 50 min) and queue up; no two jobs ever write the same table at once.
BT="BT_STORE=$STORE flock -w 3000 $STORE/.sync.lock $REPO/.venv/bin/bt data sync --source hyperliquid_api"
BF="BT_STORE=$STORE flock -w 3000 $STORE/.funding.lock $REPO/.venv/bin/bt data sync --source hyperliquid_api"
CRON=$(cat <<CRONEOF
# >>> algopipe collector >>>
7 * * * *    $BT --tables asset_ctx,bars --bar 1h >> $STORE/logs/sync_1h.log 2>&1
12 * * * *   $BF --tables funding >> $STORE/logs/sync_funding.log 2>&1
22 */4 * * * $BT --tables bars,book_snapshots --bar 4h >> $STORE/logs/sync_4h.log 2>&1
37 */6 * * * $BT --tables bars --bar 1m >> $STORE/logs/sync_1m.log 2>&1
52 0 * * *   $BT --tables instruments >> $STORE/logs/sync_meta.log 2>&1
57 * * * *   if BT_STORE=$STORE $REPO/.venv/bin/bt data status --max-age-hours 13 --max-age instruments=30 > $STORE/status.json 2>&1; then rm -f $STORE/STALE.json; else cp $STORE/status.json $STORE/STALE.json; fi
# <<< algopipe collector <<<
CRONEOF
)
( { crontab -l 2>/dev/null || true; } | sed '/# >>> algopipe collector >>>/,/# <<< algopipe collector <<</d'; echo "$CRON" ) | crontab -   # no crontab yet is fine
echo "store: $STORE"; echo "cron installed:"; crontab -l | sed -n '/algopipe collector >>>/,/algopipe collector <<</p'
# first fill, in the background: minute bars first (they expire soonest), then the rest; the full funding history
# (a few hours; resumes where it stopped if interrupted) runs beside it under the funding lock
if [ "${SKIP_FIRST_FILL:-0}" != "1" ]; then
  S="BT_STORE=$STORE flock -w 3000 $STORE/.sync.lock $REPO/.venv/bin/bt data sync --source hyperliquid_api"
  F="BT_STORE=$STORE flock -w 3000 $STORE/.funding.lock $REPO/.venv/bin/bt data sync --source hyperliquid_api"
  nohup bash -c "$S --tables instruments,asset_ctx,bars --bar 1m; $S --tables bars --bar 1h; $S --tables bars,book_snapshots --bar 4h" >> "$STORE/logs/first_fill.log" 2>&1 &
  nohup bash -c "$F --tables funding --since 2023-05-01" >> "$STORE/logs/funding_backfill.log" 2>&1 &
  echo "first fill started in the background: tail -f $STORE/logs/first_fill.log $STORE/logs/funding_backfill.log"
fi
grep -q BT_GOVERNANCE "$REPO/.venv/bin/activate" || printf '\nexport BT_GOVERNANCE=$HOME/algopipe-runs\nexport BT_RUNS=$HOME/algopipe-runs\n' >> "$REPO/.venv/bin/activate"
echo "check any time:  BT_STORE=$STORE $REPO/.venv/bin/bt data status"

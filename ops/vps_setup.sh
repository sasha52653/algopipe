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
"$REPO/.venv/bin/pip" install -q -c "$REPO/ops/constraints.txt" -e "$REPO" \
  || { echo "WARNING: pinned versions not installable here, installing unpinned"; "$REPO/.venv/bin/pip" install -q -e "$REPO"; }
BT_STORE="$STORE" "$REPO/.venv/bin/bt" data status >/dev/null     # fails here, not at 3am, if the install is broken
mkdir -p "$STORE/logs"
# every job waits for the lock (up to 50 min), so jobs queue up; they never run at the same time and never skip silently
BT="BT_STORE=$STORE flock -w 3000 $STORE/.sync.lock $REPO/.venv/bin/bt data sync --source hyperliquid_api"
CRON=$(cat <<CRONEOF
# >>> algopipe collector >>>
7 * * * *    $BT --tables asset_ctx,bars,funding --bar 1h >> $STORE/logs/sync_1h.log 2>&1
22 */4 * * * $BT --tables bars,book_snapshots --bar 4h >> $STORE/logs/sync_4h.log 2>&1
37 */6 * * * $BT --tables bars --bar 1m >> $STORE/logs/sync_1m.log 2>&1
52 0 * * *   $BT --tables instruments >> $STORE/logs/sync_meta.log 2>&1
57 * * * *   BT_STORE=$STORE $REPO/.venv/bin/bt data status --max-age-hours 13 > $STORE/status.json 2>&1 || cp $STORE/status.json $STORE/STALE.json
# <<< algopipe collector <<<
CRONEOF
)
( crontab -l 2>/dev/null | sed '/# >>> algopipe collector >>>/,/# <<< algopipe collector <<</d'; echo "$CRON" ) | crontab -
echo "store: $STORE"; echo "cron installed:"; crontab -l | sed -n '/algopipe collector >>>/,/algopipe collector <<</p'
# first fill, in the background and under the same lock: minute bars first (they expire soonest), then the rest,
# then the full funding history (a few hours)
S="BT_STORE=$STORE flock -w 3000 $STORE/.sync.lock $REPO/.venv/bin/bt data sync --source hyperliquid_api"
nohup bash -c "$S --tables instruments,asset_ctx,bars --bar 1m; $S --tables bars --bar 1h; $S --tables bars,book_snapshots --bar 4h; $S --tables funding --since 2023-05-01" \
  >> "$STORE/logs/first_fill.log" 2>&1 &
echo "first fill started in the background: tail -f $STORE/logs/first_fill.log"
echo "check any time:  BT_STORE=$STORE $REPO/.venv/bin/bt data status"

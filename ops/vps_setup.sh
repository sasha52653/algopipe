#!/usr/bin/env bash
# One-time setup of the data store and the scheduled Hyperliquid collector on the VPS.
#   git clone git@github.com:sasha52653/algopipe.git ~/algopipe && bash ~/algopipe/ops/vps_setup.sh
# Re-running is safe. Hyperliquid's API keeps only its latest 5,000 bars per interval (1m: 3.5 days, 1h: 208 days),
# so intraday history exists only if this collector keeps running.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
STORE="${BT_STORE:-$HOME/algopipe-store}"
python3 -m venv "$REPO/.venv"
"$REPO/.venv/bin/pip" install -q --upgrade pip
"$REPO/.venv/bin/pip" install -q -e "$REPO"
mkdir -p "$STORE/logs"
BT="BT_STORE=$STORE flock -n $STORE/.sync.lock $REPO/.venv/bin/bt data sync --source hyperliquid_api"
CRON=$(cat <<CRONEOF
# >>> algopipe collector >>>
7 * * * *    $BT --tables bars,funding --bar 1h >> $STORE/logs/sync_1h.log 2>&1
22 */4 * * * $BT --tables bars --bar 4h >> $STORE/logs/sync_4h.log 2>&1
37 */12 * * * $BT --tables bars --bar 1m >> $STORE/logs/sync_1m.log 2>&1
52 0 * * *   $BT --tables instruments,book_snapshots >> $STORE/logs/sync_meta.log 2>&1
# <<< algopipe collector <<<
CRONEOF
)
( crontab -l 2>/dev/null | sed '/# >>> algopipe collector >>>/,/# <<< algopipe collector <<</d'; echo "$CRON" ) | crontab -
echo "store: $STORE"; echo "cron installed:"; crontab -l | sed -n '/algopipe collector >>>/,/algopipe collector <<</p'
echo "first sync (4h bars + funding), this takes a few minutes..."
BT_STORE="$STORE" "$REPO/.venv/bin/bt" data sync --source hyperliquid_api --tables instruments,bars,funding --bar 4h

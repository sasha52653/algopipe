#!/bin/bash
# Hyperliquid asset-context program: inputs, protocol, development fits in two low-priority queues, read-out, confirmation if adopted.
cd "$(dirname "$0")"
PY=${PY:-$HOME/algopipe/.venv/bin/python}
RUN="nice -n 15 $PY ctxfeat.py"
mkdir -p out/ctxfeat
$RUN prep > out/ctxfeat/prep.log 2>&1 || { echo "PREP FAILED"; exit 1; }
[ -f out/ctxfeat_protocol.json ] || $RUN protocol
( for v in O0_current O2_premium_funding O4_all; do $RUN fit $v > out/ctxfeat/fit_$v.log 2>&1; done ) &
( for v in O1_oi O3_spread; do $RUN fit $v > out/ctxfeat/fit_$v.log 2>&1; done ) &
wait
$RUN evaldev > out/ctxfeat/evaldev.log 2>&1
grep -q '"adopted": "' out/results_ctxfeat_dev.json && $RUN evalconfirm > out/ctxfeat/evalconfirm.log 2>&1
echo "CTXFEAT DONE"

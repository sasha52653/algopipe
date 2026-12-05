#!/bin/bash
# Coin-history program: protocol, features, development fits in two low-priority queues, read-out, confirmation if adopted.
cd "$(dirname "$0")"
PY=${PY:-$HOME/algopipe/.venv/bin/python}
RUN="nice -n 15 $PY memfeat.py"
mkdir -p out/memfeat
[ -f out/memfeat_protocol.json ] || $RUN protocol
$RUN prep > out/memfeat/prep.log 2>&1 || { echo "PREP FAILED"; exit 1; }
( $RUN fit M1_memory > out/memfeat/fit_M1_memory.log 2>&1; $RUN fit M3_both > out/memfeat/fit_M3_both.log 2>&1 ) &
( $RUN fit M2_coin_id > out/memfeat/fit_M2_coin_id.log 2>&1 ) &
wait
$RUN evaldev > out/memfeat/evaldev.log 2>&1
if grep -q '"adopted": "' out/results_memfeat_dev.json; then
  ( $RUN confirm binance > out/memfeat/confirm_binance.log 2>&1 ) &
  ( $RUN confirm hl > out/memfeat/confirm_hl.log 2>&1 ) &
  wait
  $RUN evalconfirm > out/memfeat/evalconfirm.log 2>&1
fi
echo "MEMFEAT DONE"

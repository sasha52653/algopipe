#!/bin/bash
# Regularization program: protocol, development fits in two low-priority queues, read-out, then confirmation if adopted.
cd "$(dirname "$0")"
PY=${PY:-$HOME/algopipe/.venv/bin/python}
RUN="nice -n 15 $PY regul.py"
mkdir -p out/regul
[ -f out/regul_protocol.json ] || $RUN protocol
( for v in R1_seeds10; do $RUN fit $v > out/regul/fit_$v.log 2>&1; done ) &
( for v in R0_current R3_ridge N_A22 N_A06 N_A07; do $RUN fit $v > out/regul/fit_$v.log 2>&1; done ) &
wait
$RUN evaldev > out/regul/evaldev.log 2>&1
if grep -q '"adopted": "' out/results_regul_dev.json; then
  ( $RUN confirm binance > out/regul/confirm_binance.log 2>&1 ) &
  ( $RUN confirm hl > out/regul/confirm_hl.log 2>&1 ) &
  wait
  $RUN evalconfirm > out/regul/evalconfirm.log 2>&1
fi
echo "REGUL DONE"

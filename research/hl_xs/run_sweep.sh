#!/bin/bash
# Parameter sweep: screening (two workers) -> finalists -> full-settings finals (two workers) -> winner
# -> one confirmation on recent Binance and Hyperliquid (book settings run separately: sweep.py book).
cd "$(dirname "$0")"
mkdir -p out/sweep
python3 sweep.py screen > out/sweep/screen_w0.log 2>&1 &
sleep 5
python3 sweep.py screen > out/sweep/screen_w1.log 2>&1 &
wait
python3 sweep.py evalscreen > out/sweep/evalscreen.log 2>&1
python3 sweep.py final > out/sweep/final_w0.log 2>&1 &
sleep 5
python3 sweep.py final > out/sweep/final_w1.log 2>&1 &
wait
python3 sweep.py evalfinal > out/sweep/evalfinal.log 2>&1
python3 sweep.py confirm binance > out/sweep/confirm_binance.log 2>&1 &
python3 sweep.py confirm hl > out/sweep/confirm_hl.log 2>&1 &
wait
until [ -f out/sweep/book.json ]; do sleep 20; done
python3 sweep.py evalconfirm > out/sweep/evalconfirm.log 2>&1
echo "SWEEP DONE"

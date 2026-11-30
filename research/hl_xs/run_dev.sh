#!/bin/bash
# Development experiments in two parallel queues, then the read-out.
cd "$(dirname "$0")"
until [ -f data/bhist/rows_v2.npz ] && [ -f data/bhist/rows_hl_v2.npz ]; do sleep 20; done
(
  for v in E0_baseline E2a_funding E2c_net_target E3_h24 E3_h7d E1_squeeze; do
    python3 improve.py fit $v > out/impfit_$v.log 2>&1
  done
) &
(
  for v in E4a_bigger E4b_ranking; do
    python3 improve.py fit $v > out/impfit_$v.log 2>&1
  done
  until [ -f data/bhist/rows_top200.npz ]; do sleep 20; done
  python3 improve.py fit E5_top200 > out/impfit_E5_top200.log 2>&1
  until grep -q "METRICS DONE" out/bmetrics_0.log && grep -q "METRICS DONE" out/bmetrics_1.log; do sleep 20; done
  python3 improve.py preppos > out/imp_preppos.log 2>&1
  python3 improve.py fit E2b_positioning > out/impfit_E2b_positioning.log 2>&1
) &
wait
python3 improve.py evaldev > out/imp_evaldev.log 2>&1
echo "DEV DONE"

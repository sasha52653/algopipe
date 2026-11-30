#!/bin/bash
# Items 4 + 5: development fits in two queues, read-out, then confirmation of whatever is adopted.
cd "$(dirname "$0")"
(
  for v in T1_clip6 T3_absweight F2_age; do python3 tails.py fit $v > out/tl_fit_$v.log 2>&1; done
) &
(
  python3 tails.py fit T2_noclip > out/tl_fit_T2_noclip.log 2>&1
  python3 tails.py fit T4_tailclf > out/tl_fit_T4_tailclf.log 2>&1
) &
wait
until grep -q "K5 DONE" out/b5m_0.log && grep -q "K5 DONE" out/b5m_1.log; do sleep 20; done
python3 tails.py prepk5 > out/tl_prepk5.log 2>&1
python3 tails.py fit F1_intrabar > out/tl_fit_F1_intrabar.log 2>&1
python3 tails.py evaldev > out/tl_evaldev.log 2>&1
python3 tails.py confirm binance > out/tl_confirm_binance.log 2>&1 &
python3 tails.py confirm hl > out/tl_confirm_hl.log 2>&1 &
wait
if ls out/tlc_binance.npz out/tlc_hl.npz > /dev/null 2>&1; then python3 tails.py evalconfirm > out/tl_evalconfirm.log 2>&1; fi
echo "TAILS DONE"

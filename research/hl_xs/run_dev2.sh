#!/bin/bash
# Re-balanced remainder of run_dev.sh (the positioning download finished early, so its steps move to the idle queue).
# Waits for the two fits already running (passed as pids), then runs what is left in two queues, then the read-out.
cd "$(dirname "$0")"
PID_A=$1   # E3_h24, already running
PID_B=$2   # E4b_ranking, already running
waitpid() { while kill -0 "$1" 2>/dev/null; do sleep 10; done; }
(
  waitpid "$PID_A"
  for v in E3_h7d E1_squeeze; do
    python3 improve.py fit $v > out/impfit_$v.log 2>&1
  done
  python3 improve.py preppos > out/imp_preppos.log 2>&1
  python3 improve.py fit E2b_positioning > out/impfit_E2b_positioning.log 2>&1
) &
(
  waitpid "$PID_B"
  python3 improve.py fit E5_top200 > out/impfit_E5_top200.log 2>&1
) &
wait
python3 improve.py evaldev > out/imp_evaldev.log 2>&1
echo "DEV DONE"

#!/bin/bash
cd "$(dirname "$0")"
for n in N1_premium N2_spot N3_fng N4_all; do [ -f out/nd_$n.npz ] || python3 newdata.py fit $n; done
python3 newdata.py evaldev

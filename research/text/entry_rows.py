"""entry_protocol.json: a copy of rows.parquet stamped at the entry close, so richmarket.rows measures everything at T. Usage: entry_rows.py EMBED_DIR (then richmarket.py rows EMBED_DIR/entry)"""
import os, sys
import numpy as np, pandas as pd
import newsmodel as N
E = os.path.expanduser(sys.argv[1]); R = pd.read_parquet(f"{E}/bge_target/rows.parquet"); os.makedirs(f"{E}/entry", exist_ok=True); R["post_time"] = R["pub"]; R["pub"] = -(-(R["pub"] + 180 * 10**9) // N.H4) * N.H4; R["entry"] = R["pub"]; R.to_parquet(f"{E}/entry/rows.parquet"); print("rows", len(R), "mean wait, hours", round(float((R["pub"] - R.post_time).mean() / 3.6e12), 2))

import os, json, gc
import numpy as np, pandas as pd
import neutral as N, bpanel as B, blong as L, improve as I, tails as TL
r = np.load('cache/seq_rows.npz', allow_pickle=False)
t, X, y, sym = r['t'], r['X'], r['y18'].astype(float), r['sym']
m = (t >= I.DEV_FROM.value) & (t < I.DEV_TO.value)
if not os.path.exists('out/e0_dev.npz'):
    pred = I.walk_forward({'X': X, 't': t, 'y18': y}, {'X': X[m], 't': t[m]}, list(range(64)), 'y18', 'reg', 19, L.blocks_from(I.DEV_FROM.value, I.DEV_TO.value, 60))
    np.savez('out/e0_dev.npz', t=t[m], sym=sym[m], pred=pred)
    print('E0 DONE', flush=True)
if os.environ.get('E0_ONLY'):
    raise SystemExit
W = B.load_binance()
P = N.extend(B.BPanel(W, I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5))); del W; gc.collect()
Fd = B.binance_funding(P)
a0 = int(P.idx.get_indexer([I.DEV_FROM])[0]); a1 = int(P.idx.get_indexer([I.DEV_TO])[0])
w = lambda p: (lambda z: L.to_wide(P, z['t'], z['sym'], z['pred']))(np.load(p, allow_pickle=False))
sigs = {'E0_current': w('out/e0_dev.npz')}
for v in ('X1', 'X2', 'X3'):
    if os.path.exists(f'out/seq2_{v}_dev.npz'):
        sigs[v] = w(f'out/seq2_{v}_dev.npz')
if 'X3' in sigs:
    sigs['X4_ensemble'] = I.rank_mix(P, [sigs['E0_current'], sigs['X3']])
out = TL.compare(P, Fd, a0, a1, sigs, I.segments)
e0 = sigs['E0_current']
for v in ('X1', 'X2', 'X3'):
    if v in sigs:
        ok = np.isfinite(e0) & np.isfinite(sigs[v]) & P.elig.values
        out[f'rank_corr_tree_vs_{v}'] = round(float(pd.DataFrame(np.where(ok, e0, np.nan)).rank(axis=1).corrwith(pd.DataFrame(np.where(ok, sigs[v], np.nan)).rank(axis=1), axis=1).mean()), 3)
b = out['E0_current']
out['decisions'] = {n: bool(out[n]['dIC_t'] >= 2.0 and out[n]['top5_net'] >= b['top5_net']) for n in sigs if n != 'E0_current'}
json.dump(out, open('out/results_seq2_dev.json', 'w'), indent=1)
print('RESULT', json.dumps({n: ({k: v for k, v in o.items() if not isinstance(v, dict) or k == 'top5_segments'} if isinstance(o, dict) else o) for n, o in out.items()}))

"""exit_general_protocol.json. Usage: exit_general.py prep|study EMBED_DIR"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); MODE_, E_ = sys.argv[1:3]; s_ = open(f"{here}/exit_combo.py").read().split('if __name__ == "__main__":')[0]; a_ = 'OUT = f"{E}/exitc"'; assert s_.count(a_) == 1; sys.argv = ["x", "none", E_]; exec(compile(s_.replace(a_, 'OUT = f"{E}/exitg"'), "exit_combo.py", "exec"), globals())


def trades_():
    """The present book's entries: the strongest 10% of the present net's scores, coins on Hyperliquid."""
    w = f"{here}/../sources/why.py"; src = open(w).read(); g = {"__name__": "why"}; argv = sys.argv; sys.argv = ["x", "none", E]; exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", repr(w)), g); sys.argv = argv; D, n0 = g["data"](); sc = np.load(f"{g['OUT']}/strong.npz")["both"]; bad = np.load(f"{g['OUT']}/strong.npz")["bad"]; T_ = D["T"].to_numpy(); late = (T_ >= g["W0"]) & (T_ < g["END"]); c = np.full(len(sc), np.inf); Z0 = np.load(f"{E}/exitc/z.npz"); hl = set(Z0["col"].tolist())
    for a0 in range(int(ts("2024-04-01")), g["END"], 30 * DAY):
        p = (T_ < a0) & (T_ >= a0 - 360 * DAY) & np.isfinite(sc) & late; te = (T_ >= a0) & (T_ < a0 + 30 * DAY)
        if p.sum() > 500: c[te] = np.quantile(np.abs(sc[p]), .9)
    z = np.where(np.isfinite(sc) & ~bad & (np.abs(np.nan_to_num(sc)) >= c) & D.asset.isin(list(hl)).to_numpy(), np.clip(np.nan_to_num(sc), -3, 3), 0.); np.savez(f"{OUT}/z.npz", market=z, jump=np.zeros(len(z)), T=T_, vol=D.vol.to_numpy(), asset=D.asset.to_numpy().astype(str), pub=D["pub"].to_numpy(), hs=Z0["hs"], col=Z0["col"]); print("entries", int((z != 0).sum()), "longs", int((z > 0).sum()), "shorts", int((z < 0).sum()), flush=True)


def study():
    b = Book_("market"); hr = np.arange(HMAX + 1)[None, :]; one = np.ones((len(b.z), HMAX)); base = b.book(one, 24); dts = pd.to_datetime((b.D0 + np.arange(b.ND)) * DAY); c1 = (dts >= "2024-04-01") & (dts < "2025-07-01"); c2 = (dts >= "2025-07-01") & (dts < "2026-11-25"); al = c1 | c2; u, n, d = b.u, b.num, b.d[:, 0]; pad = lambda w: np.c_[w, np.zeros((len(w), HMAX - w.shape[1]))]
    R = [("base 24h", one, 24), ("hold 12h", (hr[:, :HMAX] < 12) * one, 24), ("hold 48h", one, 48), ("hold 72h", one, 72), ("stop 2", pad(b.hold(u <= -2, 24)), 24), ("flow exit", pad(b.hold((n["flow12"] < -.5) & ((u <= -.5) | (u >= 1)), 48)), 48), ("giveback", pad(b.hold(b.S["giveback"] & (hr >= 24), 72)), 72), ("shorts 48h", np.where((d < 0)[:, None], 1., (hr[:, :HMAX] < 24) * 1.), 48)]
    print("trades", len(b.z), "longs", int((d > 0).sum()), "shorts", int((d < 0).sum()), "| days", int(al.sum())); print(f"{'rule':12s} {'choosing':>8s} {'checking':>8s} {'whole':>6s} | hours held | % a year (as sized) | t against base, checking"); V = {}
    for nm, w, H in R: v = b.book(w, H); V[nm] = v; print(f"{nm:12s} {sharpe(v[c1]):8.2f} {sharpe(v[c2]):8.2f} {sharpe(v[al]):6.2f} | {w[:, :H].sum(1).mean():5.1f} | {v[al].mean() * 36500:6.1f} | " + (f"{nwt((v / v[c2].std() - base / base[c2].std())[c2]):+.2f}" if nm != "base 24h" else "-"), flush=True)
    best = max([k for k, _, _ in R[1:]], key=lambda k: sharpe(V[k][c1])); v = V[best]; t = nwt((v / v[c2].std() - base / base[c2].std())[c2]); print("\nchosen on the first period:", best, "| in the second", round(sharpe(v[c2]), 2), "against base", round(sharpe(base[c2]), 2), "t", round(t, 2), "->", "BETTER" if t >= 1.65 and sharpe(v[c2]) > sharpe(base[c2]) else "NOT BETTER: 24 hours stays")
    print("\nwhere the result comes: mean result against the hedge, in units of the coin's daily move, by hours since entry"); hs = (1, 2, 4, 6, 12, 24, 36, 48, 72)
    for lab, m in (("all", np.ones(len(d), bool)), ("longs", d > 0), ("shorts", d < 0)): print(f"  {lab:7s}", " ".join(f"{h}h {u[m, h].mean():+.3f}" for h in hs))
    for lab, m in (("1 unit or more down at 6 h", u[:, 6] <= -1), ("between", (u[:, 6] > -1) & (u[:, 6] < 1)), ("1 unit or more up at 6 h", u[:, 6] >= 1)): print(f"  {lab:28s} {int(m.sum()):5d} trades | from 6 to 24 h {(u[m, 24] - u[m, 6]).mean():+.3f} | from 24 to 48 h {(u[m, 48] - u[m, 24]).mean():+.3f} | from 48 to 72 h {(u[m, 72] - u[m, 48]).mean():+.3f}")
    print("STUDY DONE")


{"prep": prep, "study": study}[MODE_]()

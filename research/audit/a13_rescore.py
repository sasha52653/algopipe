"""The claims that came close, measured again after the audit's fixes (the t of the predicted side's book after ITS costs,
vanished coins kept, the corrected panel). Each main prediction is measured unchanged on its tree's development data;
nothing is chosen and no hidden window is read. Picked: every claim that was coherent at some point (coherent,
unreplicated, unconfirmed, shot) and every other claim whose main prediction had a median t of 1.5 or more.
Usage: a13_rescore.py CONFIG.json TREE_DIR OUT.json"""
import json, os, sys, tempfile
from pilot.loop import Pilot, load_config
from pilot import mech as M, mech_council as MC


def main(cfg_path, tree_dir, out):
    cfg = load_config(cfg_path); tmp = tempfile.mkdtemp(prefix="a13-")
    cfg["out"] = os.path.join(tmp, "out"); cfg["tree"] = dict(cfg["tree"], path=os.path.join(tmp, "tree"), closed_from=[]); cfg["campaign"] = "audit-a13"
    P = Pilot(cfg, None, log=lambda m: print(m, flush=True)); co = MC.MechCouncil(P, cfg["council"], "brief", cfg["model"]["key_file"])
    claims = json.load(open(os.path.join(os.path.expanduser(tree_dir), "claims.json")))["claims"]
    pick = []
    for c in claims.values():
        m = next(p for p in c["predictions"].values() if p["kind"] == "main"); r = m.get("result") or {}
        if m["expect"] in ("high", "low") and m["bar"] in P.bars and (c["status"] in ("coherent", "unreplicated", "unconfirmed", "shot") or (r.get("med_t") or -9) >= 1.5):
            pick.append((c, dict(m, id="x" + "".join(ch for ch in c["id"] if ch.isalnum())[:10])))
    print(len(pick), "claims picked of", len(claims), flush=True)
    res = co.measure([p for _, p in pick]); rows = []
    for c, p in pick:
        old = next(q for q in c["predictions"].values() if q["kind"] == "main").get("result") or {}
        g = M.gate(p, res[p["id"]], 2.0, 0.6)
        rows.append({"claim": c["id"], "name": c["name"][:90], "status": c["status"], "test": p["test"], "expect": p["expect"], "bar": p["bar"],
                     "old_t": old.get("med_t"), "old_net": old.get("med_net"), "new_t": g.get("med_t"), "new_net": g.get("med_net"), "new_share": g.get("share"),
                     "holds_at_t2": g["state"] == "holds", "why": g.get("why")})
    rows.sort(key=lambda r: -(r["new_t"] if r["new_t"] is not None else -99))
    done = [r for r in rows if r["new_t"] is not None]
    summ = {"picked": len(rows), "measured": len(done), "old_t_2_or_more": sum((r["old_t"] or -9) >= 2 for r in done), "new_t_2_or_more": sum(r["new_t"] >= 2 for r in done),
            "was_coherent": sum(r["status"] in ("coherent", "unreplicated", "unconfirmed", "shot") for r in done),
            "was_coherent_and_still_holds": sum(r["status"] in ("coherent", "unreplicated", "unconfirmed", "shot") and r["holds_at_t2"] for r in done),
            "median_change_in_t": round(sorted(r["new_t"] - (r["old_t"] or 0) for r in done)[len(done) // 2], 2) if done else None}
    json.dump({"summary": summ, "claims": rows}, open(out, "w"), indent=1); print(json.dumps(summ), flush=True); print("DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

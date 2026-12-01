"""A short run of the randomized engine checks on every commit (scripts/fuzz_engines.py runs thousands)."""
import io, json, os, sys, contextlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import fuzz_engines as F


def test_random_cases_engines_agree_books_add_up_rules_match_the_reference():
    buf = io.StringIO(); argv = sys.argv; sys.argv = ["fuzz", "--cases", "120", "--seed", "3"]
    try:
        with contextlib.redirect_stdout(buf):
            rc = F.main()
    finally:
        sys.argv = argv
    r = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert rc == 0 and r["failures"] == 0, r["first"]
    assert r["rules_drawn"]["stops_fired"] > 100 and r["rules_drawn"]["kills"] > 0

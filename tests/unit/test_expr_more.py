"""xs_mean / xs_median and the calendar features."""
import numpy as np, pytest
from bt.strategy import expr as E


def test_xs_mean_and_median_parse():
    for f in ("xs_mean(mom(bars=6))", "funding_ann(bars=6) - xs_median(funding_ann(bars=6))", "where(dow() >= 5, 1, 0/0)", "where(hour() == 0, mom(bars=6), 0/0)"):
        E.parse(f, 6)


def test_px_gives_the_bars_own_prices():
    import inspect
    from bt.features import library as L
    assert "px" in inspect.getsource(L) and L.px.__doc__
    class Cx:
        panel = {"close": np.array([[1.0, 2.0]]), "high": np.array([[3.0, 4.0]])}
    assert (L.px(Cx()) == [[1.0, 2.0]]).all() and (L.px(Cx(), field="high") == [[3.0, 4.0]]).all()
    with pytest.raises(ValueError):
        L.px(Cx(), field="volume")

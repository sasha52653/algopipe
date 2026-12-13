"""xs_mean / xs_median and the calendar features."""
import numpy as np
from bt.strategy import expr as E


def test_xs_mean_and_median_parse():
    for f in ("xs_mean(mom(bars=6))", "funding_ann(bars=6) - xs_median(funding_ann(bars=6))", "where(dow() >= 5, 1, 0/0)", "where(hour() == 0, mom(bars=6), 0/0)"):
        E.parse(f, 6)

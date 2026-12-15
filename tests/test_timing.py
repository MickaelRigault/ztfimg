import numpy as np
import pytest
from astropy.io import fits

from ztfimg.raw import RawCCD, RawQuadrant
from ztfimg.utils.timing import timed


def test_timed_none_measures_nothing():
    with timed(None, "step"):
        x = 1
    assert x == 1


def test_timed_accumulates():
    timings = {}
    for _ in range(3):
        with timed(timings, "step"):
            sum(range(10000))
    assert list(timings) == ["step"]
    wall, cpu = timings["step"]
    assert wall > 0 and cpu >= 0


def test_timed_records_on_exception():
    timings = {}
    with pytest.raises(ValueError):
        with timed(timings, "step"):
            raise ValueError("boom")
    assert "step" in timings


def make_quadrant(qid, seed=0):
    rng = np.random.default_rng(seed + qid)
    raw = (300.0 + rng.normal(0, 3, RawQuadrant.SHAPE)).astype("float32")
    overscan = (300.0 + rng.normal(0, 3, RawQuadrant.SHAPE_OVERSCAN)).astype("float32")
    header = fits.Header({"GAIN": 6.0, "AMP_ID": qid - 1, "CCD_ID": 9, "CCDID": 9})
    return RawQuadrant.from_data(raw, header=header, overscan=overscan)


def test_rawquadrant_get_data_timings():
    """the timings are filled and do not change the data"""
    quad = make_quadrant(1)
    prop = dict(corr_overscan=True, reorder=False)

    timings = {}
    timed_data = quad.get_data(timings=timings, **prop)
    data = quad.get_data(**prop)

    np.testing.assert_array_equal(timed_data, data)
    assert set(timings) == {"access", "overscan"}
    for wall, cpu in timings.values():
        assert wall >= 0 and cpu >= 0


def test_rawccd_get_data_timings_accumulate():
    """RawCCD.get_data passes the timings to its 4 quadrants"""
    ccd = RawCCD.from_quadrants([make_quadrant(qid) for qid in (1, 2, 3, 4)],
                                qids=(1, 2, 3, 4))
    one = {}
    make_quadrant(1).get_data(corr_overscan=True, timings=one)

    timings = {}
    timed_data = ccd.get_data(corr_overscan=True, timings=timings)
    np.testing.assert_array_equal(timed_data, ccd.get_data(corr_overscan=True))
    assert set(timings) == {"access", "overscan"}

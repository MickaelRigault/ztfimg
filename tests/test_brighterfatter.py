"""RawQuadrant.get_data(corr_bf=True). The correction itself (ztfsensors.brighterfatter)
is tested in ztfsensors."""

import numpy as np
import pytest
from astropy.io import fits

from ztfimg.raw import RawQuadrant

bf = pytest.importorskip("ztfsensors.brighterfatter")
BFKernels, bf_correct_image = bf.BFKernels, bf.bf_correct_image


@pytest.fixture
def kernels():
    """Small asymmetric kernels (N/S and E/W differ) so that orientation errors show."""
    r = 4
    rng = np.random.default_rng(0)
    i, j = np.meshgrid(np.arange(r + 1), np.arange(r + 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    base = -1e-7 / ((i + 0.5) ** 2 + j**2 + 0.3)
    a = {k: base * (1 + 0.2 * rng.random(i.size)) for k in ("aN", "aS", "aE", "aW")}
    return BFKernels.from_table(i, j, **a)


def star_image(shape, flux=2e6, sigma=1.5, sky=500.0, pos=(30.3, 41.7)):
    y, x = np.indices(shape)
    g = np.exp(-((y - pos[0]) ** 2 + (x - pos[1]) ** 2) / (2 * sigma**2))
    return sky + flux * g / g.sum()


@pytest.mark.filterwarnings("ignore:brighter-fatter correction is expected")
@pytest.mark.parametrize("qid", [1, 2, 3, 4])
@pytest.mark.parametrize("use_dask", [False, True])
def test_rawquadrant_get_data(kernels, qid, use_dask):
    """corr_bf is applied in the read-out orientation of each amplifier,
    after overscan subtraction, on the image in electrons."""
    rng = np.random.default_rng(qid)
    shape = RawQuadrant.SHAPE
    raw = star_image(shape, pos=(1000.2, 2000.6), sky=0) / 6.0 + 300.0
    raw += rng.normal(0, 3, shape)
    raw = raw.astype("float32")
    overscan = (300.0 + rng.normal(0, 3, RawQuadrant.SHAPE_OVERSCAN)).astype("float32")
    header = fits.Header({"GAIN": 6.0, "AMP_ID": qid - 1, "CCD_ID": 9, "CCDID": 9})
    if use_dask:
        import dask.array as da

        raw, overscan = da.from_array(raw, chunks=(1540, 1536)), da.from_array(overscan)
    quad = RawQuadrant.from_data(raw, header=header, overscan=overscan)
    assert quad.qid == qid

    prop = dict(corr_overscan=True, reorder=False)
    plain = np.asarray(quad.get_data(**prop))
    corr = np.asarray(quad.get_data(corr_bf=True, bf_prop={"kernels": kernels}, **prop))

    read = quad._reorder_data(plain, in_="raw", out_="read")
    expected = quad._reorder_data(
        bf_correct_image(read, kernels, gain=6.0), in_="read", out_="raw"
    )
    np.testing.assert_allclose(corr, expected, rtol=1e-6, atol=1e-6)
    assert not np.allclose(corr, plain)


@pytest.mark.filterwarnings("ignore:brighter-fatter correction is expected")
def test_rawquadrant_kernels_of_the_band(kernels, tmp_path):
    """Without explicit kernels, get_data uses those of the quadrant's band."""
    rng = np.random.default_rng(0)
    i, j = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
    i, j = i.ravel(), j.ravel()
    table = np.rec.fromarrays(
        [i, j] + [-1e-7 / ((i + 0.5) ** 2 + j**2 + 0.3) * (1 + 0.2 * rng.random(i.size))
                  for _ in range(4)],
        names="i,j,aN,aS,aE,aW",
    )
    np.save(tmp_path / "bf_zg.npy", table)
    raw = star_image(RawQuadrant.SHAPE, pos=(1000.2, 2000.6), sky=0) / 6.0 + 300.0
    overscan = np.full(RawQuadrant.SHAPE_OVERSCAN, 300.0)

    def get(band):
        header = fits.Header({"GAIN": 6.0, "AMP_ID": 1, "CCDID": 9, "FILTER": band})
        quad = RawQuadrant.from_data(raw, header=header, overscan=overscan)
        return quad.get_data(corr_bf=True, bf_prop={"kernel_dir": tmp_path})

    expected = BFKernels.from_file(tmp_path / "bf_zg.npy")
    header = fits.Header({"GAIN": 6.0, "AMP_ID": 1, "CCDID": 9, "FILTER": "zg"})
    quad = RawQuadrant.from_data(raw, header=header, overscan=overscan)
    np.testing.assert_array_equal(
        get("zg"), quad.get_data(corr_bf=True, bf_prop={"kernels": expected})
    )
    with pytest.raises(FileNotFoundError):
        get("zr")

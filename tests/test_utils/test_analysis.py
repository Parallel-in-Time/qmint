import pytest
import numpy as np

from qmat import Q_GENERATORS

from qmint.steppers.dahlquist import DahlquistIMEX
from qmint.utils.analysis import IMEX_SCHEMES, runDahlquistIMEX


@pytest.mark.parametrize("scheme", ["SDC23-S", "SDC44-S", "SDC26-S"])
def testRunDahlquistIMEX_SDC_S_equiv_runSDCStiller(scheme):
    r"""The sequential Stiller SDC-SI schemes of `IMEX_SCHEMES` are routed
    through `DahlquistIMEX.runSDC` only (BE/FE preconditioners, full-matrix
    theta "stillerFull", `init="stiller"`); they must give the same stability
    and error as the marching reference `runSDCStiller` with the same
    (sPredictor, sCorrector)."""
    params = dict(IMEX_SCHEMES[scheme])
    nNodes, nSweeps = params["nNodes"], params["nSweeps"]
    sPredictor, sCorrector = params["sPredictor"], params["sCorrector"]
    coll = Q_GENERATORS["Collocation"](nNodes=nNodes, nodeType=params["nodeType"],
                                        quadType=params["quadType"])

    rng = np.random.default_rng(0)
    lamI = -rng.random((3, 4))*2              # diffusion-like (negative real)
    lamE = 1j*rng.standard_normal((3, 4))*2   # advection-like (imaginary)

    stab, error, suffix = runDahlquistIMEX(lamI, lamE, scheme, **params)

    ref = DahlquistIMEX(lamI, lamE).runSDCStiller(
        coll.Q, nSweeps, sPredictor=sPredictor, sCorrector=sCorrector, weights=None)
    u1 = ref[-1]
    assert np.allclose(stab, np.abs(u1).max(axis=-1), rtol=1e-12, atol=1e-14), \
        f"{scheme} ({suffix}): stability does not match runSDCStiller"
    assert np.allclose(error, np.abs(u1 - np.exp(lamI + lamE)).max(axis=-1),
                       rtol=1e-12, atol=1e-14), \
        f"{scheme} ({suffix}): error does not match runSDCStiller"

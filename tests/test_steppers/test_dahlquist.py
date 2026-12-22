import pytest
import numpy as np

from qmat import Q_GENERATORS, QDELTA_GENERATORS
from qmat.utils.sdc import solveDahlquistSDC

from qmint.steppers.dahlquist import Dahlquist, DahlquistIMEX

@pytest.mark.parametrize("lam", [1j, -1])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("nSteps", [1, 2, 5])
@pytest.mark.parametrize("tEnd", [1, 2, 5])
@pytest.mark.parametrize("scheme", ["RK4", "DIRK43", "Collocation"])
def testDahlquist(scheme, tEnd, nSteps, dim, lam):
    qGen = Q_GENERATORS[scheme].getInstance()

    lamVals = lam*np.linspace(0, 1, 4**dim).reshape((4,)*dim)
    ref = np.array([qGen.solveDahlquist(lam, 1, tEnd, nSteps)
                    for lam in lamVals.ravel()]).T.reshape((-1, *lamVals.shape))
    stepper = Dahlquist(lamVals, 1, tEnd, nSteps)

    sol1 = stepper.run(qGen.Q, qGen.weights)
    assert np.allclose(sol1, ref), \
        "Dahlquist stepper do not give the same solution as reference stepper"

    if scheme == "Collocation":
        assert np.allclose(qGen.nodes[-1], 1), \
            "default instance for Collocation does not have 1 as last node, but test depends on it"
        sol2 = stepper.run(qGen.Q, None)
        assert np.allclose(sol2, ref), \
            "Dahlquist without weights do not give the same solution as reference stepper"


@pytest.mark.parametrize("lam", [1j, -1])
@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("weights", [True, False])
@pytest.mark.parametrize("nSweeps", [1, 4])
@pytest.mark.parametrize("nSteps", [1, 5])
@pytest.mark.parametrize("tEnd", [1, 5])
@pytest.mark.parametrize("scheme", ["BE", "FE", "MIN-SR-FLEX"])
def testDahlquistSDC(scheme, tEnd, nSteps, nSweeps, weights, dim, lam):
    coll = Q_GENERATORS["Collocation"](nNodes=4, nodeType="LEGENDRE", quadType="RADAU-RIGHT")
    approx = QDELTA_GENERATORS[scheme](qGen=coll)
    nIters = [k+1 for k in range(nSweeps)] if scheme == "MIN-SR-FLEX" else nSweeps
    QDelta = approx.genCoeffs(k=nIters)

    lamVals = lam*np.linspace(0, 1, 4**dim).reshape((4,)*dim)
    ref = np.array([solveDahlquistSDC(lam, 1, tEnd, nSteps,
                                      nSweeps, coll.Q, QDelta, coll.weights if weights else None)
                    for lam in lamVals.ravel()]).T.reshape((-1, *lamVals.shape))

    stepper = Dahlquist(lamVals, 1, tEnd, nSteps)
    sol = stepper.runSDC(coll.Q, coll.weights if weights else None, QDelta, nSweeps)
    assert np.allclose(sol, ref), \
        "Dahlquist SDC stepper do not give the same solution as reference SDC stepper"


@pytest.mark.parametrize("lam", [1j, -1])
@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("nSteps", [1, 5])
@pytest.mark.parametrize("tEnd", [1, 5])
@pytest.mark.parametrize("scheme", ["RK4", "DIRK43", "Collocation"])
def testDahlquistIMEX(scheme, tEnd, nSteps, dim, lam):
    qGen = Q_GENERATORS[scheme].getInstance()

    lamVals = lam*np.linspace(0, 1, 4**dim).reshape((4,)*dim)

    basis = Dahlquist(lam=lamVals, u0=1, tEnd=tEnd, nSteps=nSteps)
    ref = basis.run(Q=qGen.Q, weights=qGen.weights)

    stepper = DahlquistIMEX(lamI=lamVals, lamE=[0], u0=1, tEnd=tEnd, nSteps=nSteps)
    sol = stepper.run(QI=qGen.Q, wI=qGen.weights, QE=qGen.Q, wE=qGen.weights)
    assert np.allclose(sol, ref), \
        "DahlquistIMEX stepper does not match Dahlquist stepper with implicit part only"

    if scheme in ["Collocation", "DIRK43"]:
        sol = stepper.run(QI=qGen.Q, wI=None, QE=qGen.Q, wE=None)
        assert np.allclose(sol, ref), \
            "DahlquistIMEX stepper without weights does not match Dahlquist stepper with implicit part only"

    stepper = DahlquistIMEX(lamI=[0], lamE=lamVals, u0=1, tEnd=tEnd, nSteps=nSteps)
    sol = stepper.run(QI=qGen.Q, wI=qGen.weights, QE=qGen.Q, wE=qGen.weights)
    assert np.allclose(sol, ref), \
        "DahlquistIMEX stepper does not match Dahlquist stepper with explicit part only"

    if scheme == "Collocation":
        sol = stepper.run(QI=qGen.Q, wI=None, QE=qGen.Q, wE=None)
        assert np.allclose(sol, ref), \
            "DahlquistIMEX stepper without weights does not match Dahlquist stepper with explicit part only"

    for weights in [qGen.weights, None]:
        basis = Dahlquist(lam=2*lamVals, u0=1, tEnd=tEnd, nSteps=nSteps)
        ref = basis.run(Q=qGen.Q, weights=weights)

        stepper = DahlquistIMEX(lamI=lamVals, lamE=lamVals, u0=1, tEnd=tEnd, nSteps=nSteps)
        sol = stepper.run(QI=qGen.Q, wI=weights, QE=qGen.Q, wE=weights)
        detail = " with weights " if weights is not None else ""
        assert np.allclose(sol, ref), \
            f"DahlquistIMEX stepper {detail} does not produce the linear combination of IMEX sum"


@pytest.mark.parametrize("lam", [1j, -1])
@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("weights", [True, False])
@pytest.mark.parametrize("nSweeps", [1, 4])
@pytest.mark.parametrize("nSteps", [1, 5])
@pytest.mark.parametrize("tEnd", [1, 5])
@pytest.mark.parametrize("scheme", ["BE", "FE", "MIN-SR-FLEX"])
def testDahlquistIMEXSDC(scheme, tEnd, nSteps, nSweeps, weights, dim, lam):
    coll = Q_GENERATORS["Collocation"](nNodes=4, nodeType="LEGENDRE", quadType="RADAU-RIGHT")
    approx = QDELTA_GENERATORS[scheme](qGen=coll)
    nIters = [k+1 for k in range(nSweeps)] if scheme == "MIN-SR-FLEX" else nSweeps
    QDelta = approx.genCoeffs(k=nIters)

    lamVals = lam*np.linspace(0, 1, 4**dim).reshape((4,)*dim)
    ref = np.array([solveDahlquistSDC(lam, 1, tEnd, nSteps,
                                      nSweeps, coll.Q, QDelta, coll.weights if weights else None)
                    for lam in lamVals.ravel()]).T.reshape((-1, *lamVals.shape))

    stepper = DahlquistIMEX(lamVals, [0], 1, tEnd, nSteps)
    sol = stepper.runSDC(coll.Q, coll.weights if weights else None, QDelta, QDelta, nSweeps)
    assert np.allclose(sol, ref), \
        "DahlquistIMEX SDC stepper does not match reference stepper for implicit only"

    stepper = DahlquistIMEX([0], lamVals, 1, tEnd, nSteps)
    sol = stepper.runSDC(coll.Q, coll.weights if weights else None, QDelta, QDelta, nSweeps)
    assert np.allclose(sol, ref), \
        "DahlquistIMEX SDC stepper does not match reference stepper for explicit only"

    stepper = DahlquistIMEX(lamVals, lamVals, 1, tEnd, nSteps)
    sol = stepper.runSDC(coll.Q, coll.weights if weights else None, QDelta, QDelta, nSweeps)
    ref = np.array([solveDahlquistSDC(2*lam, 1, tEnd, nSteps,
                                      nSweeps, coll.Q, QDelta, coll.weights if weights else None)
                    for lam in lamVals.ravel()]).T.reshape((-1, *lamVals.shape))
    assert np.allclose(sol, ref), \
        "DahlquistIMEX SDC stepper does not match reference stepper with IMEX sum"


def _stillerQDelta(coll, nSweeps):
    r"""Full lower-triangular BE / FE preconditioners and the full-matrix
    Stiller Lax--Wendroff term ``theta = QDeltaI*diag(diag(QDeltaI))`` used to
    express the marching (node-to-node) SDC-SI sweeps of `runSDCStiller` in
    zero-to-node form."""
    sweeps = [k+1 for k in range(nSweeps)]
    qDeltaI = QDELTA_GENERATORS["BE"](qGen=coll).genCoeffs(k=sweeps)
    qDeltaE = QDELTA_GENERATORS["FE"](qGen=coll).genCoeffs(k=sweeps)
    thetaFull = qDeltaI[0]*np.diagonal(qDeltaI[0])[None, :]
    return qDeltaI, qDeltaE, thetaFull


@pytest.mark.parametrize("sCorrector", [1, 2])
@pytest.mark.parametrize("sPredictor", [1, 2])
@pytest.mark.parametrize("weights", [True, False])
@pytest.mark.parametrize("nSweeps", [1, 3])
@pytest.mark.parametrize("nSteps", [1, 2])
@pytest.mark.parametrize("nNodes", [2, 4, 6])
def testDahlquistIMEXSDC_equiv_runSDCStiller(nNodes, nSteps, nSweeps, weights,
                                              sPredictor, sCorrector):
    r"""Z2N equivalence: `runSDC` with full BE/FE preconditioners, the
    full-matrix theta, `init="stiller"` and `sCorrector` stages must reproduce
    the marching (N2N) `runSDCStiller` exactly, for any number of sweeps
    (nSweeps counts correctors only, the predictor is the init)."""
    coll = Q_GENERATORS["Collocation"](nNodes=nNodes, nodeType="LEGENDRE",
                                        quadType="RADAU-RIGHT")
    qDeltaI, qDeltaE, thetaFull = _stillerQDelta(coll, nSweeps)

    rng = np.random.default_rng(100*nNodes + nSweeps)
    lamI = -rng.random((2, 3))*2              # diffusion-like (negative real)
    lamE = 1j*rng.standard_normal((2, 3))*2   # advection-like (imaginary)
    w = coll.weights if weights else None

    stepper = DahlquistIMEX(lamI, lamE, 1, tEnd=1, nSteps=nSteps)
    ref = stepper.runSDCStiller(coll.Q, nSweeps, sPredictor=sPredictor,
                                sCorrector=sCorrector, weights=w)
    sol = stepper.runSDC(coll.Q, w, qDeltaI, qDeltaE, nSweeps,
                         theta=thetaFull, init="stiller",
                         sPredictor=sPredictor, sCorrector=sCorrector)
    assert np.allclose(sol, ref, rtol=1e-9, atol=1e-12), \
        "runSDC (Z2N, full BE/FE + full-matrix theta, init='stiller') " \
        "does not match runSDCStiller (N2N marching)"
    # BE/FE and the full-matrix theta are lower triangular, so runSDC_2
    # (forward substitution, no inverse) must give the same result
    sol2 = stepper.runSDC_2(coll.Q, w, qDeltaI, qDeltaE, nSweeps,
                            theta=thetaFull, init="stiller",
                            sPredictor=sPredictor, sCorrector=sCorrector)
    assert np.allclose(sol2, ref, rtol=1e-9, atol=1e-12), \
        "runSDC_2 (forward substitution) does not match runSDCStiller " \
        "(N2N marching) for lower-triangular BE/FE preconditioners"


@pytest.mark.parametrize("implSweep,explSweep",
                         [("BE", "FE"), ("MIN-SR-S", "PIC"), ("MIN-SR-FLEX", "PIC")])
@pytest.mark.parametrize("thetaKind", ["none", "diag", "scalar"])
@pytest.mark.parametrize("sAdv", [0.0, 2.0])
@pytest.mark.parametrize("epsilon", [0.0, 0.3])
@pytest.mark.parametrize("init", ["copy", "stiller"])
@pytest.mark.parametrize("sCorrector", [1, 2])
@pytest.mark.parametrize("weights", [True, False])
@pytest.mark.parametrize("nSweeps", [1, 3])
@pytest.mark.parametrize("nNodes", [2, 4])
def testDahlquistIMEXSDC_2_equiv_runSDC(implSweep, explSweep, thetaKind, sAdv,
                                        epsilon, init, sCorrector, weights,
                                        nSweeps, nNodes):
    r"""runSDC_2 (lower-triangular QDelta assumed, forward substitution over
    the nodes, no preconditioner inverse) must give the same result as runSDC
    for lower-triangular QDelta matrices, for all the both-sides additional
    terms and initializations."""
    coll = Q_GENERATORS["Collocation"](nNodes=nNodes, nodeType="LEGENDRE",
                                        quadType="RADAU-RIGHT")
    sweeps = [k+1 for k in range(nSweeps)]
    qDeltaI = QDELTA_GENERATORS[implSweep](qGen=coll).genCoeffs(k=sweeps)
    qDeltaE = QDELTA_GENERATORS[explSweep](qGen=coll).genCoeffs(k=sweeps)
    if thetaKind == "none":
        theta = 0
    elif thetaKind == "diag":
        theta = np.diagonal(qDeltaI[0])   # Stiller: theta_m = Delta t_m
    else:
        theta = 0.5

    rng = np.random.default_rng(100*nNodes + nSweeps)
    lamI = -rng.random((2, 3))*2              # diffusion-like (negative real)
    lamE = 1j*rng.standard_normal((2, 3))*2   # advection-like (imaginary)
    w = coll.weights if weights else None

    stepper = DahlquistIMEX(lamI, lamE, 1, tEnd=1, nSteps=2)
    ref = stepper.runSDC(coll.Q, w, qDeltaI, qDeltaE, nSweeps,
                         theta=theta, epsilon=epsilon, sAdv=sAdv,
                         init=init, sPredictor=2, sCorrector=sCorrector)
    sol = stepper.runSDC_2(coll.Q, w, qDeltaI, qDeltaE, nSweeps,
                           theta=theta, epsilon=epsilon, sAdv=sAdv,
                           init=init, sPredictor=2, sCorrector=sCorrector)
    assert np.allclose(sol, ref, rtol=1e-9, atol=1e-12), \
        "runSDC_2 does not match runSDC for lower-triangular QDelta matrices"


def testDahlquistIMEXSDC_2_raises_on_dense_QDelta():
    r"""runSDC_2 must reject dense (non lower-triangular) QDelta matrices and
    a non-triangular 2D theta with sCorrector=1 (the forward substitution
    would be wrong); runSDC accepts them."""
    coll = Q_GENERATORS["Collocation"](nNodes=4, nodeType="LEGENDRE",
                                        quadType="RADAU-RIGHT")
    sweeps = [1, 2]
    qDeltaI = QDELTA_GENERATORS["BE"](qGen=coll).genCoeffs(k=sweeps)
    qDeltaE = QDELTA_GENERATORS["PIC"](qGen=coll).genCoeffs(k=sweeps)
    lamI = -np.ones(3)
    lamE = 1j*np.ones(3)
    stepper = DahlquistIMEX(lamI, lamE)

    # dense QDeltaI (= Q) must raise
    with pytest.raises(ValueError):
        stepper.runSDC_2(coll.Q, None, coll.Q, qDeltaE, 2)
    # dense QDeltaE must raise
    with pytest.raises(ValueError):
        stepper.runSDC_2(coll.Q, None, qDeltaI, coll.Q, 2)
    # dense 2D theta with sCorrector=1 must raise
    with pytest.raises(ValueError):
        stepper.runSDC_2(coll.Q, None, qDeltaI, qDeltaE, 2, theta=coll.Q)
    # ... but is accepted with sCorrector=2 (marching corrector uses only the
    # diagonal of thetaMat) and matches runSDC
    ref = stepper.runSDC(coll.Q, None, qDeltaI, qDeltaE, 2, theta=coll.Q,
                         sCorrector=2)
    sol = stepper.runSDC_2(coll.Q, None, qDeltaI, qDeltaE, 2, theta=coll.Q,
                           sCorrector=2)
    assert np.allclose(sol, ref, rtol=1e-9, atol=1e-12), \
        "runSDC_2 with sCorrector=2 and full theta does not match runSDC"
    # runSDC accepts the dense matrices without error
    stepper.runSDC(coll.Q, None, coll.Q, coll.Q, 2, theta=coll.Q)


@pytest.mark.parametrize("nSweeps", [1, 3])
@pytest.mark.parametrize("nNodes", [2, 4])
def testDahlquistIMEXSDC_2D_QDelta_broadcast(nNodes, nSweeps):
    r"""A 2D QDelta (same matrix for all sweeps) must give the same result as
    the 3D stack with the matrix repeated on each sweep."""
    coll = Q_GENERATORS["Collocation"](nNodes=nNodes, nodeType="LEGENDRE",
                                        quadType="RADAU-RIGHT")
    qDeltaI, qDeltaE, thetaFull = _stillerQDelta(coll, nSweeps)

    rng = np.random.default_rng(nNodes)
    lamI = -rng.random((4,))*2
    lamE = 1j*rng.standard_normal((4,))*2

    stepper = DahlquistIMEX(lamI, lamE, 1, 1, 2)
    sol3d = stepper.runSDC(coll.Q, None, qDeltaI, qDeltaE, nSweeps,
                           theta=thetaFull, init="stiller",
                           sPredictor=2, sCorrector=2)
    sol2d = stepper.runSDC(coll.Q, None, qDeltaI[0], qDeltaE[0], nSweeps,
                           theta=thetaFull, init="stiller",
                           sPredictor=2, sCorrector=2)
    assert np.allclose(sol2d, sol3d, rtol=1e-12, atol=1e-14), \
        "2D QDelta (broadcast over sweeps) does not match the 3D stack"


@pytest.mark.parametrize("implSweep,explSweep", [("BE", "FE"), ("MIN-SR-S", "PIC")])
@pytest.mark.parametrize("thetaKind", ["none", "diag", "scalar"])
@pytest.mark.parametrize("sAdv", [0.0, 2.0])
@pytest.mark.parametrize("epsilon", [0.0, 0.5])
def testDahlquistIMEXSDC_bothSides_fixed_point(implSweep, explSweep, thetaKind,
                                               sAdv, epsilon):
    r"""The additional terms of `runSDC` (theta, sAdv, epsilon) are added on
    BOTH sides of the sweep equation, so the fixed point of the sweeps stays
    the collocation solution: with many sweeps, `runSDC` must converge to the
    direct collocation solve `run(QI=Q, QE=Q)`."""
    nNodes, nSweeps = 4, 120   # many sweeps: convergence to the fixed point
    coll = Q_GENERATORS["Collocation"](nNodes=nNodes, nodeType="LEGENDRE",
                                        quadType="RADAU-RIGHT")
    sweeps = [k+1 for k in range(nSweeps)]
    qDeltaI = QDELTA_GENERATORS[implSweep](qGen=coll).genCoeffs(k=sweeps)
    qDeltaE = QDELTA_GENERATORS[explSweep](qGen=coll).genCoeffs(k=sweeps)
    if thetaKind == "none":
        theta = 0
    elif thetaKind == "diag":
        theta = np.diagonal(qDeltaI[0])   # Stiller: theta_m = Delta t_m
    else:
        theta = 0.5

    rng = np.random.default_rng(7)
    lamI = -rng.random((2, 3))*2
    lamE = 1j*rng.standard_normal((2, 3))*2

    stepper = DahlquistIMEX(lamI, lamE, 1, 1, 1)
    ref = stepper.run(coll.Q, None, coll.Q, None)   # collocation, both terms
    sol = stepper.runSDC(coll.Q, None, qDeltaI, qDeltaE, nSweeps,
                         theta=theta, epsilon=epsilon, sAdv=sAdv,
                         init="stiller", sPredictor=2, sCorrector=2)
    assert np.allclose(sol[-1], ref[-1], rtol=1e-8, atol=1e-10), \
        "both-sides terms (theta/sAdv/epsilon) change the sweep fixed point: " \
        "runSDC does not converge to the collocation solution"

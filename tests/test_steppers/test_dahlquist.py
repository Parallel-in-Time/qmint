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


def testDahlquistIMEXSDC_sAdv_dt_and_elementwise_square():
    r"""The S-term uses ``sAdv*dt*QDeltaI**2`` term by term.

    This hand-computed one-sweep case catches both an extra factor of ``dt``
    and accidental matrix multiplication instead of element-wise squaring.
    """
    Q = np.array([[1., 0.], [0., 1.]])
    QDeltaI = np.array([[1/2, 0.], [1/4, 1/3]])
    QDeltaE = np.zeros((2, 2))
    stepper = DahlquistIMEX(lamI=0., lamE=1., u0=1., tEnd=1/2, nSteps=1)

    sol = stepper.runSDC(Q, None, QDeltaI, QDeltaE, 1, sAdv=1.)

    # With T = dt*QDeltaI**2 (term by term), P = I-T and
    # b = [3/2, 3/2] - T@[1, 1]. Forward substitution gives [11/7, 737/476].
    assert np.allclose(sol[-1], 737/476, rtol=1e-12, atol=1e-12), \
        "sAdv must use dt and term-by-term QDeltaI**2, including off-diagonal entries"


def testDahlquistIMEXSDC_sAdv_multistage_dt():
    r"""The multi-stage S-term has the same physical ``dt`` scaling."""
    Q = np.ones((1, 1))
    QDeltaI = np.array([[1/2]])
    QDeltaE = np.zeros((1, 1))
    stepper = DahlquistIMEX(lamI=0., lamE=1., u0=1., tEnd=1/2, nSteps=1)

    sol = stepper.runSDC(Q, None, QDeltaI, QDeltaE, 1, sAdv=1., sCorrector=2)

    # Here im = sAdv*qm*lamE = 1/2; two hand-evaluated stages give 85/49.
    assert np.allclose(sol[-1], 85/49, rtol=1e-12, atol=1e-12), \
        "multi-stage sAdv must not contain an extra factor of dt"


@pytest.mark.parametrize("as_stack", [False, True])
def testDahlquistIMEXSDC_sAdv_multistage_rejects_nondiagonal(as_stack):
    r"""Multi-stage sAdv rejects QDeltaI entries it would silently ignore."""
    Q = np.array([[1., 0.], [0., 1.]])
    QDeltaI = np.array([[1/2, 0.], [1/4, 1/3]])
    if as_stack:
        QDeltaI = QDeltaI[None, ...]
    QDeltaE = np.zeros((2, 2))
    stepper = DahlquistIMEX(lamI=0., lamE=1., u0=1., tEnd=1/2, nSteps=1)

    with pytest.raises(ValueError, match="diagonal QDeltaI"):
        stepper.runSDC(Q, None, QDeltaI, QDeltaE, 1, sAdv=1., sCorrector=2)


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


@pytest.mark.parametrize("implSweep,explSweep,sAdv,sCorrector", [
    (impl, expl, sAdv, sCorrector)
    for impl, expl in [("BE", "FE"), ("MIN-SR-S", "PIC"),
                       ("MIN-SR-FLEX", "PIC")]
    for sAdv in [0.0, 2.0]
    for sCorrector in [1, 2]
    if not (impl == "BE" and sAdv and sCorrector > 1)
])
@pytest.mark.parametrize("thetaKind", ["none", "diag", "scalar"])
@pytest.mark.parametrize("epsilon", [0.0, 0.3])
@pytest.mark.parametrize("init", ["copy", "stiller"])
@pytest.mark.parametrize("weights", [True, False])
@pytest.mark.parametrize("nSweeps", [1, 3])
@pytest.mark.parametrize("nNodes", [2, 4])
def testDahlquistIMEXSDC_forward_equiv_dense(implSweep, explSweep, thetaKind, sAdv,
                                             epsilon, init, sCorrector, weights,
                                             nSweeps, nNodes, monkeypatch):
    r"""Automatic forward substitution for lower-triangular QDelta matrices
    must match the dense inverse/solve path, without calling inv or solve,
    for all the both-sides additional terms and initializations."""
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
    with monkeypatch.context() as m:
        m.setattr("qmint.steppers.dahlquist.check.lowerTri", lambda Q: False)
        ref = stepper.runSDC(coll.Q, w, qDeltaI, qDeltaE, nSweeps,
                             theta=theta, epsilon=epsilon, sAdv=sAdv,
                             init=init, sPredictor=2, sCorrector=sCorrector)

    def noLinearSolve(*args, **kwargs):
        raise AssertionError("triangular runSDC called inv or solve")

    with monkeypatch.context() as m:
        m.setattr(np.linalg, "inv", noLinearSolve)
        m.setattr(np.linalg, "solve", noLinearSolve)
        sol = stepper.runSDC(coll.Q, w, qDeltaI, qDeltaE, nSweeps,
                             theta=theta, epsilon=epsilon, sAdv=sAdv,
                             init=init, sPredictor=2, sCorrector=sCorrector)
    assert np.allclose(sol, ref, rtol=1e-9, atol=1e-12), \
        "forward substitution does not match the dense runSDC path"


def testDahlquistIMEXSDC_singular_triangular_raises():
    r"""A singular triangular preconditioner must not silently produce inf."""
    Q = np.ones((1, 1))
    stepper = DahlquistIMEX(lamI=1.0, lamE=0.0, u0=1.0, tEnd=1.0, nSteps=1)
    with pytest.raises(np.linalg.LinAlgError):
        stepper.runSDC(Q, None, Q, Q, 1)


def testDahlquistIMEXSDC_dense_fallback(monkeypatch):
    r"""Dense QDelta and theta matrices must use the dense solve path."""
    coll = Q_GENERATORS["Collocation"](nNodes=4, nodeType="LEGENDRE",
                                        quadType="RADAU-RIGHT")
    sweeps = [1, 2]
    qDeltaI = QDELTA_GENERATORS["BE"](qGen=coll).genCoeffs(k=sweeps)
    qDeltaE = QDELTA_GENERATORS["PIC"](qGen=coll).genCoeffs(k=sweeps)
    lamI = -np.ones(3)
    lamE = 1j*np.ones(3)
    stepper = DahlquistIMEX(lamI, lamE, 1, 1, 2)

    sol = stepper.runSDC(coll.Q, coll.weights, coll.Q, coll.Q, 2)
    ref = np.array([solveDahlquistSDC(lam, 1, 1, 2, 2, coll.Q, coll.Q, coll.weights)
                    for lam in lamI + lamE]).T
    assert np.allclose(sol, ref, rtol=1e-9, atol=1e-12), \
        "dense QDelta does not match the reference SDC stepper"

    realInv = np.linalg.inv
    called = False

    def spyInv(*args, **kwargs):
        nonlocal called
        called = True
        return realInv(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "inv", spyInv)
    for qI, qE, theta in [(coll.Q, qDeltaE, 0),
                          (qDeltaI, coll.Q, 0),
                          (qDeltaI, qDeltaE, coll.Q)]:
        called = False
        stepper.runSDC(coll.Q, None, qI, qE, 2, theta=theta)
        assert called, "dense input did not select the dense solve path"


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


@pytest.mark.parametrize("implSweep,explSweep,sAdv", [
    (impl, expl, sAdv)
    for impl, expl in [("BE", "FE"), ("MIN-SR-S", "PIC")]
    for sAdv in [0.0, 2.0]
    if not (impl == "BE" and sAdv)
])
@pytest.mark.parametrize("thetaKind", ["none", "diag", "scalar"])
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

import numpy as np
import pytest

from qmint.diffops import DIFFOPS, DiffOp
from qmint.diffops.hamiltonian import HAMILTONIAN_OPS, HamiltonianOp


def testBase():
    diffOpSmall = DiffOp(10*[0.0])
    diffOpLarge = DiffOp(1000*[0.0])
    assert diffOpSmall.innerSolver != diffOpLarge.innerSolver


@pytest.mark.parametrize("name", DIFFOPS.keys())
def testImplementations(name):
    DIFFOPS[name].test()


@pytest.mark.parametrize("name, period", [
    ("HarmonicOscillator", 2*np.pi),        # period quadrature, any amplitude
    ("Kepler", 2*np.pi*(4/7)**1.5),         # period quadrature vs third law, a = 4/7
])
def testPeriod(name, period):
    assert HAMILTONIAN_OPS[name]().getPeriod() == pytest.approx(period, rel=1e-12)


def testPeriodKeplerSpecialOrbits():
    kepler = HAMILTONIAN_OPS["Kepler"]()
    kepler.u0 = np.array([1., 0., 0., 1.])     # circular orbit, a = 1
    assert kepler.getPeriod() == pytest.approx(2*np.pi, rel=1e-12)
    kepler.u0 = np.array([1., 0., 0., 2.])     # E = +1 : escapes
    assert kepler.getPeriod() is None


def testPeriodCentral3D():
    """6-component state (3 dof central problem) : reduced to the radius, so the
    period only depends on the energy, as Kepler's third law says."""
    class Kepler3D(HamiltonianOp):
        def __init__(self):
            super().__init__(np.array([1., 0., 0., 0., 0.4, 0.3]))   # inclined orbit
        def evalF(self, u, t, out):
            r = np.sqrt(u[:3] @ u[:3])
            out[:3], out[3:] = u[3:], -u[:3]/r**3
            return out
        def evalH(self, u, t):
            return 0.5*(u[3:] @ u[3:]) - 1.0/np.sqrt(u[:3] @ u[:3])

    op = Kepler3D()
    E = op.evalH(op.u0, None)
    assert op.getPeriod() == pytest.approx(2*np.pi*(-1/(2*E))**1.5, rel=1e-12)

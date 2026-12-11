#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Contains various implementation of :class:`DiffOp` operators for classical Hamiltonian problems.
"""
import numpy as np

from scipy.integrate import quad
from scipy.optimize import brentq

from qmint.diffops import DiffOp, register, T
from qmat.utils import checkOverriding, storeClass


class HamiltonianOp(DiffOp):

    def evalH(self, u, t):
        raise NotImplementedError("evalF must be provided")

    def getPeriod(self):
        r"""Period of the orbit going through :math:`u_0`, from its energy.

        Handles any even-sized state :math:`u=(q,p)` with :math:`n` degrees of
        freedom in a central potential, reduced to the radial coordinate with the
        effective potential :math:`V_{eff}(r)=V(r)+|L|^2/(2r^2)` (for :math:`n=1`
        the angular momentum vanishes and this is the one-dof case). The period is
        the classical quadrature

        .. math::

            T(E) = 2\int_{q_-}^{q_+}\frac{dq}{\sqrt{2(E-V_{eff}(q))}},
            \qquad V_{eff}(q_\pm)=E

        The :math:`1/\sqrt{q-q_\pm}` singularities are removed by the substitution
        :math:`q=q_-+(q_+-q_-)\sin^2\varphi`, and the energy/potential difference is
        evaluated in extended precision, since it cancels near the turning points.

        A subclass that has a closed form (e.g. Kepler's third law) can override it.

        Returns
        -------
        float or None
            The period, or `None` if no turning point is found (unbound orbit).
        """
        ld = np.longdouble
        u0 = np.asarray(self.u0, dtype=ld)
        E = self.evalH(u0, None)

        if u0.size % 2:
            raise ValueError(f"cannot get a period from the energy of a {u0.shape} state")
        n = u0.size//2                        # degrees of freedom
        q, p = u0[:n], u0[n:]
        radial = n > 1                        # central force : reduce to the radius
        q0 = np.sqrt(q @ q)
        angularMomentum2 = (q @ q)*(p @ p) - (q @ p)**2      # |q x p|^2

        def potential(r):
            """effective potential V_eff(r) = V(r) + |L|^2/(2 r^2)"""
            u = np.zeros(2*n, dtype=ld)
            u[0] = r
            return self.evalH(u, None) + angularMomentum2/(2*r**2)

        def isCircular():
            """true if the orbit through u0 is circular : zero radial velocity and
            radial acceleration, the latter read from the vector field"""
            out = np.zeros(2*n, dtype=ld)
            self.evalF(u0, None, out=out)
            rDot = (q @ p)/q0
            rDotDot = (q @ out[n:])/q0 + (p @ p - rDot**2)/q0
            speed = np.sqrt(p @ p)
            return abs(rDot) <= 1e-12*speed and abs(rDotDot)*q0 <= 1e-12*speed**2

        if E - potential(q0) <= 0:
            # u0 sits on a turning point
            if radial and angularMomentum2 > 0 and isCircular():
                # no turning point at all : T = 2*pi/theta_dot, theta_dot = |L|/r^2
                return float(2*np.pi*q0**2/np.sqrt(angularMomentum2))
            # start the search strictly inside the well, where V decreases
            eps = ld(1e-4)*(1 + abs(q0))
            qIn = q0 - eps if potential(q0 - eps) < potential(q0 + eps) else q0 + eps
        else:
            qIn = q0

        def turningPoint(side):
            """turning point V=E on one side of qIn (side = +1 or -1)"""
            inside, step = qIn, ld(0.1)*max(abs(q0), ld(1.))
            for _ in range(100):
                outside = inside + side*step
                if E - potential(outside) < 0:
                    a, b = float(min(inside, outside)), float(max(inside, outside))
                    return ld(brentq(lambda r: E - potential(ld(r)), a, b,
                                     xtol=1e-16, rtol=1e-15))
                # no level E that far away : unbound on this side
                if abs(outside) > ld(1e6)*max(ld(1.), abs(q0)):
                    return None
                inside, step = outside, ld(2.)*step
                if radial and side*outside < 0:   # do not jump over the r=0 singularity
                    step = min(step, ld(0.5)*abs(outside))
            return None

        qMinus, qPlus = turningPoint(-1), turningPoint(1)
        if qMinus is None or qPlus is None:
            return None

        def smooth(phi):
            """integrand without the endpoint singularities, in the phi variable"""
            r = qMinus + (qPlus - qMinus)*np.sin(phi)**2
            return float(np.sqrt((r - qMinus)*(qPlus - r)/(2*(E - potential(r)))))

        return 4*quad(smooth, 0, np.pi/2, limit=200)[0]


HAMILTONIAN_OPS: dict[str, type[HamiltonianOp]] = {}

def registerHamiltonian(cls: type[T]) -> type[T]:
    """Class decorator to register a specialized :class:`HamiltonianOp` class in `qmint`"""
    register(cls)
    checkOverriding(cls, "evalH", mroIndex=-3)
    storeClass(cls, HAMILTONIAN_OPS)
    return cls


@registerHamiltonian
class HarmonicOscillator(HamiltonianOp):
    r"""
    TODO
    """
    def __init__(self):
        u0 = np.array([1, 0], dtype=float)
        super().__init__(u0)

    def evalF(self, u, t, out):
        out[0] = u[1]
        out[1] = -u[0]
        return out

    def evalH(self, u, t):
        return 0.5 * (u[0] ** 2 + u[1] ** 2)



@registerHamiltonian
class Kepler(HamiltonianOp):
    r"""
    TODO
    """
    def __init__(self):
        u0 = np.array([1.0, 0.0, 0.0, 0.5], dtype=float)
        super().__init__(u0)

    def evalF(self, u, t, out):
        q1, q2, p1, p2 = u
        r = (q1**2 + q2**2)**0.5
        out[:] = [p1, p2, -q1 / r ** 3, -q2 / r ** 3]
        return out

    def evalH(self, u, t):
        q1, q2, p1, p2 = u
        r = (q1**2 + q2**2)**0.5
        return 0.5*(p1**2 + p2**2) - 1.0/r

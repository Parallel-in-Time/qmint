#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Time-steppers for the Dahlquist equation based on :math:`Q` coefficients,
also implementing SDC sweeps with given :math:`Q_\Delta` coefficients.
"""
import numpy as np

import qmint.utils.check as check


class Dahlquist():
    r"""
    Time-stepper for the vectorized Dahlquist equation

    .. math::

        \frac{du}{dt} = \lambda u, \quad u(0)=u_0, \quad t \in [0,T].

    It can be used to solve the equation with multiple :math:`\lambda`
    values (multiple trajectories) using efficient vectorized
    computation.
    Furthermore, it has no restriction on the used
    :math:`Q` and :math:`Q_\Delta` matrices (can be dense),
    which is not the case for the generic
    :class:`CoeffSolver` used with
    :class:`qmat.solvers.generic.diffops.Dahlquist`.

    Parameters
    ----------
    lam : scalar or array
        Value(s) used for :math:`\lambda`.
    u0 : scalar or array, optional
        Initial value :math:`\lambda`, must be compatible with `lam`.
        The default is 1.
    tEnd : float, optional
        Final simulation time :math:`T`. The default is 1.
    nSteps : float, optional
        Number of time-step to solve. The default is 1.
    """
    def __init__(self, lam, u0=1, tEnd=1, nSteps=1):
        self.u0 = u0
        """initial solution value"""

        self.tEnd = tEnd
        """final simulation time"""

        self.nSteps = nSteps
        """number of time-steps"""

        self.dt = tEnd/nSteps
        """time-step size"""

        self.lam = np.asarray(lam)
        r"""array storing the :math:`\lambda` values"""
        try:
            lamU = self.lam*u0
        except:
            raise ValueError("error when computing lam*u0")
        self.uShape = tuple(lamU.shape)
        """shape of the solution at a given time"""
        self.dtype = lamU.dtype
        """solution datatype"""


    def run(self, Q, weights):
        r"""
        Run the time-stepper for all :math:`\lambda` using a direct solve of the :math:`Q` matrix.
        For each time-step it solves :

        .. math::

            (I - \Delta{t}\lambda Q){\bf u} = {\bf u}_0,

        where :math:`{\bf u}_0` is the vector containing the initial solution
        of the time-step in each entry.
        The next step solution is computed using the **step update** :

        .. math::

            u_1 = u_0 + \Delta{t}\lambda{\bf w}^T{\bf u},

        or simply use the last **node solution** :math:`{\bf u}[-1]` if
        no weights are given (`weights=None`).

        Parameters
        ----------
        Q : 2D array-like
            The :math:`Q` coefficients.
        weights : 1D array-like or None
            Quadrature weights associated to the nodes.
            If None, do not use them for the step update
            (requires last node equal to 1)

        Returns
        -------
        uNum : np.ndarray
            The solution at each time-steps (+ initial solution).
        """
        nNodes, Q, weights = check.checkCoeff(Q, weights)

        # Collocation problem matrix
        A = np.eye(nNodes) - self.lam[..., None, None]*self.dt*Q

        uNum = np.zeros((self.nSteps+1, *self.uShape), dtype=self.dtype)
        uNum[0] = self.u0

        for i in range(self.nSteps):
            b = np.ones(nNodes)*uNum[i][..., None]
            uNodes = np.linalg.solve(A, b[..., None])[..., 0]
            if weights is not None:
                uNum[i+1] = uNum[i]
                uNum[i+1] += self.dt*np.dot(self.lam[..., None]*uNodes, weights)
            else:
                uNum[i+1] = uNodes[..., -1]

        return uNum


    def runSDC(self, Q, weights, QDelta, nSweeps):
        r"""
        Run the time-stepper for all :math:`\lambda` using SDC sweeps.
        For each time-step and sweep :math:`k`, it solves :

        .. math::

            (I - \Delta{t}\lambda Q_\Delta){\bf u}^{k+1}
            = {\bf u}_0 + \Delta{t}\lambda(Q - Q_\Delta){\bf u}^{k},

        where :math:`{\bf u}_0` is the vector containing the initial solution
        of the time-step in each entry and :math:`{\bf u}^0 = {\bf u}_0`
        (copy initialization).

        The next step solution is computed using the **step update** :

        .. math::

            u_1 = u_0 + \Delta{t}\lambda{\bf w}^T{\bf u}^{K},

        where :math:`K` is the total number of sweeps.
        If no weights are given (`weights=None`), it simply uses the last
        **node solution** :math:`{\bf u}[-1]`.

        Parameters
        ----------
        Q : 2D array-like
            The :math:`Q` coefficients.
        weights : 1D array-like or None
            Quadrature weights associated to the nodes.
            If None, do not use them for the step update
            (requires last node equal to 1)
        QDelta : 2D or 3D array-like
            The :math:`Q_\Delta` coefficients (3D if changes with sweeps).
        nSweeps : int
            Number of sweeps.

        Returns
        -------
        uNum : np.ndarray
            The solution at each time-steps (+ initial solution).
        """
        nNodes, Q, weights, QDelta, nSweeps = check.checkCoeffSDC(
            Q, weights, QDelta, nSweeps)

        # Preconditioner for each sweeps
        P = np.eye(nNodes)[None, ...] \
            - self.lam[..., None, None, None]*self.dt*QDelta

        uNum = np.zeros((self.nSteps+1, *self.uShape), dtype=self.dtype)
        uNum[0] = self.u0

        for i in range(self.nSteps):

            uNodes = np.ones(nNodes)*uNum[i][..., None]
            uNodes = uNodes[..., :, None]   # shape [..., nNodes, 1]

            for k in range(nSweeps):

                b = uNum[i][..., None, None] \
                    + self.lam[..., None, None]*self.dt*(Q - QDelta[k]) @ uNodes

                # b has shape [..., nNodes, 1]
                # P[k] has shape [..., nNodes, nNodes]
                # output has shape [..., nNodes, 1]
                uNodes = np.linalg.solve(P[..., k, :, :], b)

            uNodes = uNodes[..., :, 0]  # back to shape [..., nNodes]

            if weights is None:
                uNum[i+1] = uNodes[..., -1]
            else:
                uNum[i+1] = uNum[i]
                uNum[i+1] += self.dt*np.dot(self.lam[..., None]*uNodes, weights)

        return uNum


class DahlquistIMEX():
    r"""
    Time-stepper for the IMEX Dahlquist equation

    .. math::

        \frac{du}{dt} = (\lambda_I + \lambda_E) u,
        \quad u(0)=u_0, \quad t \in [0,T].

    It can be used to solve the equation with multiple :math:`\lambda_I`
    and / or :math:`\lambda_E` values (multiple trajectories).

    Parameters
    ----------
    lamI : TYPE
        Value(s) used for :math:`\lambda_I`..
    lamE : scalar or array
        Value(s) used for :math:`\lambda_E`.
    u0 : scalar or array, optional
        Initial value :math:`\lambda`, must be compatible with `lam`.
        The default is 1.
    tEnd : float, optional
        Final simulation time :math:`T`. The default is 1.
    nSteps : float, optional
        Number of time-step to solve. The default is 1.
    """
    def __init__(self, lamI, lamE, u0=1, tEnd=1, nSteps=1):
        self.u0 = u0
        """initial solution value"""

        self.tEnd = tEnd
        """final simulation time"""

        self.nSteps = nSteps
        """number of time-steps"""

        self.dt = tEnd/nSteps
        """time-step size"""

        self.lamI = np.asarray(lamI)
        r"""array storing the :math:`\lambda_I` values"""
        self.lamE = np.asarray(lamE)
        r"""array storing the :math:`\lambda_E` values"""
        try:
            lamU = (self.lamI + self.lamE)*u0
        except:
            raise ValueError("error when computing (lamI + lamE)*u0")
        self.uShape = tuple(lamU.shape)
        """shape of the solution at one given time"""
        self.dtype = lamU.dtype
        """datatype of the solution array"""


    def run(self, QI, wI, QE, wE):
        r"""
        Run the time-stepper for all :math:`\lambda_I` and :math:`\lambda_E` using direct solve of the :math:`Q^I` and :math:`Q^E` matrices.
        For each time-step it solves :

        .. math::

            (I - \lambda_I Q^I - \lambda_E Q^E){\bf u} = {\bf u}_0

        where :math:`{\bf u}_0` is the vector containing the initial solution
        of the time-step in each entry.
        The next step solution is computed using the IMEX **step update** :

        .. math::

            u_1 = u_0 + \Delta{t}\lambda_I{\bf w}_I^T{\bf u}
            + \Delta{t}\lambda_E{\bf w}_E^T{\bf u},

        or simply use the last **node solution** :math:`{\bf u}[-1]` if
        no weights are given (`wI=wE=None`).

        Parameters
        ----------
        QI : 2D array-like
            :math:`Q^I` coefficients used for :math:`\lambda_I`.
        wI : 1D array-like or None
            Weights used for the step update on :math:`\lambda_I`.
            If None, then step update is not done.
        QE : 2D array-like
            :math:`Q^E` coefficients used for :math:`\lambda_E`.
        wE : 1D array-like or None
            Weights used for the step update on :math:`\lambda_E`.
            If None, then step update is not done.

        Returns
        -------
        uNum : np.ndarray
            The solution at each time-steps (+ initial solution).
        """
        nNodes, QI, wI, QE, wE, useWeights = check.checkCoeff_IMEX(QI, wI, QE, wE)

        # Collocation problem matrix
        A = np.eye(nNodes) \
            - self.lamI[..., None, None]*self.dt*QI \
            - self.lamE[..., None, None]*self.dt*QE

        # Solution vector for each time-step
        uNum = np.zeros((self.nSteps+1, *self.uShape), dtype=self.dtype)
        uNum[0] = self.u0

        # Time-stepping loop
        for i in range(self.nSteps):

            b = np.ones(nNodes)*uNum[i][..., None]
            uNodes = np.linalg.solve(A, b[..., None])[..., 0]

            if useWeights:
                uNum[i+1] = uNum[i]
                uNum[i+1] += self.dt*np.dot(self.lamI[..., None]*uNodes, wI)
                uNum[i+1] += self.dt*np.dot(self.lamE[..., None]*uNodes, wE)
            else:
                uNum[i+1] = uNodes[..., -1]

        return uNum


    def runSDC(self, Q, weights, QDeltaI, QDeltaE, nSweeps, theta=0, epsilon=0,
               sAdv=0):
        r"""
        Run the time-stepper for all :math:`\lambda_I` and :math:`\lambda_E` using SDC sweeps.
        For each time-step and sweep :math:`k` it solves :

        .. math::

            (I - \Delta{t}\lambda_I Q_\Delta^I - \Delta{t}\lambda_E Q_\Delta^E){\bf u}^{k+1}
            = {\bf u}_0 + \Delta{t}\left[
                \lambda Q - \lambda_I Q_\Delta^I - \lambda_E Q_\Delta^E\right]
            {\bf u}^{k},

        where :math:`{\bf u}_0` is the vector containing the initial solution
        of the time-step in each entry and :math:`{\bf u}^0 = {\bf u}_0`
        (copy initialization).
        The next step solution is computed using the **step update** :

        .. math::

            u_1 = u_0 + \Delta{t}\lambda{\bf w}^T{\bf u}^{K},

        where :math:`K` is the total number of sweeps.
        If no weights are given (`weights=None`), it simply uses the last
        **node solution** :math:`{\bf u}[-1]`.

        Parameters
        ----------
        Q : 2D array-like
            The :math:`Q` coefficients.
        weights : 1D array-like or none
            Quadrature weights associated to the nodes. If None, last node is
            used for the step update.
        QDeltaI : 2D or 3D array-like
            The :math:`Q_\Delta^I` coefficients used for the :math:`\lambda_I`
            term (3D if changes with sweeps).
        QDeltaE : 2D or 3D array-like
            The :math:`Q_\Delta^E` coefficients used for the :math:`\lambda_E`
            term (3D if changes with sweeps).
        nSweeps : int
            Number of sweeps.
        theta : float or 1D array-like of length nNodes
            Stiller's Lax--Wendroff parameter :math:`\theta_m` at each node
            (in units of the time-step :math:`\Delta t`), entering the implicit
            part as :math:`\frac{\theta_m}{2}\lambda_E^2` on the diagonal of
            node :math:`m` ONLY, on BOTH sides of the sweep equation (added in
            the preconditioner and subtracted in the right-hand side), so the
            fixed point stays the collocation solution (order preserved).
            Pass ``theta=np.diagonal(QDeltaI[0])`` for Stiller's original choice
            :math:`\theta_m = \Delta t_m` (default is 0)
        epsilon : float
            Coefficient for the multiplicative factor :math:`(1+\epsilon)`
            for :math:`\lambda_I` (default is 0)
        sAdv : float
            Fraction of the explicit advection moved into the implicit
            preconditioner on BOTH sides of the sweep equation, i.e.
            :math:`Q_\Delta^E \to Q_\Delta^E + s_{Adv} Q_\Delta^I` in both the
            preconditioner and the right-hand side; per mode this adds
            :math:`s_{Adv}\, z_E` to :math:`z_I`, and the fixed point stays the
            collocation solution (order preserved) (default is 0)

        Returns
        -------
        uNum : np.ndarray
            The solution at each time-steps (+ initial solution).
        """
        nNodes, Q, weights, QDeltaI, QDeltaE, nSweeps = check.checkCoeffSDC_IMEX(
            Q, weights, QDeltaI, QDeltaE, nSweeps)
        dt, lamI, lamE = self.dt, self.lamI, self.lamE

        if np.any(theta):
            # Stiller LW term, node-local: per-node theta_m (units of dt),
            # diagonal-only factor thetaD[k,m] = theta_m * (QDeltaI[k])[m,m],
            # so that theta_m = Delta t_m = q_m*dt gives (q_m^2/2) z_E^2 per mode
            thetaM = np.broadcast_to(
                np.atleast_1d(np.asarray(theta, dtype=float)), (nNodes,))
            qDiag = np.diagonal(QDeltaI, axis1=-2, axis2=-1)  # (nSweeps, nNodes)
            thetaD = qDiag * thetaM[None, :]  # (nSweeps, nNodes)
            thetaMat = np.eye(nNodes)[None, :, :] * thetaD[..., None, :]  # (nSweeps, nNodes, nNodes)
        else:
            thetaD = np.zeros((nSweeps, nNodes))
            thetaMat = 0.0

        # Preconditioner for each sweeps
        P = (np.eye(nNodes)[None, ...]
             - dt * QDeltaI * lamI[..., None, None, None]
             - dt * QDeltaE * lamE[..., None, None, None]
             # -- additional terms
             - epsilon * dt * QDeltaI * lamI[..., None, None, None]     # --> numerical diffusion
             - 0.5 * thetaMat * dt**2 * lamE[..., None, None, None]**2  # --> Stiller term
             - sAdv * dt * QDeltaI * lamE[..., None, None, None]        # --> Advection term
            )

        # P does not depend on the time-step, so its inverse is computed once
        # and reused for all sweeps and all time-steps (batched matmul instead
        # of a batched solve per sweep: ~4x faster for one step, more when
        # amortized over several steps).  Works for any QDelta (dense included),
        # but solving via an explicit inverse loses accuracy if P is badly
        # conditioned, so fall back to np.linalg.solve in that case (cheap
        # condition estimate from the inverse we just computed: inf-norms).
        try:
            PInv = np.linalg.inv(P)
            condEst = (np.abs(P).sum(axis=-1).max(axis=-1)
                       * np.abs(PInv).sum(axis=-1).max(axis=-1)).max()
            useInv = bool(condEst < 1e12)
        except np.linalg.LinAlgError:
            # exactly singular P: fall back to solve
            PInv = None
            useInv = False

        uNum = np.zeros((self.nSteps+1, *self.uShape), dtype=self.dtype)
        uNum[0] = self.u0

        for i in range(self.nSteps):

            uNodes = np.ones(nNodes)*uNum[i][..., None]
            uNodes = uNodes[..., :, None]   # shape [..., nNodes, 1]

            for k in range(nSweeps):

                b = (uNum[i][..., None, None]
                     + lamI[..., None, None] * dt * (Q - QDeltaI[k]) @ uNodes
                     + lamE[..., None, None] * dt * (Q - QDeltaE[k]) @ uNodes
                     # -- additional terms
                     - epsilon * lamI[..., None, None] * dt * (QDeltaI[k] @ uNodes)                 # --> numerical diffusion
                     - 0.5 * dt**2 * lamE[..., None, None]**2 * (thetaD[k][None, :, None] * uNodes) # --> Stiller term
                     - sAdv * dt * lamE[..., None, None]*(QDeltaI[k] @ uNodes)                      # --> Advection term
                    )

                # b has shape [..., nNodes, 1]
                # PInv[k] has shape [..., nNodes, nNodes]
                # output has shape [..., nNodes, 1]
                if useInv:
                    uNodes = PInv[..., k, :, :] @ b
                else:
                    uNodes = np.linalg.solve(P[..., k, :, :], b)

            uNodes = uNodes[..., :, 0]  # back to shape [..., nNodes]

            if weights is None:
                uNum[i+1] = uNodes[..., -1]
            else:
                uNum[i+1] = uNum[i]
                uNum[i+1] += self.dt*np.dot(
                    (self.lamI[..., None] + self.lamE[..., None])*uNodes, weights)

        return uNum


    def runSDCStiller(self, Q, nSweeps, sPredictor=1, sCorrector=1, weights=None):
        r"""
        Run Stiller's original semi-implicit SDC (SDC-SI) for all
        :math:`\lambda_I` and :math:`\lambda_E`: classical marching sweeps
        (subinterval quadrature preconditioner, explicit part evaluated at the
        left node of each subinterval) with the Lax--Wendroff term
        :math:`\frac{\theta_m}{2}\lambda_E^2`, :math:`\theta_m=\Delta t_m`,
        added to the implicit part on BOTH sides of each node equation
        (Stiller's corrector, eq.~(18) of [Stiller 2025]), so the fixed point
        stays the collocation solution (order preserved).

        Per time-step, sweep :math:`k` and node :math:`m` (marching over
        :math:`m`), with :math:`\Delta t_m = q_m\Delta t` and
        :math:`\iota_m = \lambda_I + \frac{\Delta t_m}{2}\lambda_E^2`.

        Predictor (:math:`k=0`), SI1(sPredictor) stages on the subinterval,
        with :math:`u^{(0)}=u_{m-1}` (and :math:`u_{-1}=u_0`):

        .. math::

            u^{(s)} = \frac{u_{m-1} + \Delta t_m\,\lambda_E\,u^{(s-1)}}
                             {1-\Delta t_m\iota_m}

        Corrector (:math:`k\ge 1`), SI1(sCorrector) stages:

        .. math::

            u^{(1)} = \frac{u_{m-1}^{k+1} + S_m^k
                + \Delta t_m[\lambda_E u_{m-1}^{k+1} + \iota_m u^{(1)}]
                - \Delta t_m[\lambda_E u_{m-1}^{k} + \iota_m u_m^{k}]}
                {1-\Delta t_m\iota_m}

            u^{(2)} = \frac{u_{m-1}^{k+1} + S_m^k
                + \Delta t_m[\lambda_E u^{(1)} + \iota_m u^{(2)}]
                - \Delta t_m[\lambda_E u_m^{k} + \iota_m u_m^{k}]}
                {1-\Delta t_m\iota_m}

        .. math::

            S_m^k = \Delta t\sum_i w_{i,m}(\lambda_I+\lambda_E)u_i^k,
            \qquad
            w_{i,m}=\int_{\tau_{m-1}}^{\tau_m}\ell_i(\tau)\,d\tau

        where :math:`w_{i,m}` is row :math:`m` of :math:`Q` minus row
        :math:`m-1`.

        Parameters
        ----------
        Q : 2D array-like
            The collocation :math:`Q` coefficients (rows = quadrature weights
            :math:`\int_0^{\tau_m}\ell_i`).
        nSweeps : int
            Total number of iterations (one predictor + nSweeps-1 correctors).
        sPredictor : int
            Number of stages of the predictor integrator SI1 (1 or 2).
        sCorrector : int
            Number of stages of the corrector integrator SI1 (1 or 2).
        weights : 1D array-like or None
            Quadrature weights for the step update. If None (default), the
            last node is used (right Radau).

        Returns
        -------
        uNum : np.ndarray
            The solution at each time-steps (+ initial solution).
        """
        Q = np.asarray(Q)
        nNodes = Q.shape[0]
        nodes = Q.sum(axis=1)
        qm = np.diff(np.concatenate(([0.0], nodes)))*self.dt   # Delta t_m
        w = Q - np.vstack([np.zeros((1, nNodes)), Q[:-1]])     # w_{i,m}
        # per-node implicit eigenvalue with the LW term, shape (..., nNodes)
        im = self.lamI[..., None] + 0.5*qm*self.lamE[..., None]**2
        lam = self.lamI + self.lamE

        uNum = np.zeros((self.nSteps+1, *self.uShape), dtype=self.dtype)
        uNum[0] = self.u0

        for i in range(self.nSteps):

            uNodes = np.ones(nNodes)*uNum[i][..., None]   # shape [..., nNodes]

            for k in range(nSweeps):

                uOld = uNodes
                uNew = np.zeros_like(uOld)

                for m in range(nNodes):

                    u0step = uNum[i]                        # shape (...)
                    um1New = uNew[..., m-1] if m > 0 else u0step
                    um1Old = uOld[..., m-1] if m > 0 else u0step
                    lamE = self.lamE                        # shape (...)
                    im_m = im[..., m]                       # shape (...)
                    denom = 1 - qm[m]*im_m

                    if k == 0:
                        # predictor: SI1(sPredictor) stages on the subinterval
                        us = um1New
                        for s in range(sPredictor):
                            exArg = um1New if s == 0 else us
                            us = (um1New + qm[m]*lamE*exArg)/denom
                        uNew[..., m] = us
                    else:
                        # corrector: SI1(sCorrector) stages
                        S = self.dt*np.einsum(
                            "j,...j->...", w[m], lam[..., None]*uOld)
                        us = um1New
                        for s in range(sCorrector):
                            exNew = um1New if s == 0 else us
                            exOld = um1Old if s == 0 else uOld[..., m]
                            us = (um1New + S + qm[m]*lamE*exNew
                                  - qm[m]*(lamE*exOld + im_m*uOld[..., m]))/denom
                        uNew[..., m] = us

                uNodes = uNew

            if weights is None:
                uNum[i+1] = uNodes[..., -1]
            else:
                uNum[i+1] = uNum[i]
                uNum[i+1] += self.dt*np.dot(lam[..., None]*uNodes, weights)

        return uNum

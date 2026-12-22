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
               sAdv=0, init="copy", sPredictor=1, sCorrector=1):
        r"""
        Run the time-stepper for all :math:`\lambda_I` and :math:`\lambda_E` using SDC sweeps.
        For each time-step and sweep :math:`k` it solves :

        .. math::

            (I - \Delta{t}\lambda_I Q_\Delta^I - \Delta{t}\lambda_E Q_\Delta^E){\bf u}^{k+1}
            = {\bf u}_0 + \Delta{t}\left[
                \lambda Q - \lambda_I Q_\Delta^I - \lambda_E Q_\Delta^E\right]
            {\bf u}^{k},

        where :math:`{\bf u}_0` is the vector containing the initial solution
        of the time-step in each entry.  The next step solution is computed
        using the **step update** :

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
        theta : float, 1D array-like of length nNodes, or 2D (nNodes, nNodes)
            Stiller's Lax--Wendroff term, added on BOTH sides of the sweep
            equation (in the preconditioner and subtracted in the right-hand
            side), so the fixed point stays the collocation solution (order
            preserved).  A scalar or 1D array gives the node-local diagonal
            form :math:`\frac{\theta_m}{2}\lambda_E^2` on the diagonal of node
            :math:`m` only (with the factor
            :math:`\theta_m (Q_\Delta^I)_{m,m}`, so that
            ``theta=np.diagonal(QDeltaI[0])`` gives :math:`\theta_m=\Delta t_m`,
            i.e. :math:`\frac{q_m^2}{2}z_E^2` per mode).  A full 2D matrix is
            used as-is (same for all sweeps), e.g.
            ``theta=QDeltaI[0]*np.diag(np.diagonal(QDeltaI[0]))`` for the
            marching (node-to-node) form (default is 0)
        epsilon : float
            Coefficient for the multiplicative factor :math:`(1+\epsilon)`
            for :math:`\lambda_I` (default is 0)
        sAdv : float
            Fraction of the explicit advection moved into the implicit
            preconditioner on BOTH sides of the sweep equation, i.e.
            :math:`Q_\Delta^E \to Q_\Delta^E + s_{Adv}\,\Delta t\, Q_\Delta^I`
            in both the preconditioner and the right-hand side; per mode and
            node this adds :math:`s_{Adv}\, q_m\, z_E` to :math:`z_I` (with
            :math:`q_m=(Q_\Delta^I)_{m,m}`), and the fixed point stays the
            collocation solution (order preserved) (default is 0)
        init : str
            Sweep initialization :math:`{\bf u}^0`.  ``"copy"`` (default) copies
            the step solution to all nodes.  ``"stiller"`` runs Stiller's
            SI1(`sPredictor`) marching predictor instead (node-to-node pass
            with zero quadrature residual); with ``QDeltaI`` = full
            backward-Euler matrix, ``QDeltaE`` = full forward-Euler matrix,
            ``theta`` = the full matrix above and ``init="stiller"``, this
            reproduces :meth:`runSDCStiller` with ``sCorrector=1`` exactly.
        sPredictor : int
            Number of stages of the SI1 predictor when ``init="stiller"``
            (default is 1)
        sCorrector : int
            Number of stages of the SI1 corrector per sweep (default is 1).
            With ``sCorrector>1``, each sweep is performed in marching
            (node-to-node) form over the nodes :math:`m` with ``sCorrector``
            stages per subinterval, the explicit part being evaluated at the
            left node for the first stage and at the previous stage
            afterwards --- the multi-stage corrector of :meth:`runSDCStiller`.
            Together with ``init="stiller"``, ``QDeltaI`` = full BE and the
            full-matrix ``theta``, this reproduces :meth:`runSDCStiller`
            exactly.

        Returns
        -------
        uNum : np.ndarray
            The solution at each time-steps (+ initial solution).
        """
        nNodes, Q, weights, QDeltaI, QDeltaE, nSweeps = check.checkCoeffSDC_IMEX(
            Q, weights, QDeltaI, QDeltaE, nSweeps)
        dt, lamI, lamE = self.dt, self.lamI, self.lamE

        if np.any(theta):
            thetaArr = np.asarray(theta, dtype=float)
            if thetaArr.ndim == 2:
                # full (nNodes, nNodes) LW matrix, same for all sweeps
                thetaMat = np.broadcast_to(thetaArr[None, :, :],
                                           (nSweeps, nNodes, nNodes))
            else:
                # Stiller LW term, node-local: per-node theta_m (units of dt),
                # diagonal-only factor thetaD[k,m] = theta_m * (QDeltaI[k])[m,m],
                # so that theta_m = Delta t_m = q_m*dt gives (q_m^2/2) z_E^2 per mode
                thetaM = np.broadcast_to(np.atleast_1d(thetaArr), (nNodes,))
                qDiag = np.diagonal(QDeltaI, axis1=-2, axis2=-1)  # (nSweeps, nNodes)
                thetaD = qDiag * thetaM[None, :]  # (nSweeps, nNodes)
                thetaMat = np.eye(nNodes)[None, :, :] * thetaD[..., None, :]  # (nSweeps, nNodes, nNodes)
        else:
            thetaMat = np.zeros((nSweeps, nNodes, nNodes))

        # Preconditioner for each sweeps
        P = (np.eye(nNodes)[None, ...]
             - dt * QDeltaI * lamI[..., None, None, None]
             - dt * QDeltaE * lamE[..., None, None, None]
             # -- additional terms
             - epsilon * dt * QDeltaI * lamI[..., None, None, None]     # --> numerical diffusion
             - 0.5 * thetaMat * dt**2 * lamE[..., None, None, None]**2  # --> Stiller term
             - sAdv * dt**2 * (QDeltaI @ QDeltaI) * lamE[..., None, None, None]  # --> Advection term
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

            # Sweep initialization
            if init == "stiller":
                # Stiller's SI1(sPredictor) marching predictor (node-to-node
                # pass with zero quadrature residual), instead of copy
                uNodes = self._predictorStiller(Q, uNum[i], sPredictor)
            else:
                # Copy initialization
                uNodes = np.ones(nNodes)*uNum[i][..., None]

            uNodes = uNodes[..., :, None]   # shape [..., nNodes, 1]
            for k in range(nSweeps):

                uSweep = uNodes   # sweep input u^k, shape [..., nNodes, 1]

                if sCorrector > 1:
                    # Multi-stage SI1 corrector: marching (node-to-node) sweep
                    # over m with sCorrector stages per subinterval, as in
                    # runSDCStiller.  Uses only the diagonal of QDeltaI[k]
                    # (q_m) and the diagonal of thetaMat[k]; QDeltaE[k] is not
                    # needed (the explicit part is evaluated at the left node
                    # for stage 0, at the previous stage for stages s>=1).
                    qm_k = np.diagonal(QDeltaI[k])                     # (nNodes,)
                    thD_k = np.diagonal(thetaMat[k])                   # (nNodes,)
                    # per-node implicit eigenvalue (incl. LW and S terms):
                    # thetaD[k,m] = q_m * theta_m  ->  im_m = lamI +
                    # (theta_m/2) dt lamE^2 (+ sAdv q_m dt lamE)
                    theta_m = np.where(qm_k != 0, thD_k/np.where(qm_k != 0, qm_k, 1), 0)
                    im_k = ((1 + epsilon)*lamI[..., None]
                            + 0.5*dt*theta_m*lamE[..., None]**2
                            + sAdv*dt*qm_k*lamE[..., None])
                    w = Q - np.vstack([np.zeros((1, nNodes)), Q[:-1]])  # w_{i,m}
                    lam = lamI + lamE
                    uNew = np.zeros_like(uSweep)
                    for m in range(nNodes):
                        um1New = uNew[..., m-1, 0] if m > 0 else uNum[i]
                        um1Old = uSweep[..., m-1, 0] if m > 0 else uNum[i]
                        denom = 1 - dt*qm_k[m]*im_k[..., m]
                        S = dt*np.einsum("j,...j->...", w[m],
                                         lam[..., None]*uSweep[..., 0])
                        us = um1New
                        for s in range(sCorrector):
                            exNew = um1New if s == 0 else us
                            exOld = um1Old if s == 0 else uSweep[..., m, 0]
                            us = (um1New + S + dt*qm_k[m]*lamE*exNew
                                  - dt*qm_k[m]*(lamE*exOld
                                                + im_k[..., m]*uSweep[..., m, 0]))/denom
                        uNew[..., m, 0] = us
                    uNodes = uNew
                    continue

                b = (uNum[i][..., None, None]
                     + lamI[..., None, None] * dt * (Q - QDeltaI[k]) @ uSweep
                     + lamE[..., None, None] * dt * (Q - QDeltaE[k]) @ uSweep
                     # -- additional terms
                     - epsilon * lamI[..., None, None] * dt * (QDeltaI[k] @ uSweep)                 # --> numerical diffusion
                     - 0.5 * dt**2 * lamE[..., None, None]**2 * (thetaMat[k] @ uSweep)              # --> Stiller term
                     - sAdv * dt**2 * lamE[..., None, None]*(QDeltaI[k] @ QDeltaI[k] @ uSweep)      # --> Advection term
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


    def runSDC_2(self, Q, weights, QDeltaI, QDeltaE, nSweeps, theta=0, epsilon=0,
                 sAdv=0, init="copy", sPredictor=1, sCorrector=1):
        r"""
        Run the IMEX SDC sweeps assuming **lower-triangular** :math:`Q_\Delta`
        matrices (the general SDC case), so that the sweep matrix is lower
        triangular and each sweep is a forward substitution over the nodes:
        the preconditioner is **never inverted** (and never solved), each
        node update costs :math:`O(M)` per mode instead of :math:`O(M^3)`.

        Same sweeps, parameters and results as :meth:`runSDC` (which it
        reproduces exactly, up to round-off, for lower-triangular
        :math:`Q_\Delta^I`, :math:`Q_\Delta^E` and a triangular ``theta``);
        use :meth:`runSDC` for dense :math:`Q_\Delta` matrices.

        Per time-step and sweep :math:`k`, the zero-to-node system

        .. math::

            P_k {\bf u}^{k+1} = {\bf b}_k,
            \qquad
            P_k = I - \Delta t Q_\Delta^I[k]\lambda_I(1+\epsilon)
            - \Delta t Q_\Delta^E[k]\lambda_E
            - \tfrac{1}{2}\theta_{\rm mat}[k]\Delta t^2\lambda_E^2
            - s_{Adv} Q_\Delta^I[k]^2\Delta t^2\lambda_E,

        is lower triangular, and node :math:`m` is computed from
        :math:`b_m`, the already computed :math:`u_j^{k+1}` (:math:`j<m`)
        and row :math:`m` of :math:`P_k`.

        Parameters
        ----------
        Q : 2D array-like
            The :math:`Q` coefficients.
        weights : 1D array-like or none
            Quadrature weights associated to the nodes. If None, last node is
            used for the step update.
        QDeltaI : 2D or 3D array-like
            Lower-triangular :math:`Q_\Delta^I` coefficients (3D if changes
            with sweeps).  A `ValueError` is raised if the upper triangle is
            not zero.
        QDeltaE : 2D or 3D array-like
            Lower-triangular :math:`Q_\Delta^E` coefficients (3D if changes
            with sweeps).
        nSweeps : int
            Number of sweeps.
        theta : float, 1D array-like of length nNodes, or 2D (nNodes, nNodes)
            Stiller's Lax--Wendroff term, added on BOTH sides (see
            :meth:`runSDC`).  Scalar or 1D array gives the node-local
            diagonal form; a 2D matrix is allowed only if lower triangular
            (with ``sCorrector=1``; with ``sCorrector>1`` only its diagonal
            is used by the marching corrector, so any 2D matrix is fine).
        epsilon : float
            Coefficient of the multiplicative factor :math:`(1+\epsilon)`
            for :math:`\lambda_I`, on BOTH sides (default is 0)
        sAdv : float
            Fraction of the explicit advection moved into the implicit
            preconditioner on BOTH sides (default is 0)
        init : str
            Sweep initialization: ``"copy"`` (default) or ``"stiller"`` (see
            :meth:`runSDC`).
        sPredictor : int
            Number of stages of the SI1 predictor when ``init="stiller"``
            (default is 1)
        sCorrector : int
            Number of stages of the SI1 corrector per sweep (default is 1).
            With ``sCorrector>1`` each sweep is done in marching
            (node-to-node) form, as in :meth:`runSDC`.

        Returns
        -------
        uNum : np.ndarray
            The solution at each time-steps (+ initial solution).
        """
        nNodes, Q, weights, QDeltaI, QDeltaE, nSweeps = check.checkCoeffSDC_IMEX(
            Q, weights, QDeltaI, QDeltaE, nSweeps)
        dt, lamI, lamE = self.dt, self.lamI, self.lamE

        if np.any(theta):
            thetaArr = np.asarray(theta, dtype=float)
            if thetaArr.ndim == 2:
                # full (nNodes, nNodes) LW matrix, same for all sweeps
                thetaMat = np.broadcast_to(thetaArr[None, :, :],
                                           (nSweeps, nNodes, nNodes))
            else:
                # node-local diagonal form, thetaD[k,m] = theta_m*(QDeltaI[k])[m,m]
                thetaM = np.broadcast_to(np.atleast_1d(thetaArr), (nNodes,))
                qDiag = np.diagonal(QDeltaI, axis1=-2, axis2=-1)  # (nSweeps, nNodes)
                thetaD = qDiag * thetaM[None, :]  # (nSweeps, nNodes)
                thetaMat = np.eye(nNodes)[None, :, :] * thetaD[..., None, :]
        else:
            thetaMat = np.zeros((nSweeps, nNodes, nNodes))

        # Contract: lower-triangular preconditioners, so that the sweep matrix
        # P below is lower triangular and each sweep is a forward substitution
        # (no inverse, no linear solve).  A 2D theta keeps P triangular only if
        # it is itself lower triangular; with sCorrector>1 the marching
        # corrector uses only the diagonal of thetaMat, so P is not needed.
        if not (check.lowerTri(QDeltaI) and check.lowerTri(QDeltaE)):
            raise ValueError(
                "runSDC_2 requires lower-triangular QDeltaI/QDeltaE matrices; "
                "use runSDC for dense QDelta matrices")
        if sCorrector == 1 and not check.lowerTri(thetaMat):
            raise ValueError(
                "runSDC_2 with sCorrector=1 requires a lower-triangular theta "
                "(scalar or 1D array); use runSDC or sCorrector>1 for a full "
                "theta matrix")

        # Sweep (preconditioner) matrix, lower triangular; only its rows are
        # used in the forward substitution below, it is never inverted
        if sCorrector == 1:
            P = (np.eye(nNodes)[None, ...]
                 - dt * QDeltaI * lamI[..., None, None, None]
                 - dt * QDeltaE * lamE[..., None, None, None]
                 # -- additional terms
                 - epsilon * dt * QDeltaI * lamI[..., None, None, None]     # --> numerical diffusion
                 - 0.5 * thetaMat * dt**2 * lamE[..., None, None, None]**2  # --> Stiller term
                 - sAdv * dt**2 * (QDeltaI @ QDeltaI) * lamE[..., None, None, None]  # --> Advection term
                )

        uNum = np.zeros((self.nSteps+1, *self.uShape), dtype=self.dtype)
        uNum[0] = self.u0

        for i in range(self.nSteps):

            # Sweep initialization
            if init == "stiller":
                uNodes = self._predictorStiller(Q, uNum[i], sPredictor)
            else:
                # Copy initialization
                uNodes = np.ones(nNodes)*uNum[i][..., None]

            uNodes = uNodes[..., :, None]   # shape [..., nNodes, 1]
            for k in range(nSweeps):

                uSweep = uNodes   # sweep input u^k, shape [..., nNodes, 1]

                if sCorrector > 1:
                    # Multi-stage SI1 corrector: marching (node-to-node) sweep
                    # over m with sCorrector stages per subinterval, as in
                    # runSDCStiller.  Uses only the diagonal of QDeltaI[k]
                    # (q_m) and the diagonal of thetaMat[k]; QDeltaE[k] is not
                    # needed (the explicit part is evaluated at the left node
                    # for stage 0, at the previous stage for stages s>=1).
                    qm_k = np.diagonal(QDeltaI[k])                     # (nNodes,)
                    thD_k = np.diagonal(thetaMat[k])                   # (nNodes,)
                    # per-node implicit eigenvalue (incl. LW and S terms):
                    # thetaD[k,m] = q_m * theta_m  ->  im_m = lamI +
                    # (theta_m/2) dt lamE^2 (+ sAdv q_m dt lamE)
                    theta_m = np.where(qm_k != 0, thD_k/np.where(qm_k != 0, qm_k, 1), 0)
                    im_k = ((1 + epsilon)*lamI[..., None]
                            + 0.5*dt*theta_m*lamE[..., None]**2
                            + sAdv*dt*qm_k*lamE[..., None])
                    w = Q - np.vstack([np.zeros((1, nNodes)), Q[:-1]])  # w_{i,m}
                    lam = lamI + lamE
                    uNew = np.zeros_like(uSweep)
                    for m in range(nNodes):
                        um1New = uNew[..., m-1, 0] if m > 0 else uNum[i]
                        um1Old = uSweep[..., m-1, 0] if m > 0 else uNum[i]
                        denom = 1 - dt*qm_k[m]*im_k[..., m]
                        S = dt*np.einsum("j,...j->...", w[m],
                                         lam[..., None]*uSweep[..., 0])
                        us = um1New
                        for s in range(sCorrector):
                            exNew = um1New if s == 0 else us
                            exOld = um1Old if s == 0 else uSweep[..., m, 0]
                            us = (um1New + S + dt*qm_k[m]*lamE*exNew
                                  - dt*qm_k[m]*(lamE*exOld
                                                + im_k[..., m]*uSweep[..., m, 0]))/denom
                        uNew[..., m, 0] = us
                    uNodes = uNew
                    continue

                b = (uNum[i][..., None, None]
                     + lamI[..., None, None] * dt * (Q - QDeltaI[k]) @ uSweep
                     + lamE[..., None, None] * dt * (Q - QDeltaE[k]) @ uSweep
                     # -- additional terms
                     - epsilon * lamI[..., None, None] * dt * (QDeltaI[k] @ uSweep)                 # --> numerical diffusion
                     - 0.5 * dt**2 * lamE[..., None, None]**2 * (thetaMat[k] @ uSweep)              # --> Stiller term
                     - sAdv * dt**2 * lamE[..., None, None]*(QDeltaI[k] @ QDeltaI[k] @ uSweep)      # --> Advection term
                    )

                # b has shape [..., nNodes, 1]; P[..., k] is lower triangular,
                # so forward substitution over the nodes (no inverse, no solve):
                # u_m = (b_m - sum_{j<m} P[k,m,j] u_j) / P[k,m,m]
                uNew = np.zeros_like(uSweep)
                for m in range(nNodes):
                    rhs = b[..., m, 0]
                    if m > 0:
                        rhs = rhs - np.sum(P[..., k, m, :m]*uNew[..., :m, 0], axis=-1)
                    uNew[..., m, 0] = rhs/P[..., k, m, m]
                uNodes = uNew

            uNodes = uNodes[..., :, 0]  # back to shape [..., nNodes]

            if weights is None:
                uNum[i+1] = uNodes[..., -1]
            else:
                uNum[i+1] = uNum[i]
                uNum[i+1] += self.dt*np.dot(
                    (self.lamI[..., None] + self.lamE[..., None])*uNodes, weights)

        return uNum


    def _predictorStiller(self, Q, u0step, sPredictor):
        r"""Stiller's SI1(sPredictor) marching predictor: node-to-node pass with
        zero quadrature residual, i.e. per node :math:`m`, with
        :math:`\Delta t_m=q_m\Delta t` and
        :math:`\iota_m=\lambda_I+\frac{\Delta t_m}{2}\lambda_E^2`,

        .. math::

            u^{(s)} = \frac{u_{m-1} + \Delta t_m\,\lambda_E\,u^{(s-1)}}
                             {1-\Delta t_m\iota_m},
            \quad u^{(0)}=u_{m-1}\ (u_{-1}=u_0),

        Returns the node vector of shape ``(*u0step.shape, nNodes)``.
        """
        Q = np.asarray(Q)
        nNodes = Q.shape[0]
        nodes = Q.sum(axis=1)
        qm = np.diff(np.concatenate(([0.0], nodes)))*self.dt   # Delta t_m
        im = self.lamI[..., None] + 0.5*qm*self.lamE[..., None]**2
        lamE = self.lamE
        uNew = np.zeros((*u0step.shape, nNodes), dtype=u0step.dtype)
        for m in range(nNodes):
            um1 = uNew[..., m-1] if m > 0 else u0step
            denom = 1 - qm[m]*im[..., m]
            us = um1
            for s in range(sPredictor):
                exArg = um1 if s == 0 else us
                us = (um1 + qm[m]*lamE*exArg)/denom
            uNew[..., m] = us
        return uNew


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

        Equivalence with the zero-to-node (Z2N) formulation
        ----------------------------------------------------
        The marching (node-to-node, N2N) scheme above is exactly the Z2N IMEX
        sweep of :meth:`runSDC`,

        .. math::

            (I - \Delta t Q_\Delta^I \lambda_I - \Delta t Q_\Delta^E \lambda_E)
            {\bf u}^{k+1}
            = {\bf u}_0 + \Delta t\left[(Q-Q_\Delta^I)\lambda_I
            + (Q-Q_\Delta^E)\lambda_E\right]{\bf u}^{k},

        with the lower-triangular preconditioners

        .. math::

            Q_\Delta^I = \mathrm{diag}(\Delta\tau_1,\dots,\Delta\tau_M)
            \quad (\text{backward Euler on each subinterval}),

            Q_\Delta^E = L\,\mathrm{diag}(\Delta\tau_1,\dots,\Delta\tau_M)
            \quad (\text{forward Euler: explicit at the left node } u_{m-1}),

        where :math:`L` is the lower shift matrix and
        :math:`\Delta\tau_m=\tau_m-\tau_{m-1}` (so :math:`\Delta t_m=\Delta\tau_m\Delta t`).
        The Lax--Wendroff term added to the implicit eigenvalue of node
        :math:`m` on BOTH sides, :math:`\lambda_I\to\iota_m=\lambda_I+\frac{\Delta t_m}{2}\lambda_E^2`,
        is in Z2N form the diagonal matrix
        :math:`\frac{\Delta t^2}{2}(Q_\Delta^I)^2\lambda_E^2` added to the
        preconditioner and subtracted on the right-hand side --- i.e. exactly
        the ``theta=np.diagonal(QDeltaI)`` option of :meth:`runSDC`.

        Since both :math:`Q_\Delta` are lower triangular, subtracting row
        :math:`m-1` from row :math:`m` of the Z2N system yields the N2N form
        with :math:`S=Q-\mathrm{shift}(Q)` (the matrix :math:`w` above) and
        :math:`S_\Delta=Q_\Delta-\mathrm{shift}(Q_\Delta)`; only
        :math:`(S_\Delta^I)_{m,m}=\Delta\tau_m` and
        :math:`(S_\Delta^E)_{m,m-1}=\Delta\tau_m` survive, which is precisely
        the marching corrector implemented here (forward substitution over
        :math:`m`).  The SI1(s) predictor is the same N2N pass with zero
        quadrature residual (:math:`S_m=0`), repeated :math:`s` times from the
        left node --- a preconditioner-only iteration that replaces the copy
        initialization :math:`{\bf u}^0={\bf u}_0` of :meth:`runSDC`.
        Both formulations have the same fixed point (the collocation
        solution), so the order is preserved.

        Parameters
        ----------
        Q : 2D array-like
            The collocation :math:`Q` coefficients (rows = quadrature weights
            :math:`\int_0^{\tau_m}\ell_i`).
        nSweeps : int
            Number of corrector sweeps; the initial predictor sweep is run
            once before them and is not counted (consistent with runSDC,
            where the copy initialization is not counted).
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
            lamE = self.lamE                               # shape (...)

            # predictor (k=0): separate loop over the nodes, with
            # SI1(sPredictor) stages on each subinterval
            uNew = np.zeros_like(uNodes)
            for m in range(nNodes):
                u0step = uNum[i]                           # shape (...)
                um1New = uNew[..., m-1] if m > 0 else u0step
                denom = 1 - qm[m]*im[..., m]
                us = um1New
                for s in range(sPredictor):
                    exArg = um1New if s == 0 else us
                    us = (um1New + qm[m]*lamE*exArg)/denom
                uNew[..., m] = us
            uNodes = uNew

            # correctors (k=1..nSweeps): separate loop over the nodes, with
            # SI1(sCorrector) stages on each subinterval; the predictor sweep
            # above is not counted in nSweeps (as the copy initialization is
            # not counted in runSDC)
            for k in range(nSweeps):

                uOld = uNodes
                uNew = np.zeros_like(uOld)

                for m in range(nNodes):
                    u0step = uNum[i]                       # shape (...)
                    um1New = uNew[..., m-1] if m > 0 else u0step
                    um1Old = uOld[..., m-1] if m > 0 else u0step
                    im_m = im[..., m]                      # shape (...)
                    denom = 1 - qm[m]*im_m
                    S = self.dt*np.einsum("j,...j->...", w[m], lam[..., None]*uOld)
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

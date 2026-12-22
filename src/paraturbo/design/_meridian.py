# SPDX-License-Identifier: MIT
"""Conformal meridional coordinates and their shape derivatives.

Every query follows its own physical span, even on non-axisymmetric blade
sections. All span panels share one axial origin so that differences and
absolute values of the conformal coordinate have the same interpretation.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from paraturbo.errors import GeometryError
from paraturbo.geometry.stream import _expm1c, _log1pc, meridional_distance

# Limit the size of dense radius and metric temporaries (~2.4 MB per array).
_DIRECT_ENTRIES = 300_000
# Use the same absolute/relative bound on each interleaved grid. Bisect the
# span enclosure before a panel would need more than 65 axial prefix arrays.
_PREFIX_RTOL = 5e-14
_MAX_PANEL_DEGREE = 64


def _cells(x: NDArray, knots: NDArray) -> NDArray:
    return np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)


def _conformal_span_partial(dz, r, slope, r_p, slope_p):
    metric = np.hypot(1, slope)
    x = slope * dz / r
    small = abs(x) < 1e-4
    safe = np.where(small, 1.0, x)
    dlog = np.where(
        small,
        -0.5 + x * (2 / 3 + x * (-3 / 4 + x * (4 / 5 - 5 / 6 * x))),
        (safe / (1 + safe) - np.log1p(safe)) / safe**2,
    )
    x_p = (slope_p * dz - x * r_p) / r
    return dz / r * (
        (slope / metric * slope_p - metric / r * r_p) * _log1pc(x) + metric * dlog * x_p
    )


class _PrefixTable:
    """Cumulative integrals at the axial knots, local in span only."""

    def __init__(self, z, h, t, eta):
        self.z, self.h, self.t, self.eta = z, h, t, eta
        self.blocks = ()
        self.weights = None
        if len(eta) * len(z) < _DIRECT_ENTRIES:
            self.indices = np.arange(len(eta))
            self.table = self._integrals(eta)
            return

        distinct, inverse = np.unique(eta, return_inverse=True)
        if len(distinct) == 1 or len(distinct) * len(z) < _DIRECT_ENTRIES:
            self.indices = inverse
            self.table = self._integrals(distinct)
            return
        lo, hi = distinct[0], distinct[-1]
        if self._interpolate(lo, hi):
            return

        # A small upstream hub radius may make the global approximation
        # singular just outside the span range. Restrict the panels to the
        # occupied points and keep the original axial reference everywhere.
        middle = lo + 0.5 * (hi - lo)
        left = eta <= middle if middle < hi else eta < hi
        self.blocks = tuple(
            (idx, _PrefixTable(z, h, t, eta[idx]))
            for idx in (np.flatnonzero(left), np.flatnonzero(~left))
        )

    def _interpolate(self, lo, hi):
        n = 8
        coarse = self._integrals(lo + (1 - np.cos(np.pi * np.arange(n + 1) / n)) / 2 * (hi - lo))
        while 2 * n <= _MAX_PANEL_DEGREE:
            mid = -np.cos(np.pi * (np.arange(n) + 0.5) / n)
            exact = self._integrals(lo + (mid + 1) / 2 * (hi - lo))
            error = max(
                np.max(abs(w @ coarse - exact[j]))
                for j, w in enumerate(self._weights(mid, n))
            )
            fine = np.empty((2 * n + 1, len(self.z)))
            fine[::2], fine[1::2] = coarse, exact
            if error < _PREFIX_RTOL * max(1.0, np.max(fine)):
                self.table = fine
                self.weights = self._weights(2 * (self.eta - lo) / (hi - lo) - 1, 2 * n)
                return True
            n *= 2
            coarse = fine
        return False

    @staticmethod
    def _weights(x, n):
        nodes = -np.cos(np.pi * np.arange(n + 1) / n)
        w = (-1.0) ** np.arange(n + 1)
        w[[0, -1]] *= 0.5
        diff = x[:, None] - nodes
        hit = diff == 0
        weights = w / np.where(hit, 1, diff)
        weights = np.where(hit.any(axis=1)[:, None], hit, weights)
        return weights / weights.sum(axis=1, keepdims=True)

    def _integrals(self, spans):
        batch = max(1, _DIRECT_ENTRIES // len(self.z))
        table = np.empty((len(spans), len(self.z)))
        for start in range(0, len(spans), batch):
            idx = slice(start, start + batch)
            radius = self.h + spans[idx, None] * (self.t - self.h)
            table[idx] = meridional_distance(np.broadcast_to(self.z, radius.shape), radius, axis=1)
        return table

    def __call__(self, i):
        if self.blocks:
            result = np.empty(len(i))
            for subset, child in self.blocks:
                result[subset] = child(i[subset])
            return result
        if self.weights is None:
            return self.table[self.indices, i]
        return np.einsum("ij,ji->i", self.weights, self.table[:, i])

    def _span_integrals(self, eta):
        length = np.diff(self.z)
        height = self.t - self.h
        radius = self.h[:-1] + eta[:, None] * height[:-1]
        slope_eta = np.diff(height) / length
        slope = np.diff(self.h) / length + eta[:, None] * slope_eta
        steps = _conformal_span_partial(length, radius, slope, height[:-1], slope_eta)
        return np.pad(np.cumsum(steps, axis=1), ((0, 0), (1, 0)))

    def tangent(self, i, ep):
        if self.blocks:
            result = np.empty_like(ep, dtype=float)
            for subset, child in self.blocks:
                result[subset] = child.tangent(i[subset], ep[subset])
            return result
        if self.weights is not None:
            return self._interpolated_tangent(i, ep)
        result = np.empty(len(i))
        batch = max(1, _DIRECT_ENTRIES // len(self.z))
        for start in range(0, len(i), batch):
            idx = slice(start, start + batch)
            partials = self._span_integrals(self.eta[idx])
            result[idx] = partials[np.arange(len(partials)), i[idx]]
        return result[:, None] * ep

    def _interpolated_tangent(self, i, ep):
        lo, hi = np.argmin(self.eta), np.argmax(self.eta)
        width = self.eta[hi] - self.eta[lo]
        t = (self.eta - self.eta[lo]) / width
        # The interpolation interval follows the current material enclosure.
        tp = (ep - ep[lo] - t[:, None] * (ep[hi] - ep[lo])) / width
        polynomial, node_t, table_p = self._prefix_derivatives
        prefix = np.polynomial.chebyshev.chebval(2 * t - 1, polynomial[:, i], tensor=False)
        left = np.einsum("ij,ji,j->i", self.weights, table_p[:, i], 1 - node_t)
        right = np.einsum("ij,ji,j->i", self.weights, table_p[:, i], node_t)
        return 2 * prefix[:, None] * tp + left[:, None] * ep[lo] + right[:, None] * ep[hi]

    @cached_property
    def _prefix_derivatives(self):
        n = len(self.table) - 1
        nodes = -np.cos(np.pi * np.arange(n + 1) / n)
        coefficients = np.polynomial.chebyshev.chebfit(nodes, self.table, n)
        node_t = (nodes + 1) / 2
        node_eta = self.eta.min() + node_t * np.ptp(self.eta)
        return np.polynomial.chebyshev.chebder(coefficients), node_t, self._span_integrals(node_eta)


class _MeridianFamily:
    """Piecewise conical stream integrals at each point's actual physical span.

    The local segment integral and inverse are analytic. For dense imported walls
    the cumulative integral at each upstream vertex is smooth in span. Interpolate
    these constants on Chebyshev nodes, checking interleaved nodes before use.
    """

    def __init__(self, blade, eta):
        hub, tip = blade.hub, blade.casing
        lo = max(hub.points[0, 0], tip.points[0, 0])
        hi = min(hub.points[-1, 0], tip.points[-1, 0])
        knots = np.union1d(hub.points[:, 0], tip.points[:, 0])
        self.z = knots[(knots >= lo) & (knots <= hi)]
        self.h, self.t = hub(self.z), tip(self.z)
        emin, emax = eta.min(), eta.max()
        positive = (
            np.minimum(self.h + emin * (self.t - self.h), self.h + emax * (self.t - self.h)) > 0
        )
        if not positive.any() or not positive[np.argmax(positive) :].all():
            raise GeometryError("Supply continuous positive-radius blade meridians.")
        self.z, self.h, self.t = self.z[positive], self.h[positive], self.t[positive]
        self.eta = eta
        self._prefix = _PrefixTable(self.z, self.h, self.t, self.eta)

    def _segment(self, i):
        drh, drt = self.h[i + 1] - self.h[i], self.t[i + 1] - self.t[i]
        r = self.h[i] + self.eta * (self.t[i] - self.h[i])
        slope = (drh + self.eta * (drt - drh)) / (self.z[i + 1] - self.z[i])
        return r, slope

    def coordinates(self, z):
        if np.any((z < self.z[0]) | (z > self.z[-1])):
            raise GeometryError("Material point leaves the axial channel. Check the blade extent.")
        i = _cells(z, self.z)
        r, slope = self._segment(i)
        dz = z - self.z[i]
        return self._prefix(i) + dz * np.hypot(1, slope) / r * _log1pc(slope * dz / r)

    def tangent(self, z, zp, ep):
        """Return the z partial and total tangent of the tabulated coordinate."""
        i = _cells(z, self.z)
        r, slope = self._segment(i)
        dz = z - self.z[i]
        height = self.t - self.h
        slope_p = np.diff(height) / np.diff(self.z)
        dq_deta = _conformal_span_partial(dz, r, slope, height[i], slope_p[i])
        qz = np.hypot(1, slope) / (r + slope * dz)
        q_p = qz[:, None] * zp + dq_deta[:, None] * ep
        return qz, q_p + self._prefix.tangent(i, ep)

    def inverse(self, q):
        low = np.zeros(len(q), dtype=int)
        high = np.full(len(q), len(self.z) - 1)
        if np.any((q < -1e-13) | (q > self._prefix(high) + 1e-13)):
            raise GeometryError("Section leaves the axial channel. Reduce sweep or stagger.")
        while np.max(high - low) > 1:
            mid = (low + high) // 2
            right = self._prefix(mid) <= q
            low, high = np.where(right, mid, low), np.where(right, high, mid)
        r, slope = self._segment(low)
        metric = np.hypot(1, slope)
        step = (q - self._prefix(low)) / metric
        dz = r * step * _expm1c(slope * step)
        return self.z[low] + dz


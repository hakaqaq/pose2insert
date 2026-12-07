"""Map a normalized Fixture-frame Plug command to the bounded-reference TCP command."""
import math

import numpy as np
from scipy.optimize import brentq

from .sequence_capture import ACTION_M, ACTION_RAD


def plug_to_tcp(command, lever):
    """lever is the vector from bounded-reference TCP to Plug origin, expressed in F."""
    a = np.asarray(command, dtype=np.float64)
    r = np.asarray(lever, dtype=np.float64)
    if a.shape != (6,) or r.shape != (3,) or not np.isfinite(r).all() or not (np.abs(a) <= 1).all():
        raise ValueError("Expected one finite normalized command and one finite lever")
    theta = np.linalg.norm(a[3:]) * ACTION_RAD
    if theta == 0:
        return a.astype(np.float32), 1.
    axis = a[3:] * (ACTION_RAD / theta)
    u = np.cross(axis, r) / ACTION_M
    v = -np.cross(axis, u)

    def translation(t):
        # t*dp + r - Exp(t*dw)r; half-angle avoids cancellation near zero.
        angle = theta*t
        return t*a[:3] - math.sin(angle)*u + 2*math.sin(angle/2)**2*v

    xyz = translation(1.)
    if (np.abs(xyz) <= 1).all():
        return np.r_[xyz, a[3:]].astype(np.float32), 1.

    # Each component is monotone between its derivative zeros. Intersect the
    # three feasible intervals on each piece, inspecting largest scales first.
    cuts = [0., 1.]
    for dp, cos_coeff, sin_coeff in zip(a[:3], -theta*u, theta*v):
        amp = math.hypot(cos_coeff, sin_coeff)
        if amp and abs(dp) < amp:
            phase = math.atan2(sin_coeff, cos_coeff)
            offset = math.acos(-dp/amp)
            for root in (phase-offset, phase+offset):
                angle = root % math.tau
                if 0 < angle < theta:
                    cuts.append(angle/theta)
    cuts.sort()
    for lo, hi in reversed(list(zip(cuts, cuts[1:]))):
        lower, upper = lo, hi
        for j, (x, y) in enumerate(zip(translation(lo), translation(hi))):
            if min(x, y) > 1 or max(x, y) < -1:
                break
            if abs(x) > 1:
                bound = math.copysign(1., x)
                lower = max(lower, brentq(lambda t: translation(t)[j]-bound, lo, hi, xtol=1e-15))
            if abs(y) > 1:
                bound = math.copysign(1., y)
                upper = min(upper, brentq(lambda t: translation(t)[j]-bound, lo, hi, xtol=1e-15))
            if lower > upper:
                break
        else:
            tcp = np.r_[translation(upper), upper*a[3:]].astype(np.float32)
            if np.any(np.abs(tcp) > 1):
                raise ArithmeticError("Scaled TCP action outside actuator bounds")
            return tcp, upper
    raise ArithmeticError("Missing feasible zero scale")

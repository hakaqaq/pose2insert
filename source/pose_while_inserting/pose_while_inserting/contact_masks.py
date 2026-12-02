"""WS/R1.5 full-frame support extraction and candidate comparison (left, right)."""
from pathlib import Path

import numpy as np
from scipy import ndimage

CONTACT_M = 10e-6
DICE_WEIGHT = 1.0
BOUNDARY_WEIGHT = 1.0
WEIGHTS = Path(__file__).with_name('data') / 'r15_mask_weights.npy'


def geometric_mask(height_m, valid):
    return (height_m > CONTACT_M) & valid


def _features(image, reference, valid):
    # Proxy lighting encodes slopes. Integrate each channel as an x or y gradient
    # using the Poisson inverse on a padded field. Fit their mixing on calibration only.
    diff = np.where(valid[..., None], image.astype(np.float32) - reference, 0)
    h, w = valid.shape
    shape = (2*h, 2*w)
    ky = 2*np.pi*np.fft.fftfreq(shape[0])[:, None]
    kx = 2*np.pi*np.fft.rfftfreq(shape[1])[None, :]
    k2 = kx**2 + ky**2
    k2[0, 0] = 1
    features = []
    for signal in (diff, np.sign(diff) * np.sqrt(np.abs(diff))):
        spectrum = np.fft.rfft2(signal, s=shape, axes=(0, 1))
        for k in (kx, ky):
            potential = np.fft.irfft2(spectrum * (-1j*k/k2)[..., None], s=shape, axes=(0, 1))
            features.append(potential[:h, :w] - potential[h:, w:].mean(axis=(0, 1)))
    return np.concatenate([*features, diff, np.abs(diff)], axis=-1)


class RGBSupport:
    """Frozen pixel classifier. RGB and its fixed reference are uint8 in RGB order."""

    def __init__(self, weights=WEIGHTS):
        self.weights = np.load(weights)

    def extract(self, rgb, reference_rgb, valid, available):
        if rgb.shape != reference_rgb.shape or rgb.shape != (*valid.shape, 3) or valid.shape[0] != 2:
            raise ValueError('Expected paired HWC RGB and matching valid pixels')
        if rgb.dtype != np.uint8 or reference_rgb.dtype != np.uint8:
            raise ValueError('Expected RGB in uint8 DN')
        mask = np.zeros_like(valid, dtype=bool)
        for side in np.flatnonzero(_usable(valid, available)):
            x = _features(rgb[side], reference_rgb[side], valid[side])
            mask[side] = valid[side] & ((x @ self.weights[:-1] + self.weights[-1]) > 0)
        return mask


def fit_support(clip, reference_rgb):
    """Fit the 18 optical coefficients and intercept on one labeled calibration clip."""
    from scipy.optimize import minimize
    from scipy.special import expit

    labels = clip['label_mask'].astype(bool)
    valid = clip['valid'] & clip['available'][..., None, None]
    features = np.stack([_features(im, ref, ok) for images, validity in zip(clip['rgb'], valid)
                         for im, ref, ok in zip(images, reference_rgb, validity)])
    # Include near-boundary background as well as unstructured empty frames.
    near = ndimage.maximum_filter(labels, size=(1, 1, 21, 21)) & ~labels
    rng = np.random.default_rng(15)
    ids = np.concatenate([rng.choice(np.flatnonzero(region & valid), count) for region, count in
                          ((labels, 22000), (near, 20000), (~labels, 5000))])
    x = features.reshape(-1, features.shape[-1])[ids]
    y = labels.ravel()[ids]
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    x = np.column_stack([x / scale, np.ones(len(x))])

    def objective(w):
        z = x @ w
        penalty = 1e-4
        loss = (np.logaddexp(0, z) - y*z).mean() + 0.5*penalty*np.dot(w[:-1], w[:-1])
        grad = x.T @ (expit(z) - y) / len(y) + penalty*np.r_[w[:-1], 0]
        return loss, grad

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter': 300})
    if not fit.success:
        raise RuntimeError(fit.message)
    return np.r_[fit.x[:-1] / scale, fit.x[-1]]


def _usable(valid, available):
    if valid.dtype != bool or valid.ndim != 3 or valid.shape[0] != 2 or np.shape(available) != (2,):
        raise ValueError('Expected fixed boolean pixel validity [2,H,W] and two availability flags')
    return np.asarray(available, dtype=bool) & valid.any(axis=(1, 2))


def _side_metrics(a, b, diagonal):
    n = a.sum() + b.sum()
    if n == 0:
        return 1., 0.
    if not (a.any() and b.any()):
        return 0., diagonal
    a_edge = a ^ ndimage.binary_erosion(a)
    b_edge = b ^ ndimage.binary_erosion(b)
    distance = (ndimage.distance_transform_edt(~a_edge)[b_edge].mean()
                + ndimage.distance_transform_edt(~b_edge)[a_edge].mean()) / 2
    return 2*np.count_nonzero(a & b)/n, distance


def compare_masks(observed, predicted, valid, available, candidate_valid, *, return_channels=True):
    """One candidate or leading K. Invalid candidates/all missing have infinite cost."""
    usable = _usable(valid, available)
    if observed.shape != valid.shape or predicted.shape[-3:] != valid.shape or predicted.ndim not in (3, 4):
        raise ValueError('Expected masks with matching full image grids')
    if observed.dtype != bool or predicted.dtype != bool:
        raise ValueError('Masks must be boolean')
    single = predicted.ndim == 3
    if np.shape(candidate_valid) != (() if single else (len(predicted),)):
        raise ValueError('Supply a geometry validity flag for every candidate')
    pred = predicted[None] if single else predicted
    domain = valid & usable[:, None, None]
    a, b = observed & domain, pred & domain
    flags = np.atleast_1d(candidate_valid).astype(bool)
    dice = np.full((len(b), 2), np.nan)
    boundary = np.full_like(dice, np.nan)
    diagonal = np.hypot(*valid.shape[1:])
    cost = np.full(len(b), np.inf)
    for i in np.flatnonzero(flags):
        for side in np.flatnonzero(usable):
            dice[i, side], boundary[i, side] = _side_metrics(a[side], b[i, side], diagonal)
        if usable.any():
            cost[i] = np.sum(DICE_WEIGHT*(1-dice[i, usable]) + BOUNDARY_WEIGHT*boundary[i, usable]/diagonal)
    result = dict(dice=dice, boundary_px=boundary, boundary_norm=boundary/diagonal,
                  cost=cost, candidate_valid=flags)
    if return_channels:
        first = np.broadcast_to(a, b.shape).astype(np.float32)
        second = b.astype(np.float32)
        channels = np.stack([first, second, first-second], axis=2)
        result["channels"] = channels
    if single:
        result = {k: v[0] for k, v in result.items()}
    return dict(**result, available=usable, contact_evidence=a.any(axis=(1, 2)))

"""Rebuild the structured AirfRANS C-grid as an array of nodes, for any airfoil.

Follows the published generator (github.com/Extrality/NACA_simulation) and the
way OpenFOAM's blockMesh fills a block, so nodes land on the original ones.
"""
import numpy as np
from scipy.optimize import brentq

FAR, WALL_CELL, WAKE_CELL, NOSE_CELL = 200.0, 2e-6, 1e-4, 1e-5

def grow(length, first, ratio):
    n = int(np.log(1 - (1 - ratio) * length / first) / np.log(ratio))
    return n, first * ratio ** (n - 1), ratio ** (n - 1)

def grading(length, n, first):
    f = lambda r: first * (r ** n - 1) / (r - 1) - length
    r = brentq(f, 1 + 1e-9, 3) if first * n < length else brentq(f, 1e-2, 1 - 1e-9)
    return r ** (n - 1)

def fractions(n, total):
    if abs(total - 1) < 1e-12: return np.linspace(0, 1, n + 1)
    r = total ** (1 / (n - 1)); return (1 - r ** np.arange(n + 1)) / (1 - r ** n)

def arclen(p): return np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
def along(p, f):
    t = arclen(p); return np.stack([np.interp(f * t[-1], t, p[:, i]) for i in (0, 1)], 1)

def block(b, t, l, r):
    """blockMesh interpolation. Each edge is (points, fractions): bottom, top along i; left, right along j."""
    (pb, wb), (pt, wt), (pl, wl), (pr, wr) = b, t, l, r
    I = lambda a: a[:, None]; J = lambda a: a[None, :]
    x1 = (1 - I(wb)) * (1 - J(wl)) + I(wb) * (1 - J(wr)); x2 = (1 - I(wt)) * J(wl) + I(wt) * J(wr)
    y1 = (1 - J(wl)) * (1 - I(wb)) + J(wl) * (1 - I(wt)); y2 = (1 - J(wr)) * I(wb) + J(wr) * I(wt)
    z = [(1 - I(wb)) * (1 - J(wl)), I(wb) * (1 - J(wr)), I(wt) * J(wr), (1 - I(wt)) * J(wl)]
    s = x1 + x2; x1, x2 = x1 / s, x2 / s; s = y1 + y2; y1, y2 = y1 / s, y2 / s; s = sum(z)
    c = [pb[0], pb[-1], pt[-1], pt[0]]; v = lambda a: a[..., None]
    sb = c[0] + wb[:, None] * (c[1] - c[0]); st = c[3] + wt[:, None] * (c[2] - c[3])
    sl = c[0] + wl[:, None] * (c[3] - c[0]); sr = c[1] + wr[:, None] * (c[2] - c[1])
    X = v(x1) * sb[:, None] + v(x2) * st[:, None]; Y = v(y1) * sl[None] + v(y2) * sr[None]
    Z = sum(v(zi / s) * ci for zi, ci in zip(z, c))
    return (X + Y + Z) / 3 + v(x1) * (pb - sb)[:, None] + v(x2) * (pt - st)[:, None] + v(y1) * (pl - sl)[None] + v(y2) * (pr - sr)[None]

def c_grid(o, aoa, x_max=4.5):
    """Nodes (i, j, 2). i runs lower wake -> lower surface -> nose -> upper surface -> upper wake, j from the wall out."""
    seg = lambda a: arclen(a)[-1]
    top, nose = o[:, 1].argmax(), o[:, 0].argmin(); xu, yu = o[top]
    yl = o[np.abs(o[:, 0] - xu) < 1e-2, 1].min(); low = np.where(o[:, 1] == yl)[0][0]
    d = seg(o[top:nose + 1]), seg(o[nose:low + 1]), seg(o[:top + 1]), seg(o[low:])
    nu, hu, gu = grow(d[0], NOSE_CELL, 1.025); nd, hd, gd = grow(d[1], NOSE_CELL, 1.025)
    num, hum, gum = grow(d[2], hu, 1.001 * (1 - hu / d[2]))
    q = hd / hum; e = 1 + hum * (q - 1) / (d[3] - hum * q)
    ndm = int(np.log(1 - (1 - e) * d[3] / hum) / np.log(e))
    nw, _, gw = grow(FAR - 1, hum, 1.075); ny, _, gy = grow(FAR, WALL_CELL, 1.075)
    wy = fractions(ny, gy); xm = FAR / 6; te = np.array([1., 0.]); rise = (FAR - 1) * np.sin(np.radians(aoa))
    line = lambda a, b: (a + wy[:, None] * (np.asarray(b, float) - a), wy)
    def arc(end):
        dv = end - te; nrm = np.array([-dv[1], dv[0]]) / np.hypot(*dv) * np.sign(end[1])
        c = (te + end) / 2 + nrm * np.hypot(*dv) / (2 * np.tan(np.radians(10)))
        a0, a1 = (np.arctan2(*(p - c)[::-1]) for p in (te, end)); a = a0 + wy * (a1 - a0)
        return c + np.hypot(*(te - c)) * np.stack([np.cos(a), np.sin(a)], 1), wy
    out = {}
    for s, front, back, nf, gf, nb, wb in ((1, o[top:nose + 1], o[:top + 1], nu, 1 / gu, num, fractions(num, 1 / gum)),
                                          (-1, o[nose:low + 1][::-1], o[low:][::-1], nd, 1 / gd, ndm, fractions(ndm, q))):
        cell = (xm - xu) / nb
        wf = fractions(nf, gf); wa = fractions(nf, grading(np.pi / 2 * FAR, nf, cell)); th = np.pi / 2 * (1 + wa)
        far = np.stack([xu + (FAR + xu * wa) * np.cos(th), s * FAR * np.sin(th)], 1); far[-1] = (-FAR, 0)
        crest = line(front[0], (xu, s * FAR))
        A = block((along(front, wf), wf), (far, wa), crest, line(front[-1], (-FAR, 0)))              # crest -> nose
        u = np.linspace(0, 1, nb + 1); end = np.array([xm, s * FAR])
        B = block((along(back, wb), wb), (np.stack([xm + u * (xu - xm), np.full(nb + 1, s * FAR)], 1), u), arc(end), crest)  # tail -> crest
        ww = fractions(nw, gw); wo = fractions(nw, grading(FAR - xm, nw, cell))
        wr = fractions(ny, grading(FAR - s * rise, ny, WAKE_CELL)); corner = np.array([FAR, rise])
        C = block((te + ww[:, None] * (corner - te), ww), (np.stack([xm + wo * (FAR - xm), np.full(nw + 1, s * FAR)], 1), wo),
                  arc(end), (np.stack([np.full(ny + 1, FAR), rise + wr * (s * FAR - rise)], 1), wr))   # tail -> outlet
        m = np.searchsorted(C[:, 0, 0], x_max); out[s] = (C[:m][::-1], np.concatenate([B, A[1:]]))
    grid = np.concatenate([out[-1][0], out[-1][1][1:], out[1][1][::-1][1:], out[1][0][::-1][1:]])
    return grid, len(out[-1][0]) - 1, len(out[-1][0]) + len(out[-1][1]) - 1 + len(out[1][1]) - 1 - 1

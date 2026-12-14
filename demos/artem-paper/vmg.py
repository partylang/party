"""Guidance as Variance Matching, on the paper's two-dimensional example.

The paper: Ali Backour, Artem Lukoianov, Frank Permenter, Tommi Jaakkola,
Justin Solomon, Vincent Sitzmann, "Guidance as Variance Matching",
arXiv:2611.34801. Project page: https://ottogin.github.io/vmg/

This file is plain Python with no dependencies. It runs under CPython
(`python3 vmg.py`) and compiles to assembly with Party (`party vmg.py`), and
prints the same numbers both ways.

    vmg.py                 every experiment
    vmg.py retrain rule    only these (deficit, retrain, checkpoint, rule, samplers, guided)
    vmg.py --points DIR    also write the point clouds of the figures to DIR

Equation and figure numbers in the comments are the paper's. README.md says
what each experiment shows and where this file departs from the paper.
"""
import math
import random
import sys
import time

# ---- the data: a mixture of ten Gaussians on an ellipse (appendix B.2) ----

S = 0.15                    # standard deviation of every component
COMPONENTS = 10
MU_X = [2.0 * math.cos(2.0 * math.pi * k / COMPONENTS) for k in range(COMPONENTS)]
MU_Y = [1.0 * math.sin(2.0 * math.pi * k / COMPONENTS) for k in range(COMPONENTS)]
DATA_VAR = 2.0 * S * S + 2.5            # tr Cov(x0): the components' own spread plus that of their centres
WEIGHT = [0.0] * COMPONENTS             # scratch: posterior weights of the components
RETRAININGS = 1024                      # models per training-set size, as in the paper
SIZES = [64, 128, 256, 512, 1024, 2048, 4096]


def fill_data(xs: list[float], ys: list[float], n: int):
    """Draw n points of the data into the first n places of xs and ys."""
    for i in range(n):
        k = random.randrange(0, COMPONENTS)
        xs[i] = MU_X[k] + S * random.gauss(0.0, 1.0)
        ys[i] = MU_Y[k] + S * random.gauss(0.0, 1.0)


def weigh(zx: float, zy: float, alpha: float, sigma: float) -> float:
    """Fill WEIGHT with the posterior weights of the components for the noisy
    point z = alpha x0 + sigma noise; returns their sum."""
    total = alpha * alpha * S * S + sigma * sigma
    best = 1e300
    for k in range(COMPONENTS):
        dx = zx - alpha * MU_X[k]
        dy = zy - alpha * MU_Y[k]
        d = dx * dx + dy * dy
        WEIGHT[k] = d
        if d < best:
            best = d
    wsum = 0.0
    for k in range(COMPONENTS):
        w = math.exp((best - WEIGHT[k]) / (2.0 * total))
        WEIGHT[k] = w
        wsum += w
    return wsum


def posterior(zx: float, zy: float, alpha: float, sigma: float) -> tuple[float, float, float, float, float]:
    """The exact posterior p(x0 | z) of the mixture: its mean (2 numbers) and
    its covariance (xx, xy, yy), by the laws of total expectation and total
    covariance (eq. 50)."""
    total = alpha * alpha * S * S + sigma * sigma
    shrink = alpha * S * S / total
    v = S * S * sigma * sigma / total       # every component keeps this much variance
    wsum = weigh(zx, zy, alpha, sigma)
    mx = 0.0
    my = 0.0
    sxx = 0.0
    sxy = 0.0
    syy = 0.0
    for k in range(COMPONENTS):
        w = WEIGHT[k]
        cx = MU_X[k] + shrink * (zx - alpha * MU_X[k])
        cy = MU_Y[k] + shrink * (zy - alpha * MU_Y[k])
        mx += w * cx
        my += w * cy
        sxx += w * cx * cx
        sxy += w * cx * cy
        syy += w * cy * cy
    mx /= wsum
    my /= wsum
    return mx, my, v + sxx / wsum - mx * mx, sxy / wsum - mx * my, v + syy / wsum - my * my


def posterior_sample(zx: float, zy: float, alpha: float, sigma: float) -> tuple[float, float]:
    """One exact sample of p(x0 | z)."""
    total = alpha * alpha * S * S + sigma * sigma
    shrink = alpha * S * S / total
    spread = math.sqrt(S * S * sigma * sigma / total)
    u = random.random() * weigh(zx, zy, alpha, sigma)
    k = 0
    while k < COMPONENTS - 1 and u >= WEIGHT[k]:
        u -= WEIGHT[k]
        k += 1
    cx = MU_X[k] + shrink * (zx - alpha * MU_X[k])
    cy = MU_Y[k] + shrink * (zy - alpha * MU_Y[k])
    return cx + spread * random.gauss(0.0, 1.0), cy + spread * random.gauss(0.0, 1.0)


def trained(zx: float, zy: float, alpha: float, sigma: float,
            xs: list[float], ys: list[float], start: int, n: int) -> tuple[float, float]:
    """The denoiser a model trained on n points converges to: the exact
    posterior mean of that training set (its points are xs[start:start+n]).
    It stands in for the paper's trained networks; the paper plots it as the
    grey reference of figure 2e and finds its networks within 8% of it."""
    best = 1e300
    for i in range(start, start + n):
        dx = zx - alpha * xs[i]
        dy = zy - alpha * ys[i]
        d = dx * dx + dy * dy
        if d < best:
            best = d
    scale = 1.0 / (2.0 * sigma * sigma)
    wsum = 0.0
    mx = 0.0
    my = 0.0
    for i in range(start, start + n):
        dx = zx - alpha * xs[i]
        dy = zy - alpha * ys[i]
        w = math.exp((best - dx * dx - dy * dy) * scale)
        wsum += w
        mx += w * xs[i]
        my += w * ys[i]
    return mx / wsum, my / wsum


# ---- statistics -----------------------------------------------------------

def moments(ax: list[float], ay: list[float]) -> tuple[float, float, float, float, float]:
    """Mean (2 numbers) and covariance (xx, xy, yy) of a cloud of points."""
    n = len(ax)
    mx = sum(ax) / n
    my = sum(ay) / n
    sxx = 0.0
    sxy = 0.0
    syy = 0.0
    for i in range(n):
        dx = ax[i] - mx
        dy = ay[i] - my
        sxx += dx * dx
        sxy += dx * dy
        syy += dy * dy
    return mx, my, sxx / (n - 1), sxy / (n - 1), syy / (n - 1)


def spread(ax: list[float], ay: list[float]) -> float:
    """tr Cov of a cloud: what the paper writes Var[.]."""
    m = moments(ax, ay)
    return m[2] + m[4]


def cross(ax: list[float], ay: list[float], bx: list[float], by: list[float]) -> float:
    """tr Cov(A, B) of two clouds paired point by point."""
    n = len(ax)
    max_ = sum(ax) / n
    may = sum(ay) / n
    mbx = sum(bx) / n
    mby = sum(by) / n
    total = 0.0
    for i in range(n):
        total += (ax[i] - max_) * (bx[i] - mbx) + (ay[i] - may) * (by[i] - mby)
    return total / (n - 1)


def axis_angle(cxx: float, cxy: float, cyy: float) -> float:
    """Direction of the long axis of a covariance, in degrees from 0 to 180."""
    angle = math.degrees(0.5 * math.atan2(2.0 * cxy, cxx - cyy))
    if angle < 0.0:
        angle += 180.0
    return angle


def combine(ax: list[float], bx: list[float], w: float) -> list[float]:
    """Guidance, eq. 1: D_w = D0 + w (D1 - D0), for one coordinate of a cloud."""
    return [ax[i] + w * (bx[i] - ax[i]) for i in range(len(ax))]


def roots(a: float, b: float, c: float) -> tuple[float, float]:
    """Both roots of a w^2 - 2 b w + c = 0 (eq. 19): the larger first.
    (0, 0) when there is none."""
    disc = b * b - a * c
    if a <= 0.0 or disc < 0.0:
        return 0.0, 0.0
    return (b + math.sqrt(disc)) / a, (b - math.sqrt(disc)) / a


def save(path: str, ax: list[float], ay: list[float]):
    with open(path, "w") as f:
        for i in range(len(ax)):
            f.write(f"{ax[i]:.5f} {ay[i]:.5f}\n")


# ---- 1. predictions have less variance than the data (section 5.1) -------

def deficit():
    print("1. Posterior-mean predictions have less variance than the data (section 5.1)")
    print("   sigma   Var[E[x0|xt]] / Var[x0]   = 1 - E[tr Cov(x0|xt)] / Var[x0]")
    random.seed(1)
    n = 20000
    xs = [0.0] * n
    ys = [0.0] * n
    px = [0.0] * n
    py = [0.0] * n
    for sigma in [0.1, 0.2, 0.4, 0.8, 1.6, 3.2]:
        fill_data(xs, ys, n)
        inside = 0.0
        for i in range(n):
            p = posterior(xs[i] + sigma * random.gauss(0.0, 1.0), ys[i] + sigma * random.gauss(0.0, 1.0), 1.0, sigma)
            px[i] = p[0]
            py[i] = p[1]
            inside += p[2] + p[4]
        print(f"   {sigma:5.2f}   {spread(px, py) / DATA_VAR:12.3f}                {1.0 - inside / n / DATA_VAR:8.3f}")
    print()


# ---- 2. retrained models scatter like a scaled-down posterior covariance,
#         and guidance scales the scatter back up (figure 2, eq. 11 to 14) --

def retrain(points: str):
    print("2. One noisy input, many retrained models (figure 2)")
    random.seed(2)
    sigma = 0.4
    # the noisy input: between two components, where the posterior is wide
    xt = 0.5 * (MU_X[1] + MU_X[2]) + 0.1
    yt = 0.5 * (MU_Y[1] + MU_Y[2]) + 0.25
    post = posterior(xt, yt, 1.0, sigma)
    post_var = post[2] + post[4]
    post_angle = axis_angle(post[2], post[3], post[4])
    print(f"   x_t = ({xt:.3f}, {yt:.3f}), sigma = {sigma}")
    print(f"   exact posterior: mean ({post[0]:.3f}, {post[1]:.3f}), tr Cov = {post_var:.4f}, long axis at {post_angle:.1f} degrees")
    print()
    print("   Each model is trained on its own N points. Over 1024 retrainings (eq. 11, 12):")
    print("       N    mean of the predictions   tr Cov / tr Sigma   times N   long axis   m = effective samples")
    xs = [0.0] * SIZES[-1]
    ys = [0.0] * SIZES[-1]
    all_x = []
    all_y = []
    m_of = []
    for n in SIZES:
        px = [0.0] * RETRAININGS
        py = [0.0] * RETRAININGS
        for r in range(RETRAININGS):
            fill_data(xs, ys, n)
            px[r], py[r] = trained(xt, yt, 1.0, sigma, xs, ys, 0, n)
        mo = moments(px, py)
        ratio = (mo[2] + mo[4]) / post_var
        angle = axis_angle(mo[2], mo[3], mo[4])
        print(f"   {n:5d}    ({mo[0]:6.3f}, {mo[1]:6.3f})          {ratio:8.4f}        {ratio * n:7.2f}    {angle:6.1f}      {1.0 / ratio:8.1f}")
        all_x.append(px)
        all_y.append(py)
        m_of.append(1.0 / ratio)
        if points != "":
            save(f"{points}/retrained-{n}.txt", px, py)
    print()
    print("   Guidance on pairs of a weak and a strong model (eq. 13, 14). w* solves")
    print("   w^2/m1 + (1-w)^2/m0 = 1; the guided predictions should then have the posterior's covariance:")
    print("   weak/strong      w*     mean of D_w*          Cov of D_w* (xx, xy, yy)     tr Cov / tr Sigma   paper's w*")
    print(f"   posterior               ({post[0]:6.3f}, {post[1]:6.3f})     ({post[2]:.4f}, {post[3]:.4f}, {post[4]:.4f})      1.000")
    for weak, strong, paper in [(0, 3, "3.86"), (2, 5, "7.05")]:
        m0 = m_of[weak]
        m1 = m_of[strong]
        w_plus, w_minus = roots(1.0 / m1 + 1.0 / m0, 1.0 / m0, 1.0 / m0 - 1.0)
        for w, note in [(w_plus, paper), (1.0, "(no guidance)"), (w_minus, "(the other root)")]:
            gx = combine(all_x[weak], all_x[strong], w)
            gy = combine(all_y[weak], all_y[strong], w)
            mo = moments(gx, gy)
            print(f"   {SIZES[weak]:4d}/{SIZES[strong]:<5d}  {w:7.2f}    ({mo[0]:6.3f}, {mo[1]:6.3f})     ({mo[2]:.4f}, {mo[3]:.4f}, {mo[4]:.4f})     {(mo[2] + mo[4]) / post_var:6.3f}          {note}")
            if points != "" and w == w_plus:
                save(f"{points}/guided-{SIZES[weak]}-{SIZES[strong]}.txt", gx, gy)
    if points != "":
        with open(f"{points}/posterior.txt", "w") as f:
            f.write(f"{xt:.5f} {yt:.5f} {post[0]:.5f} {post[1]:.5f} {post[2]:.6f} {post[3]:.6f} {post[4]:.6f}\n")
    print()


# ---- 3. a checkpoint needs a larger scale than an independent model
#         (section 7, eq. 22, figure 1d) ---------------------------------

def checkpoint():
    print("3. Guiding with a checkpoint needs a larger scale than with an independent model (eq. 22)")
    print("   The strong model saw 512 points. The weak one saw a fraction r of them (checkpoint)")
    print("   or as many points of its own (independent). w is the scale that matches the posterior's variance.")
    print("      r     tr Cov(D1-D0)/tr Sigma    w            ratio of the two w")
    print("            indep.   checkpoint       indep.  checkpoint   measured   theory")
    random.seed(3)
    sigma = 0.4
    xt = 0.5 * (MU_X[1] + MU_X[2]) + 0.1
    yt = 0.5 * (MU_Y[1] + MU_Y[2]) + 0.25
    post = posterior(xt, yt, 1.0, sigma)
    post_var = post[2] + post[4]
    n1 = 512
    xs = [0.0] * n1
    ys = [0.0] * n1
    own_x = [0.0] * n1
    own_y = [0.0] * n1
    for n0 in [64, 128, 256, 384]:
        sx = [0.0] * RETRAININGS        # strong
        sy = [0.0] * RETRAININGS
        cx = [0.0] * RETRAININGS        # its checkpoint
        cy = [0.0] * RETRAININGS
        ix = [0.0] * RETRAININGS        # an independent weak model
        iy = [0.0] * RETRAININGS
        for r in range(RETRAININGS):
            fill_data(xs, ys, n1)
            fill_data(own_x, own_y, n0)
            sx[r], sy[r] = trained(xt, yt, 1.0, sigma, xs, ys, 0, n1)
            cx[r], cy[r] = trained(xt, yt, 1.0, sigma, xs, ys, 0, n0)
            ix[r], iy[r] = trained(xt, yt, 1.0, sigma, own_x, own_y, 0, n0)
        found = []
        gaps = []
        for wx, wy in [(ix, iy), (cx, cy)]:
            gap_x = combine(wx, sx, 1.0)
            gap_y = combine(wy, sy, 1.0)
            for i in range(RETRAININGS):
                gap_x[i] -= wx[i]
                gap_y[i] -= wy[i]
            # tr Cov(D0 + w (D1 - D0)) = tr Sigma is a quadratic in w
            a = spread(gap_x, gap_y)
            b = -cross(wx, wy, gap_x, gap_y)
            c = spread(wx, wy) - post_var
            found.append(roots(a, b, c)[0])
            gaps.append(a / post_var)
        m0 = post_var / spread(ix, iy)
        m1 = post_var / spread(sx, sy)
        theory = math.sqrt((1.0 / m0 + 1.0 / m1) / (1.0 / m0 - 1.0 / m1))
        print(f"   {n0 / n1:5.3f}    {gaps[0]:6.3f}   {gaps[1]:6.3f}          {found[0]:6.2f}   {found[1]:6.2f}      {found[1] / found[0]:6.2f}    {theory:6.2f}")
    print()


# ---- 4. variance-matched guidance: the rule itself (eq. 17 to 21) ---------

class Pair:
    """A weak and a strong model, each trained once."""

    def __init__(self, n0: int, n1: int):
        self.n0 = n0
        self.n1 = n1
        self.x0 = [0.0] * n0
        self.y0 = [0.0] * n0
        self.x1 = [0.0] * n1
        self.y1 = [0.0] * n1
        fill_data(self.x0, self.y0, n0)
        fill_data(self.x1, self.y1, n1)

    def weak(self, zx: float, zy: float, alpha: float, sigma: float) -> tuple[float, float]:
        return trained(zx, zy, alpha, sigma, self.x0, self.y0, 0, self.n0)

    def strong(self, zx: float, zy: float, alpha: float, sigma: float) -> tuple[float, float]:
        return trained(zx, zy, alpha, sigma, self.x1, self.y1, 0, self.n1)


def fit(pair: Pair, alpha: float, sigma: float, n: int) -> tuple[float, float, float, float, float, float]:
    """The coefficients a, b, c of eq. 18 at one noise level, from n noised
    calibration examples, and three things to report: Var[D1] / Var[x0], the
    scale that minimises the denoising error (eq. 8), and how much larger the
    denoising error is at the variance-matched scale than at w = 1."""
    xs = [0.0] * n
    ys = [0.0] * n
    fill_data(xs, ys, n)
    ax = [0.0] * n      # D0
    ay = [0.0] * n
    bx = [0.0] * n      # D1
    by = [0.0] * n
    gx = [0.0] * n      # D1 - D0
    gy = [0.0] * n
    for i in range(n):
        zx = alpha * xs[i] + sigma * random.gauss(0.0, 1.0)
        zy = alpha * ys[i] + sigma * random.gauss(0.0, 1.0)
        ax[i], ay[i] = pair.weak(zx, zy, alpha, sigma)
        bx[i], by[i] = pair.strong(zx, zy, alpha, sigma)
        gx[i] = bx[i] - ax[i]
        gy[i] = by[i] - ay[i]
    a = spread(gx, gy)
    b = spread(ax, ay) - cross(ax, ay, bx, by)
    c = spread(ax, ay) - spread(xs, ys)
    # eq. 8: the w that minimises |D0 + w (D1 - D0) - x0|^2
    num = 0.0
    den = 0.0
    for i in range(n):
        num += (xs[i] - ax[i]) * gx[i] + (ys[i] - ay[i]) * gy[i]
        den += gx[i] * gx[i] + gy[i] * gy[i]
    w_mse = num / den if den > 0.0 else 1.0
    w_vm = roots(a, b, c)[0]
    worse = 0.0
    if w_vm > 0.0:
        at_one = 0.0
        at_vm = 0.0
        for i in range(n):
            ex = bx[i] - xs[i]
            ey = by[i] - ys[i]
            at_one += ex * ex + ey * ey
            ex = ax[i] + w_vm * gx[i] - xs[i]
            ey = ay[i] + w_vm * gy[i] - ys[i]
            at_vm += ex * ex + ey * ey
        worse = at_vm / at_one
    return a, b, c, spread(bx, by) / spread(xs, ys), w_mse, worse


def rule():
    print("4. Variance-matched guidance (eq. 17 to 21): one weak model (64 points), one strong (512 points)")
    print("   From 1024 noised calibration examples per noise level, with no sampling:")
    print("   sigma    Var[D1]/Var[x0]      a        b        c      w_VM(sigma)   w_MSE (eq. 8)   denoising error at w_VM / at w=1")
    random.seed(4)
    pair = Pair(64, 512)
    sum_a = 0.0
    sum_b = 0.0
    sum_c = 0.0
    levels = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
    for sigma in levels:
        a, b, c, kept, w_mse, worse = fit(pair, 1.0, sigma, 1024)
        w = roots(a, b, c)[0]
        shown = f"{w:8.2f}" if w > 0.0 else " no root"
        print(f"   {sigma:5.2f}      {kept:7.3f}       {a:7.4f}  {b:7.4f}  {c:7.4f}    {shown}       {w_mse:7.2f}          {worse:7.2f}")
        sum_a += a
        sum_b += b
        sum_c += c
    w = roots(sum_a / len(levels), sum_b / len(levels), sum_c / len(levels))[0]
    print(f"   one constant for all levels (eq. 21): w_VM = {w:.2f}")
    print()


# ---- 5. samplers that use more than the posterior mean need fewer steps
#         (figure 5a, eq. 7, 9, 10) --------------------------------------

BANDWIDTH = 0.3


def mmd(ax: list[float], ay: list[float]) -> float:
    """Squared maximum mean discrepancy between a cloud of samples and the
    data distribution, with a Gaussian kernel. The data's side is exact: the
    kernel averaged over a Gaussian is again a Gaussian."""
    n = len(ax)
    h2 = BANDWIDTH * BANDWIDTH
    among = 0.0
    for i in range(n):
        xi = ax[i]
        yi = ay[i]
        for j in range(i):
            dx = xi - ax[j]
            dy = yi - ay[j]
            among += math.exp(-(dx * dx + dy * dy) / (2.0 * h2))
    among = 2.0 * among / (n * (n - 1))
    to_data = 0.0
    wide = h2 + S * S
    for i in range(n):
        for k in range(COMPONENTS):
            dx = ax[i] - MU_X[k]
            dy = ay[i] - MU_Y[k]
            to_data += math.exp(-(dx * dx + dy * dy) / (2.0 * wide))
    to_data = to_data * (h2 / wide) / (n * COMPONENTS)
    data = 0.0
    wider = h2 + 2.0 * S * S
    for j in range(COMPONENTS):
        for k in range(COMPONENTS):
            dx = MU_X[j] - MU_X[k]
            dy = MU_Y[j] - MU_Y[k]
            data += math.exp(-(dx * dx + dy * dy) / (2.0 * wider))
    data = data * (h2 / wider) / (COMPONENTS * COMPONENTS)
    return among - 2.0 * to_data + data


def grid(steps: int) -> list[float]:
    """Times from 1 (noise) to 0 (data): the Euler grid of SD 3.5, shift 3.
    At time t the point is z = (1 - t) x0 + t noise."""
    out = []
    for i in range(steps + 1):
        u = 1.0 - i / steps
        out.append(3.0 * u / (1.0 + 2.0 * u))
    return out


def run_sampler(kind: int, steps: int, start_x: list[float], start_y: list[float]) -> tuple[list[float], list[float]]:
    """kind 1: the posterior mean (DDIM, eq. 7). kind 2: mean + covariance
    (eq. 10). kind 3: a sample of the full posterior (eq. 9)."""
    times = grid(steps)
    out_x = []
    out_y = []
    for i in range(len(start_x)):
        zx = start_x[i]
        zy = start_y[i]
        for k in range(steps):
            t = times[k]
            if kind == 3:
                hx, hy = posterior_sample(zx, zy, 1.0 - t, t)
            else:
                p = posterior(zx, zy, 1.0 - t, t)
                hx = p[0]
                hy = p[1]
                if kind == 2:       # add noise with the posterior's covariance: its Cholesky factor times noise
                    l11 = math.sqrt(p[2])
                    l21 = p[3] / l11
                    l22 = math.sqrt(max(p[4] - l21 * l21, 0.0))
                    e1 = random.gauss(0.0, 1.0)
                    e2 = random.gauss(0.0, 1.0)
                    hx += l11 * e1
                    hy += l21 * e1 + l22 * e2
            keep = times[k + 1] / t
            zx = keep * zx + (1.0 - keep) * hx
            zy = keep * zy + (1.0 - keep) * hy
        out_x.append(zx)
        out_y.append(zy)
    return out_x, out_y


def samplers(points: str):
    n = 2000
    print("5. Sampling with the exact posterior: mean, mean + covariance, full posterior (figure 5a)")
    print(f"   Squared MMD to the data ({n} samples, kernel bandwidth {BANDWIDTH}); the three share their starting noise.")
    random.seed(5)
    xs = [0.0] * n
    ys = [0.0] * n
    floor = 0.0
    for trial in range(8):
        fill_data(xs, ys, n)
        floor = max(floor, abs(mmd(xs, ys)))
    print(f"   Exact data samples score at most {floor:.5f} (the noise floor, 8 draws).")
    print("   steps      mean (eq. 7)   mean + covariance (eq. 10)   full posterior (eq. 9)")
    start_x = [random.gauss(0.0, 1.0) for i in range(n)]
    start_y = [random.gauss(0.0, 1.0) for i in range(n)]
    for steps in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        scores = []
        for kind in [1, 2, 3]:
            out_x, out_y = run_sampler(kind, steps, start_x, start_y)
            scores.append(mmd(out_x, out_y))
            if points != "" and steps == 8:
                save(f"{points}/sampler-{kind}.txt", out_x, out_y)
        print(f"   {steps:5d}      {scores[0]:9.5f}        {scores[1]:9.5f}                  {scores[2]:9.5f}")
    print()


# ---- 6. sampling with a weak and a strong model, guided by the rule ------

def guided(points: str):
    n = 2000
    steps = 32
    print("6. Sampling with the pair of section 4 (beyond the paper's 2D figures: its rule, applied to sampling)")
    random.seed(6)
    pair = Pair(64, 512)
    times = grid(steps)
    # the rule, fitted at the sampler's own noise levels from noised data, without sampling
    schedule = []
    sum_a = 0.0
    sum_b = 0.0
    sum_c = 0.0
    used = 0
    for k in range(steps):
        t = times[k]
        a, b, c, kept, w_mse, worse = fit(pair, 1.0 - t, t, 512)
        w = roots(a, b, c)[0]
        if a > 1e-9:
            sum_a += a
            sum_b += b
            sum_c += c
            used += 1
        schedule.append(min(max(w, 1.0), 40.0))     # no root, or one outside [1, 40]: clipped
    constant = roots(sum_a / used, sum_b / used, sum_c / used)[0]
    print(f"   {steps} Euler steps, {n} samples. Fitted constant w_VM = {constant:.2f}; schedule from {min(schedule):.2f} to {max(schedule):.2f}.")
    print("   guidance                    Var[samples]/Var[x0]   squared MMD to the data")
    start_x = [random.gauss(0.0, 1.0) for i in range(n)]
    start_y = [random.gauss(0.0, 1.0) for i in range(n)]
    for mode, label in [(0, "weak model alone (w=0)"), (1, "strong model alone (w=1)"),
                        (2, "constant w_VM"), (3, "schedule w_VM(t)")]:
        out_x = []
        out_y = []
        for i in range(n):
            zx = start_x[i]
            zy = start_y[i]
            for k in range(steps):
                t = times[k]
                w = 1.0
                if mode == 0:
                    w = 0.0
                elif mode == 2:
                    w = constant
                elif mode == 3:
                    w = schedule[k]
                hx = 0.0
                hy = 0.0
                if w != 1.0:
                    hx, hy = pair.weak(zx, zy, 1.0 - t, t)
                if w != 0.0:
                    sx, sy = pair.strong(zx, zy, 1.0 - t, t)
                    hx += w * (sx - hx)
                    hy += w * (sy - hy)
                keep = times[k + 1] / t
                zx = keep * zx + (1.0 - keep) * hx
                zy = keep * zy + (1.0 - keep) * hy
            out_x.append(zx)
            out_y.append(zy)
        print(f"   {label:<26}        {spread(out_x, out_y) / DATA_VAR:6.3f}              {mmd(out_x, out_y):9.5f}")
        if points != "":
            save(f"{points}/guided-sampler-{mode}.txt", out_x, out_y)
    print()


def main():
    wanted = []
    points = ""
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--points":
            points = sys.argv[i + 1]
            i += 1
        else:
            wanted.append(sys.argv[i])
        i += 1
    names = ["deficit", "retrain", "checkpoint", "rule", "samplers", "guided"]
    for name in wanted:
        if name not in names:
            print(f"vmg: unknown experiment '{name}' (one of: {' '.join(names)})", file=sys.stderr)
            sys.exit(2)
    for name in names:
        if len(wanted) > 0 and name not in wanted:
            continue
        start = time.perf_counter()
        if name == "deficit":
            deficit()
        elif name == "retrain":
            retrain(points)
        elif name == "checkpoint":
            checkpoint()
        elif name == "rule":
            rule()
        elif name == "samplers":
            samplers(points)
        else:
            guided(points)
        print(f"time {name} {time.perf_counter() - start:.3f} s", file=sys.stderr)


main()

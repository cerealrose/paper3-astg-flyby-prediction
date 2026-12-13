"""Maximum-likelihood models of the Earth-flyby record with a fractional intrinsic scatter.

Shared by the three papers of the series (Nesvinga, Jones and Nyambuya 2026).  The intrinsic scatter adds (f P_i)^2 to
the variance sigma_i^2 of encounter i, with P_i the prediction, and the likelihood is Gaussian in the observed change of
perigee speed with that variance (Appendix B of the second paper).  Working in dV_p rather than in dV_p/V_p changes
every log-likelihood by the same constant, so fitted parameters and AICc differences are the same.

Relations, as changes of perigee speed in mm/s:
  law       P = L V_p dcos / p_s                       (Eq. 12 of the first paper), L in metres
  anderson  P = kappa dcos V_inf^2 / V_p               (Eq. 1 converted to perigee)
  power     P = K dcos (V_inf / 8 km/s)^beta (r_p / 7000 km)^(-alpha) / V_p   (Eq. 17), K in J/kg

Models of the record:
  alone     every encounter shows the relation
  mixture   each encounter shows it with probability w, or shows no anomaly with its measurement error alone
  rule      the relation acts inside the class of a selection rule and predicts zero outside it

AICc = 2k - 2 ln L + 2k(k+1)/(n-k-1); a rule counts as one parameter.
"""
import numpy as np
from scipy import optimize, stats
import astg

RECORD = astg.ANOMALOUS + astg.NULLS          # the eleven encounters of Table 9, Galileo II excluded
LN2PI = np.log(2 * np.pi)

# Selection rules of the second paper: True inside the class in which the relation acts.
RULES = {
    'date': lambda r: r['date'] < '2005-07-01',
    'hemispheric': lambda r: r['delta_in_deg'] < 0 and r['delta_out_deg'] < 0,
    'altitude': lambda r: r['hp_km'] < 2000,
    'S<0': lambda r: np.sin(np.radians(r['delta_in_deg'])) + np.sin(np.radians(r['delta_out_deg'])) < 0,
}
RULE_LABELS = {'date': 'date before mid-2005', 'hemispheric': 'both declinations negative',
               'altitude': 'perigee below 2000 km', 'S<0': 'S < 0'}


class Record:
    """Arrays of the record for a list of encounters; override replaces observed (dV_p, sigma) by name."""

    def __init__(self, fl=None, names=RECORD, override=None):
        fl = fl or astg.load_flybys()
        override = override or {}
        self.names = list(names)
        cols = {k: [] for k in ('y', 's', 'xlaw', 'xand', 'rp', 'vinf', 'vp', 'dcos', 'S')}
        self.rows = []
        for k in self.names:
            r = fl[k]; d = astg.derived(r)
            y, s = override.get(k, (r['dVp_mm_s'], r['sigma_dVp_mm_s']))
            cols['y'].append(y); cols['s'].append(s)
            cols['xlaw'].append(d['vp'] * d['dcos'] / d['semilatus'] * 1e3)
            cols['xand'].append(d['dcos'] * d['vinf']**2 / d['vp'] * 1e3)
            cols['rp'].append(d['rp']); cols['vinf'].append(d['vinf']); cols['vp'].append(d['vp']); cols['dcos'].append(d['dcos'])
            cols['S'].append(np.sin(np.radians(r['delta_in_deg'])) + np.sin(np.radians(r['delta_out_deg'])))
            self.rows.append(r)
        for k, v in cols.items():
            setattr(self, k, np.array(v, float))
        self.n = len(self.names)

    def mask(self, rule):
        return np.array([1.0 if RULES[rule](r) else 0.0 for r in self.rows])

    def subset(self, keep):
        new = object.__new__(Record)
        idx = [i for i, k in enumerate(self.names) if k in keep]
        new.names = [self.names[i] for i in idx]; new.rows = [self.rows[i] for i in idx]
        for k in ('y', 's', 'xlaw', 'xand', 'rp', 'vinf', 'vp', 'dcos', 'S'):
            setattr(new, k, getattr(self, k)[idx])
        new.n = len(idx)
        return new


def power_x(rec, alpha, beta):
    """Prediction of Eq. (17) per unit K (J/kg), in mm/s."""
    return rec.dcos * (rec.vinf / 8e3)**beta * (rec.rp / 7e6)**(-alpha) / rec.vp * 1e3


def lognorm(y, mu, var):
    return -0.5 * (LN2PI + np.log(var) + (y - mu)**2 / var)


def loglik(rec, P, f, w=None, mask=None):
    """Log-likelihood of predictions P (mm/s) with fractional scatter f; mixture weight w or rule mask."""
    if mask is not None:
        P = P * mask
    on = lognorm(rec.y, P, rec.s**2 + (f * P)**2)
    if w is None:
        return on.sum()
    off = lognorm(rec.y, 0.0, rec.s**2)
    return np.logaddexp(np.log(w) + on, np.log1p(-w) + off).sum()


def membership(rec, P, f, w):
    """Posterior probability that each encounter shows the relation under the mixture."""
    on = np.log(w) + lognorm(rec.y, P, rec.s**2 + (f * P)**2)
    off = np.log1p(-w) + lognorm(rec.y, 0.0, rec.s**2)
    return np.exp(on - np.logaddexp(on, off))


def aicc(lnl, k, n):
    return 2 * k - 2 * lnl + 2 * k * (k + 1) / (n - k - 1)


def _minimise(fun, starts):
    best = None
    for x0 in starts:
        r = optimize.minimize(fun, x0, method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-12, maxiter=40000, maxfev=40000))
        r = optimize.minimize(fun, r.x, method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-14, maxiter=40000, maxfev=40000))
        if best is None or r.fun < best.fun:
            best = r
    return best


def _x(rec, relation):
    return rec.xlaw if relation == 'law' else rec.xand


def _scale(relation):
    return 1.0 if relation == 'law' else 1e-6       # coefficients are optimised in m and in units of 1e-6


def fit(rec, relation='law', model='alone', rule=None, coef=None, f=None, w=None):
    """Maximum-likelihood fit of the law or the Anderson relation.  coef, f or w (mixture) fixes that parameter.

    Returns coefficient (m, or kappa), f, w (mixture), lnL, k (free parameters, a rule counting as one) and AICc."""
    x = _x(rec, relation); sc = _scale(relation)
    mask = rec.mask(rule) if model == 'rule' else None
    free_c, free_f = coef is None, f is None
    mix = model == 'mixture'
    free_w = mix and w is None

    def unpack(p):
        i = 0
        c = p[i] * sc if free_c else coef
        i += free_c
        ff = np.exp(p[i]) if free_f else f
        i += free_f
        ww = (1 / (1 + np.exp(-p[i])) if free_w else w) if mix else None
        return c, ff, ww

    def nll(p):
        c, ff, ww = unpack(p)
        return -loglik(rec, c * x, ff, ww, mask)

    starts = []
    for c0 in ((5.0, 15.0, 25.0) if relation == 'law' else (1.0, 2.5, 3.5)):
        for f0 in (0.1, 0.5, 1.2):
            for w0 in ((0.3, 0.6) if mix else (None,)):
                p = []
                if free_c: p.append(c0)
                if free_f: p.append(np.log(f0))
                if free_w: p.append(np.log(w0 / (1 - w0)))
                starts.append(p)
    starts = [list(s) for s in {tuple(s) for s in starts}]
    r = _minimise(nll, starts) if starts[0] else None
    c, ff, ww = unpack(r.x if r is not None else [])
    lnl = loglik(rec, c * x, ff, ww, mask)
    k = free_c + free_f + free_w + (model == 'rule')
    return dict(relation=relation, model=model, rule=rule, coef=c, f=ff, w=ww, lnl=lnl, k=k, n=rec.n, aicc=aicc(lnl, k, rec.n),
                pred=c * x if mask is None else c * x * mask)


def fit_power(rec, alpha=None, beta=None, starts=None):
    """Maximum-likelihood fit of Eq. (17) with fractional scatter; alpha or beta may be fixed.  starts, a list of
    (K, f, alpha, beta) tuples, replaces the default grid of starting points."""
    def unpack(p):
        i = 0
        K = p[i]; i += 1
        lf = p[i]; i += 1
        a = alpha if alpha is not None else p[i]; i += alpha is None
        b = beta if beta is not None else p[i]
        return K, np.exp(lf), a, b

    def nll(p):
        K, ff, a, b = unpack(p)
        return -loglik(rec, K * power_x(rec, a, b), ff)

    if starts is None:
        starts = [(K0, f0, a0, b0) for K0 in (30.0, 80.0, 200.0) for f0 in (0.3, 0.8)
                  for a0 in (2.0, 7.0, 12.0) for b0 in (0.0, 1.0, 2.0)]
    x0 = []
    for K0, f0, a0, b0 in starts:
        p = [K0, np.log(max(f0, 1e-3))] + ([a0] if alpha is None else []) + ([b0] if beta is None else [])
        if p not in x0:
            x0.append(p)
    r = _minimise(nll, x0)
    K, ff, a, b = unpack(r.x)
    lnl = loglik(rec, K * power_x(rec, a, b), ff)
    k = 2 + (alpha is None) + (beta is None)
    return dict(K=K, f=ff, alpha=a, beta=b, lnl=lnl, k=k, n=rec.n, aicc=aicc(lnl, k, rec.n), pred=K * power_x(rec, a, b))


def profile(stat, grid):
    """Values of -2 ln L over a grid of a parameter, minimised over the others by stat(value)."""
    return np.array([-2 * stat(v)['lnl'] for v in grid])


def interval(stat, best_value, best_lnl, lo, hi, level=1.0, **kw):
    """Profile-likelihood interval where -2 ln L rises by `level` (1 for 68%, 3.84 for 95%)."""
    target = -2 * best_lnl + level
    g = lambda v: -2 * stat(v)['lnl'] - target
    out = []
    for a, b in ((lo, best_value), (best_value, hi)):
        try:
            out.append(optimize.brentq(g, a, b, xtol=1e-6, **kw))
        except ValueError:
            out.append(np.nan)
    return tuple(out)


def deviation(obs, sigma, P, f, u=0.0):
    """Deviation of an observation (obs +- sigma) from a prediction P with relative uncertainty u and fractional
    scatter f, in units of the combined uncertainty sqrt(sigma^2 + (f^2 + u^2) P^2)."""
    return (P - obs) / np.sqrt(sigma**2 + (f**2 + u**2) * P**2)

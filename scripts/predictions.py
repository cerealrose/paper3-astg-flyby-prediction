"""Predictions for the Europa Clipper encounter (Sections 2.2 and 3, Table 2, Eqs. 4 to 6, Appendix A).

Every model is evaluated at the geometry of Table 1 (clipper.py) with parameters taken from the companion papers and
recomputed here from data/earth_flybys.csv; none is refitted to anything about Clipper.

  law, four encounters       L = 17.3 m by least squares (first paper, Eq. 15); the uncertainty combines that of L
                             (15%) with the intrinsic scatter f = 0.58 fitted by maximum likelihood at that L
  law, joint fit             L and f fitted together by maximum likelihood to the four anomalous encounters
  law, five encounters       Galileo II at its drag-corrected residual (+1.7628 +- 2.33 mm/s) and Cassini at the
                             revised -0.42 +- 0.42 mm/s (second paper, Section 7): least squares and maximum likelihood
  law, eleven encounters     maximum likelihood on the eleven encounters with every encounter showing the law
  power law, Eq. (17) of the first paper, at its best (alpha, beta) and refitted at alpha = 3.9 and 12.1
  second angular term        dVp/Vp = (L_a dcos - L_b S) / p_s with S = sin(delta_in) + sin(delta_out), fitted by
                             least squares to the four anomalous encounters (second paper, Eq. 6)
  selection rules            zero outside the class of each rule; Clipper is outside all four
  Anderson relation          Eq. (1) at kappa_A, with its own scatter (f = 0.081) and the common scatter (0.58)
  selection mixtures         the law and Anderson mixtures of Table 9 of the first paper; the value holds with
                             probability w and is zero otherwise
Changes at infinity follow from dVinf = (Vp / Vinf) dVp."""
import numpy as np
import astg
import likelihood as lk
import clipper as cl

GALILEO_II_RESIDUAL = (1.7628, 2.33)     # mm/s, second paper, Section 2.4
CASSINI_REVISED = (-0.42, 0.42)          # mm/s, Jouannic et al. (2015)
ALPHA_ENDS = (3.9, 12.1)                 # ends of the 68% interval of alpha as quoted in the first paper


class Clipper:
    """The encounter in the form of likelihood.Record, one row."""

    def __init__(self, g=None):
        g = g or cl.encounter('date')
        self.g = g
        self.rp = g['rp'] * 1e3; self.vinf = g['vinf'] * 1e3
        self.vp = np.sqrt(self.vinf**2 + 2 * astg.GM / self.rp)
        self.eps = 1 + self.rp * self.vinf**2 / astg.GM
        self.ps = self.rp * (1 + self.eps)
        self.dcos = g['dcos']
        self.S = np.sin(g['din'] * cl.D2R) + np.sin(g['dout'] * cl.D2R)
        self.xlaw = self.vp * self.dcos / self.ps * 1e3                     # mm/s per metre of L
        self.xS = self.vp * self.S / self.ps * 1e3                           # mm/s per metre of L_b
        self.xand = self.dcos * self.vinf**2 / self.vp * 1e3                 # mm/s per unit kappa
        self.to_inf = self.vp / self.vinf

    def power(self, K, alpha, beta):
        return K * self.dcos * (self.vinf / 8e3)**beta * (self.rp / 7e6)**(-alpha) / self.vp * 1e3


def two_term(fl):
    """Second paper, Eq. (6): (L_a, L_b) by least squares on the four anomalous encounters, with covariance."""
    X, W, Y = [], [], []
    for k in astg.ANOMALOUS:
        r = fl[k]; d = astg.derived(r)
        S = np.sin(np.radians(r['delta_in_deg'])) + np.sin(np.radians(r['delta_out_deg']))
        X.append(d['dcos'] / d['semilatus']); W.append(-S / d['semilatus']); Y.append(r['dVp_mm_s'] * 1e-3 / d['vp'])
    A = np.column_stack([X, W]); Y = np.array(Y)
    co = np.linalg.lstsq(A, Y, rcond=None)[0]; res = Y - A @ co
    cov = res @ res / (len(Y) - 2) * np.linalg.inv(A.T @ A)
    return co, cov


def parameters(fl=None):
    """Every parameter used for Table 2, from the companion papers' fits."""
    fl = fl or astg.load_flybys()
    four = astg.anomalous_fit(fl)
    L4, u4 = astg.length(four['lam']), four['se'] / four['lam']
    an = lk.Record(fl, astg.ANOMALOUS); rec = lk.Record(fl)
    sc = lk.fit(an, 'law', 'alone', coef=L4)
    f_ci = lk.interval(lambda f: lk.fit(an, 'law', 'alone', coef=L4, f=f), sc['f'], sc['lnl'], 0.05, 5.0, 1.0)
    joint = lk.fit(an, 'law', 'alone')
    ov = {'Galileo II': GALILEO_II_RESIDUAL, 'Cassini': CASSINI_REVISED}
    r5 = lk.Record(fl, astg.ANOMALOUS + ['Galileo II'], override=ov)
    five_ls = astg.anomalous_fit(fl, dvp_override={k: v[0] for k, v in ov.items()}, names=astg.ANOMALOUS + ['Galileo II'])
    L5 = astg.length(five_ls['lam'])
    five_ml = lk.fit(r5, 'law', 'alone')
    eleven = lk.fit(rec, 'law', 'alone')
    power = lk.fit_power(rec)
    power_ends = {a: lk.fit_power(rec, alpha=a) for a in ALPHA_ENDS}
    co, cov = two_term(fl)
    return dict(L4=L4, u4=u4, f4=sc['f'], f4_ci=f_ci, joint=joint, L5=L5, sL5=astg.length(five_ls['se']),
                f5_ls=lk.fit(r5, 'law', 'alone', coef=L5)['f'], five_ml=five_ml, eleven=eleven, power=power,
                power_ends=power_ends, two_term=co, two_term_cov=cov,
                f_anderson=lk.fit(an, 'anderson', 'alone', coef=astg.KAPPA_A)['f'],
                law_mix=lk.fit(rec, 'law', 'mixture'), and_mix=lk.fit(rec, 'anderson', 'mixture'))


def predict(fl=None, par=None, c=None):
    fl = fl or astg.load_flybys(); par = par or parameters(fl); c = c or Clipper()
    out = dict(c=c, par=par)
    P4 = par['L4'] * c.xlaw
    out['law4'] = P4; out['s_law4_L'] = P4 * par['u4']
    out['s_law4'] = P4 * np.hypot(par['u4'], par['f4'])
    out['s_law4_range'] = tuple(P4 * np.hypot(par['u4'], round(f, 2)) for f in par['f4_ci'])     # at f = 0.40 and 0.95 as quoted
    out['energy'] = c.vp * P4 * 1e-3
    out['law_joint'] = par['joint']['coef'] * c.xlaw
    out['law5_ls'] = par['L5'] * c.xlaw
    out['s_law5_ls'] = out['law5_ls'] * np.hypot(par['sL5'] / par['L5'], round(par['f5_ls'], 2))   # f = 0.68 as quoted
    out['law5_ml'] = par['five_ml']['coef'] * c.xlaw
    out['law11'] = par['eleven']['coef'] * c.xlaw
    out['s_law11'] = out['law11'] * par['eleven']['f']
    pw = par['power']
    out['power'] = c.power(pw['K'], pw['alpha'], pw['beta']); out['s_power'] = out['power'] * pw['f']
    out['power_ends'] = {a: c.power(r['K'], r['alpha'], r['beta']) for a, r in par['power_ends'].items()}
    co, cov = par['two_term']; cov = par['two_term_cov']
    g = np.array([c.xlaw, -c.xS])                    # dVp per unit (L_a, L_b), mm/s per metre
    out['two_term'] = g @ par['two_term']
    out['s_two_term_coef'] = np.sqrt(g @ cov @ g)
    out['s_two_term'] = np.hypot(out['s_two_term_coef'], par['f4'] * out['two_term'])
    out['per_Lb'] = c.xS
    out['rule'] = 0.0
    A = astg.KAPPA_A * c.xand
    out['anderson_p'] = A; out['anderson_inf'] = A * c.to_inf
    out['s_anderson_own'] = A * par['f_anderson']; out['s_anderson_common'] = A * par['f4']
    lm, am = par['law_mix'], par['and_mix']
    out['law_mix'] = lm['coef'] * c.xlaw; out['s_law_mix'] = out['law_mix'] * lm['f']
    out['and_mix'] = am['coef'] * c.xand; out['s_and_mix'] = out['and_mix'] * am['f']
    return out


def lb_constraint(p, sigma_obs):
    """Section 3.3: how well a measurement of dVp at Clipper fixes L_b (m)."""
    c = p['c']; par = p['par']; cov = par['two_term_cov']
    fixed = sigma_obs / p['per_Lb']
    g = np.array([c.xlaw, -c.xS])
    post = np.linalg.inv(np.linalg.inv(cov) + np.outer(g, g) / sigma_obs**2)
    sig_scat = np.hypot(sigma_obs, par['f4'] * p['two_term'])
    post_s = np.linalg.inv(np.linalg.inv(cov) + np.outer(g, g) / sig_scat**2)
    return dict(fixed=fixed, marginal=np.sqrt(post[1, 1]), with_scatter=np.sqrt(post_s[1, 1]),
                record=np.sqrt(cov[1, 1]), gain=np.sqrt(cov[1, 1]) / np.sqrt(post_s[1, 1]))


def sensitivities(par=None):
    """Section 2.2: derivatives of Eq. (2) at L = 17.3 m and of the Anderson relation at perigee."""
    par = par or parameters(); g = cl.encounter('date'); lam = par['L4'] / astg.GM_C2
    hp, din, dout, vinf = g['hp'], g['din'], g['dout'], g['vinf']
    base = cl.law(lam, hp, din, dout, vinf)
    d_h = (cl.law(lam, hp + 1, din, dout, vinf) - cl.law(lam, hp - 1, din, dout, vinf)) / 2
    d_in = (cl.law(lam, hp, din + 0.005, dout, vinf) - cl.law(lam, hp, din - 0.005, dout, vinf)) / 0.01
    d_out = (cl.law(lam, hp, din, dout + 0.005, vinf) - cl.law(lam, hp, din, dout - 0.005, vinf)) / 0.01
    vp = np.sqrt(vinf**2 + 2 * cl.GM / g['rp'])
    a_in = -astg.KAPPA_A * np.sin(din * cl.D2R) * cl.D2R * vinf**2 / vp * 1e6
    a_out = astg.KAPPA_A * np.sin(dout * cl.D2R) * cl.D2R * vinf**2 / vp * 1e6
    return dict(base=base, d_h=d_h, d_in=d_in, d_out=d_out, pct_10km=abs(10 * d_h / base) * 100,
                pct_001deg=max(abs(d_in), abs(d_out)) * 0.01 / base * 100, anderson_d_in=a_in, anderson_d_out=a_out)


def ratio_eq6(rp_m, vinf_ms, L):
    return L * astg.GM / (astg.KAPPA_A * rp_m**2 * vinf_ms**2)


def appendix_a(L=17.31):
    r = np.linalg.norm(cl.R_DATE); v = np.linalg.norm(cl.V_DATE); g = cl.asymptotes(cl.R_DATE, cl.V_DATE)
    ci, co = np.cos(g['din'] * cl.D2R), np.cos(g['dout'] * cl.D2R)
    semilatus = g['rp'] * 1e3 * (1 + g['e'])
    dvp = v * 1e3 * L * (ci - co) / semilatus * 1e3
    return dict(r_vec=cl.R_DATE, v_vec=cl.V_DATE, r=r, v=v, E=g['E'], vinf=np.sqrt(2 * g['E']), e=g['e'], rp=g['rp'],
                semilatus=semilatus, sz_in=g['s_in'][2], sz_out=g['s_out'][2], din=g['din'], dout=g['dout'],
                cos_in=ci, cos_out=co, dcos=ci - co, dvp=dvp)


def table2(p):
    """Rows of Table 2: (model, dVp, sigma or None, note)."""
    t = p['c'].to_inf
    return [('Law, four encounters', p['law4'], p['s_law4'], ''),
            ('Law, joint fit of length and scatter', p['law_joint'], None, ''),
            ('Law, five encounters (least squares)', p['law5_ls'], p['s_law5_ls'], ''),
            ('Law, five encounters (likelihood)', p['law5_ml'], None, ''),
            ('Law, all eleven encounters', p['law11'], p['s_law11'], ''),
            ('Power law', p['power'], p['s_power'], f"({p['power_ends'][12.1]:.4f} to {p['power_ends'][3.9]:.3f})"),
            ('Law with a second angular term', p['two_term'], p['s_two_term'], ''),
            ('Any of the four selection rules', 0.0, None, ''),
            ('Anderson relation (own scatter)', p['anderson_p'], p['s_anderson_own'], f"common scatter +- {p['s_anderson_common']:.3f}"),
            ('Law, selection mixture', p['law_mix'], p['s_law_mix'], f"w = {p['par']['law_mix']['w']:.2f}, or 0"),
            ('Anderson relation, selection mixture', p['and_mix'], p['s_and_mix'], f"w = {p['par']['and_mix']['w']:.2f}, or 0")], t


if __name__ == '__main__':
    fl = astg.load_flybys(); par = parameters(fl); p = predict(fl, par); c = p['c']; g = c.g
    print(f"Clipper: rp {c.rp / 1e3:.3f} km, Vinf {c.vinf:.2f} m/s, Vp {c.vp:.2f} m/s, eps {c.eps:.5f}, dcos {c.dcos:+.6f}, S {c.S:+.4f}")
    s = sensitivities(par)
    print(f"\nSection 2.2: {s['d_h']:+.2e} mm/s per km ({s['pct_10km']:.2f}% for 10 km); {s['d_in']:+.4f} per deg of delta_in, "
          f"{s['d_out']:+.4f} per deg of delta_out ({s['pct_001deg']:.2f}% for 0.01 deg); Anderson {s['anderson_d_in']:+.3f} and {s['anderson_d_out']:+.3f}")
    print(f"\nEq. (4): {p['law4']:+.4f} +- {p['s_law4']:.4f} mm/s (L alone {p['s_law4_L']:.4f}; across the scatter interval "
          f"{p['s_law4_range'][0]:.4f} to {p['s_law4_range'][1]:.4f}); energy {p['energy']:.3f} J/kg")
    rows, t = table2(p)
    print('\nTable 2. Predictions, mm/s: at perigee / at infinity')
    for name, v, sg, nt in rows:
        sv = f" +- {sg:.4f}" if sg is not None else ''
        si = f" +- {sg * t:.4f}" if sg is not None else ''
        print(f"  {name:40s} {v:+.4f}{sv:12s} / {v * t:+.4f}{si:12s} {nt}")
    co = par['two_term']; se = np.sqrt(np.diag(par['two_term_cov']))
    print(f"\nSecond angular term: L_a = {co[0]:.1f} +- {se[0]:.1f} m, L_b = {co[1]:.1f} +- {se[1]:.1f} m, correlation "
          f"{par['two_term_cov'][0, 1] / se[0] / se[1]:+.2f}; {p['per_Lb']:.3f} mm/s per metre of L_b")
    print(f"Anderson relation {p['anderson_p'] / p['law4']:.1f} times Eq. (4); f own {par['f_anderson']:.3f}")
    near = astg.derived(fl['NEAR'])
    print(f"Eq. (6): ratio {ratio_eq6(near['rp'], near['vinf'], par['L4']):.2f} at NEAR, {ratio_eq6(c.rp, c.vinf, par['L4']):.2f} at Clipper; "
          f"rp {c.rp / near['rp']:.2f} and Vinf {c.vinf / near['vinf']:.2f} times NEAR's")
    print('both-positive nulls, law alone: ' + ', '.join(f"{k} {astg.law_dvp(fl[k], par['L4']):+.3f}" for k in ('Rosetta III', 'EPOXI II', 'Juno')))
    a = appendix_a()
    print('\nAppendix A')
    print(f"  r = ({a['r_vec'][0]:.3f}, {a['r_vec'][1]:.3f}, {a['r_vec'][2]:.3f}) km, v = ({a['v_vec'][0]:.6f}, {a['v_vec'][1]:.6f}, {a['v_vec'][2]:.6f}) km/s")
    print(f"  |r| {a['r']:.3f} km, |v| {a['v']:.5f} km/s, E {a['E']:.4f} km^2/s^2, Vinf {a['vinf']:.4f} km/s, eps {a['e']:.5f}, "
          f"rp(1+eps) {a['semilatus']:.6e} m; s_z {a['sz_in']:.6f}, {a['sz_out']:.6f}")
    print(f"  dcos = cos {a['din']:.4f} - cos {a['dout']:.4f} = {a['cos_in']:.6f} - {a['cos_out']:.6f} = {a['dcos']:+.6f};  Eq. (A3) {a['dvp']:+.4f} mm/s")

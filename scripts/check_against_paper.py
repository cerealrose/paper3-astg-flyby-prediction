"""Recompute the numbers of the paper and compare each with the printed value at the printed precision.

Prints one PASS or FAIL line per number and a summary; exits with status 1 if any check fails.  A NOTE line marks a
value of Table 6 that the rounded geometry stored in data/flybys_since_2015.csv reproduces only to within its
rounding.  Runs in about two minutes (the covariance analyses dominate)."""
import sys
import numpy as np
import astg
from geometry import table1, frames
import likelihood as lk
import clipper as cl
from predictions import predict, parameters, sensitivities, ratio_eq6, appendix_a
from covariance import table3, check_partials, coverage, arc_dependence
from perturbations import D_SUN, AU, S, A_SRP, shadow_times, shadow_effect, earth_radiation, drag, traj, R_EQ, propellant_fraction, budget
from thermal import thermal_cases
from outcomes import outcome, tracking
from flybys_since_2015 import table6

results = []


def check(label, value, printed, decimals):
    ok = round(value, decimals) == round(printed, decimals) or abs(value - printed) <= 0.5 * 10**(-decimals) + 1e-12
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {label:62s} computed {value:+.{decimals + 3}f}  printed {printed:+.{decimals}f}")


def check_sci(label, value, printed, sig):
    ok = float(f"{value:.{sig - 1}e}") == printed
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {label:62s} computed {value:.{sig + 1}e}  printed {printed:.{sig - 1}e}")


def note(label, value, printed, tol, reason):
    ok = abs(value - printed) <= tol
    results.append(ok)
    print(f"NOTE  {label:62s} computed {value:+.4f}  printed {printed:+.3f}  (within {tol}: {reason})")


def check_true(label, condition, detail=''):
    results.append(bool(condition))
    print(f"{'PASS' if condition else 'FAIL'}  {label:62s} {detail}")


fl = astg.load_flybys()

# Section 1 and the parameters of the companion papers
check('kappa_A (1e-6)', astg.KAPPA_A * 1e6, 3.099, 3)
par = parameters(fl)
p = predict(fl, par)
check('Sec. 1 L, four encounters (m)', par['L4'], 17.3, 1)
check('Sec. 1 sigma L (m)', par['L4'] * par['u4'], 2.6, 1)
check('Sec. 1 intrinsic scatter f', par['f4'], 0.58, 2)
check('Sec. 1 f 68% low', par['f4_ci'][0], 0.40, 2)
check('Sec. 1 f 68% high', par['f4_ci'][1], 0.95, 2)
rec = lk.Record(fl); nl = rec.subset(astg.NULLS)
z = lk.deviation(nl.y, nl.s, par['L4'] * nl.xlaw, par['f4'], par['u4'])
check_true('Sec. 1 largest null residual is Juno', nl.names[int(np.argmax(np.abs(z)))] == 'Juno', f"{nl.names[int(np.argmax(np.abs(z)))]}")
check('Sec. 1 Juno residual (sigma)', abs(z[nl.names.index('Juno')]), 1.6, 1)
check('Sec. 1 ceiling 1/sqrt(f^2 + u^2)', 1 / np.hypot(par['f4'], par['u4']), 1.67, 2)
lm, am = par['law_mix'], par['and_mix']
check('Sec. 1 mixture margin for the Anderson relation (AICc)', lm['aicc'] - am['aicc'], 12.7, 1)
ld = lk.fit(rec, 'law', 'rule', 'date'); ad = lk.fit(rec, 'anderson', 'rule', 'date')
check('Sec. 1 date-rule margin for the Anderson relation (AICc)', ld['aicc'] - ad['aicc'], 15.6, 1)
check('Sec. 1 Anderson scatter "7%"', am['f'] * 100, 7, 0)
check('Sec. 1 law mixture scatter "73%"', lm['f'] * 100, 73, 0)

# Section 2.1 and Table 1
t1 = table1(); g = t1['g']
S_sum = np.sin(np.radians(g['din'])) + np.sin(np.radians(g['dout']))
check_true('Sec. 2.1 / Table 1 perigee 20:14:11.5 UTC', t1['utc'] == '20:14:11.5', t1['utc'])
check('Table 1 h_p (km)', g['hp'], 3234.4, 1)
check('Abstract h_p (km)', g['hp'], 3234, 0)
check('Table 1 r_p (Mm)', g['rp'] / 1e3, 9.6054, 4)
check('Table 1 V_inf (km/s)', g['vinf'], 11.559, 3)
check('Table 1 V_p (km/s)', g['vp'], 14.718, 3)
check('Table 1 eps', g['e'], 4.220, 3)
check('Table 1 inclination (deg)', g['incl'], 31.02, 2)
check('Table 1 delta_in (deg)', g['din'], 29.39, 2)
check('Table 1 delta_out (deg)', g['dout'], 30.53, 2)
check('Table 1 dcos', g['dcos'], 0.00991, 5)
check('Table 1 S', S_sum, 0.999, 3)
check('Table 1 turn angle (deg)', g['turn'], 27.42, 2)
check('Table 1 perigee latitude (deg S)', -t1['lat'], 2.09, 2)
check('Table 1 perigee longitude (deg W)', -t1['lon'], 0.60, 2)
check('Table 1 shadow entry (min after perigee)', t1['shadow'][0], 3.7, 1)
check('Table 1 shadow exit (min after perigee)', t1['shadow'][1], 27.5, 1)
check('Table 1 Sun-Earth-probe angle (deg)', t1['sep'], 121.5, 1)
check('Sec. 2.1 geodetic height of the perigee point (km)', t1['geodetic_height'], 3227.3, 1)
check('Sec. 2.1 declination difference (deg)', g['dout'] - g['din'], 1.14, 2)
check('Sec. 2.1 TDB - UTC (s)', cl.TDB_UTC, 69.184, 3)
f = frames()
check('Sec. 2.1 pole of date from the ICRF pole (deg)', f['pole_offset'], 0.150, 3)
check_true('Sec. 2.1 below 0.08 deg at the companion encounters', max(f['companion_pole_offset'].values()) < 0.08,
           ', '.join(f"{k} {v:.4f}" for k, v in f['companion_pole_offset'].items()))
check('Sec. 2.1 ICRF delta_in (deg)', f['icrf']['din'], 29.389, 3)
check('Sec. 2.1 ICRF delta_out (deg)', f['icrf']['dout'], 30.606, 3)
check('Sec. 2.1 ICRF dcos larger by (%)', (f['dcos_ratio'] - 1) * 100, 7, 0)
fl_both = [k for k in astg.NULLS if fl[k]['delta_in_deg'] > 0 and fl[k]['delta_out_deg'] > 0]
check_true('Sec. 2.1 nulls with both declinations positive: Rosetta III, EPOXI II, Juno', sorted(fl_both) == ['EPOXI II', 'Juno', 'Rosetta III'], ', '.join(fl_both))
check_true('Sec. 2.1 outside the class of every rule', not any(fn(dict(date='2026-12-03', delta_in_deg=g['din'], delta_out_deg=g['dout'],
           hp_km=g['hp'])) for fn in lk.RULES.values()))

# Section 2.2
s = sensitivities(par)
check_sci('Sec. 2.2 per km of perigee altitude (mm/s)', s['d_h'], -9.5e-6, 2)
check('Sec. 2.2 per degree of delta_in (mm/s)', s['d_in'], -0.044, 3)
check('Sec. 2.2 per degree of delta_out (mm/s)', s['d_out'], 0.045, 3)
check_true('Sec. 2.2 10 km or 0.01 deg moves the prediction by less than 1%', s['pct_10km'] < 1 and s['pct_001deg'] < 1,
           f"{s['pct_10km']:.2f}% and {s['pct_001deg']:.2f}%")
check('Sec. 2.2 Anderson per degree of delta_in (mm/s)', s['anderson_d_in'], -0.24, 2)
check('Sec. 2.2 Anderson per degree of delta_out (mm/s)', s['anderson_d_out'], 0.25, 2)

# Section 3 and Table 2
t = p['c'].to_inf
check('Eq. (4) law (mm/s)', p['law4'], 0.0504, 4)
check('Eq. (4) uncertainty (mm/s)', p['s_law4'], 0.0302, 4)
check('Sec. 3.1 uncertainty from L alone (mm/s)', p['s_law4_L'], 0.0074, 4)
check('Sec. 3.1 uncertainty across the scatter interval, low (mm/s)', p['s_law4_range'][0], 0.0215, 4)
check('Sec. 3.1 uncertainty across the scatter interval, high (mm/s)', p['s_law4_range'][1], 0.0484, 4)
check('Abstract, law (mm/s)', p['law4'], 0.050, 3)
check('Abstract, its uncertainty (mm/s)', p['s_law4'], 0.030, 3)
check('Sec. 3.1 energy change Vp dVp (J/kg)', p['energy'], 0.741, 3)
T2 = [('law, four encounters', p['law4'], p['s_law4'], 0.0504, 0.0302, 0.0641, 0.0385, 4),
      ('law, joint fit', p['law_joint'], None, 0.0558, None, 0.0710, None, 4),
      ('law, five encounters, least squares', p['law5_ls'], p['s_law5_ls'], 0.0455, 0.0331, 0.0580, 0.0422, 4),
      ('law, five encounters, likelihood', p['law5_ml'], None, 0.0493, None, 0.0627, None, 4),
      ('law, all eleven encounters', p['law11'], p['s_law11'], 0.0224, 0.0299, 0.0285, 0.0380, 4),
      ('power law', p['power'], p['s_power'], 0.0161, 0.0102, 0.0205, 0.0129, 4),
      ('law with a second angular term', p['two_term'], p['s_two_term'], 0.17, 1.40, 0.21, 1.79, 2),
      ('Anderson relation, own scatter', p['anderson_p'], p['s_anderson_own'], 0.279, 0.023, 0.355, 0.029, 3),
      ('law, selection mixture', p['law_mix'], p['s_law_mix'], 0.0433, 0.0318, 0.0551, 0.0405, 4),
      ('Anderson, selection mixture', p['and_mix'], p['s_and_mix'], 0.263, 0.018, 0.335, 0.022, 3)]
for name, v, sg, pv, ps_, iv, is_, dec in T2:
    check(f'Table 2 {name} (mm/s)', v, pv, dec)
    check(f'Table 2 {name} at infinity (mm/s)', v * t, iv, dec)
    if sg is not None:
        check(f'Table 2 {name} uncertainty (mm/s)', sg, ps_, dec)
        check(f'Table 2 {name} uncertainty at infinity (mm/s)', sg * t, is_, dec)
check('Table 2 Anderson relation, common scatter (mm/s)', p['s_anderson_common'], 0.162, 3)
check('Table 2 Anderson relation, common scatter at infinity (mm/s)', p['s_anderson_common'] * t, 0.207, 3)
check_true('Table 2 any of the four rules: 0', p['rule'] == 0.0)
check('Sec. 3.1 joint L (m)', par['joint']['coef'], 19.2, 1)
check('Sec. 3.1 joint f', par['joint']['f'], 0.52, 2)
check('Sec. 3.1 five-encounter least-squares L (m)', par['L5'], 15.6, 1)
check('Sec. 3.1 its sigma (m)', par['sL5'], 4.1, 1)
check('Sec. 3.1 its scatter f', par['f5_ls'], 0.68, 2)
check('Sec. 3.1 five-encounter likelihood L (m)', par['five_ml']['coef'], 16.9, 1)
check('Sec. 3.1 its scatter f', par['five_ml']['f'], 0.61, 2)
check('Sec. 3.1 eleven-encounter L (m)', par['eleven']['coef'], 7.7, 1)
check('Sec. 3.1 eleven-encounter f', par['eleven']['f'], 1.33, 2)
pw = par['power']
check('Sec. 3.2 alpha', pw['alpha'], 7.2, 1)
check('Sec. 3.2 beta', pw['beta'], 0.9, 1)
check('Sec. 3.2 f', pw['f'], 0.63, 2)
check('Sec. 3.2 Clipper perigee distance (km)', p['c'].rp / 1e3, 9605, 0)
check('Sec. 3.2 a third of Eq. (4)', p['power'] / p['law4'], 0.3, 1)
check('Sec. 3.2 at alpha = 3.9 (mm/s)', p['power_ends'][3.9], 0.044, 3)
check('Sec. 3.2 at alpha = 12.1 (mm/s)', p['power_ends'][12.1], 0.0034, 4)
co = par['two_term']; se = np.sqrt(np.diag(par['two_term_cov']))
check('Sec. 3.3 L_a (m)', co[0], 18.2, 1)
check('Sec. 3.3 sigma L_a (m)', se[0], 11.1, 1)
check('Sec. 3.3 L_b (m)', co[1], -0.4, 1)
check('Sec. 3.3 sigma L_b (m)', se[1], 4.7, 1)
check('Sec. 3.3 correlation', par['two_term_cov'][0, 1] / se[0] / se[1], -0.96, 2)
check('Sec. 3.3 per metre of L_b (mm/s)', p['per_Lb'], 0.293, 3)
check_true('Sec. 3.3 almost all the uncertainty from the coefficients', p['s_two_term_coef'] / p['s_two_term'] > 0.99,
           f"{p['s_two_term_coef']:.4f} of {p['s_two_term']:.4f}")
for k, v in (('Rosetta III', 0.247), ('EPOXI II', 0.273), ('Juno', 1.90)):
    check(f'Sec. 3.4 {k}, law alone (mm/s)', astg.law_dvp(fl[k], par['L4']), v, 3 if k != 'Juno' else 2)
check('Sec. 3.5 Anderson / Eq. (4)', p['anderson_p'] / p['law4'], 5.5, 1)
check('Sec. 3.5 Anderson own scatter f', par['f_anderson'], 0.081, 3)
near = astg.derived(fl['NEAR']); four = astg.anomalous_fit(fl)
check('Sec. 3.5 NEAR share of the leverage (%)', four['leverage'][astg.ANOMALOUS.index('NEAR')] * 100, 90, 0)
check('Sec. 3.5 Eq. (6) at NEAR', ratio_eq6(near['rp'], near['vinf'], par['L4']), 0.99, 2)
check('Sec. 3.5 Eq. (6) at Clipper', ratio_eq6(p['c'].rp, p['c'].vinf, par['L4']), 0.18, 2)
check('Sec. 3.5 Clipper rp / NEAR rp', p['c'].rp / near['rp'], 1.39, 2)
check('Sec. 3.5 Clipper Vinf / NEAR Vinf', p['c'].vinf / near['vinf'], 1.69, 2)
check('Sec. 3.6 law mixture L (m)', lm['coef'], 14.9, 1)
check('Sec. 3.6 law mixture f', lm['f'], 0.73, 2)
check('Sec. 3.6 law mixture w', lm['w'], 0.45, 2)
check('Sec. 3.6 Anderson mixture kappa (1e-6)', am['coef'] * 1e6, 2.93, 2)
check('Sec. 3.6 Anderson mixture f', am['f'], 0.067, 3)
check('Sec. 3.6 Anderson mixture w', am['w'], 0.34, 2)

# Section 4 and Table 3
check('Sec. 4 partials agree with finite differences to', check_partials() * 1e7, 3, 0)
c = coverage()
check('Sec. 4 no station in the last hours before perigee (h)', c['gap_before_h'], 4.2, 1)
check_true('Sec. 4 Madrid acquires 2 min after perigee', c['first_station'].startswith('Madrid') and round(c['first_after_min']) == 2,
           f"{c['first_station']} at {c['first_after_min']:.1f} min")
check_true('Sec. 4 Madrid keeps the spacecraft in view through the shadow', c['madrid_min_in_shadow'] > 10, f"lowest {c['madrid_min_in_shadow']:.1f} deg")
check('Sec. 4 Malargue elevation on the approach, up to (deg)', c['malargue_max'], 84, 0)
check_true('Sec. 4 radio path shorter than 3.1e6 km within three days', c['range_3d'] < 3.1e6, f"{c['range_3d']:.4e} km")
T3 = [(8025, 0.0053, 0.016), (8426, 0.0048, 0.015), (7967, 0.0054, 0.016), (7847, 0.0054, 0.016), (2563, 0.0109, 0.033),
      (13500, 0.0040, 0.012), (8025, 0.0026, 0.0079), (8025, 0.0105, 0.032), (8025, 0.0061, 0.018), (8634, 0.0050, 0.015),
      (7847, 0.0140, 0.042)]
rows3 = table3()
for r, (n, s1, s3) in zip(rows3, T3):
    check(f"Table 3 {r['case'][:36]} observations", r['n_obs'], n, 0)
    check(f"Table 3 {r['case'][:36]} 1 sigma (mm/s)", r['sigma'], s1, 4)
    check(f"Table 3 {r['case'][:36]} 3 sigma (mm/s)", r['three_sigma'], s3, 4 if s3 < 0.01 else 3)
check('Abstract, 1 sigma with pessimistic tracking (mm/s)', rows3[-1]['sigma'], 0.014, 3)
check('Sec. 4 baseline about a tenth of Eq. (4)', rows3[0]['sigma'] / p['law4'], 0.1, 1)
arcs = {d: s0 for d, s0, s1 in arc_dependence((1.0, 2.0, 3.0))}
check_true('Sec. 4 law resolved at 3 sigma with +-1 day', 3 * arcs[1.0] < p['law4'], f"3 sigma {3 * arcs[1.0]:.4f} < {p['law4']:.4f}")
check_true('Sec. 4 power law reaches the 3 sigma noise limit only with +-3 days', 3 * arcs[2.0] > p['power'] >= 3 * arcs[3.0],
           f"3 sigma {3 * arcs[2.0]:.4f} (2 d), {3 * arcs[3.0]:.4f} (3 d) against {p['power']:.4f}")

# Section 5 and Table 4
tr = traj()
check('Sec. 5 propellant used by 13.35 m/s at 200 s, below 1% (%)', propellant_fraction() * 100, 0.68, 2)
dr = drag(tr=tr)
check_sci('Sec. 5.1 density, 130 sfu and Ap 15 (kg/m^3)', dr[1]['rho_perigee'], 2.4e-17, 2)
check_sci('Sec. 5.1 density, 250 sfu and Ap 100 (kg/m^3)', dr[2]['rho_perigee'], 6.1e-17, 2)
dmax = max(d['dv'] for d in dr)
check_sci('Sec. 5.1 drag impulse, at most (mm/s)', dmax, 1.7e-4, 2)
check('Sec. 5.2 Sun distance (au)', D_SUN / AU, 0.9858, 4)
check('Sec. 5.2 solar flux (W/m^2)', S, 1400, 0)
check_sci('Sec. 5.2 solar-pressure acceleration (m/s^2)', A_SRP, 1.23e-7, 3)
st = shadow_times()
check('Sec. 5.2 penumbra entry (min)', st['pen_in'] / 60, 3.7, 1)
check('Sec. 5.2 altitude at entry (km)', st['alt_in'], 3665, 0)
check('Sec. 5.2 umbra entry (min)', st['umb_in'] / 60, 3.8, 1)
check('Sec. 5.2 umbra exit (min)', st['umb_out'] / 60, 27.1, 1)
check('Sec. 5.2 penumbra exit (min)', st['pen_out'] / 60, 27.5, 1)
check('Sec. 5.2 altitude at exit (km)', st['alt_out'], 17021, 0)
check('Sec. 5.2 eclipse (min)', (st['pen_out'] - st['pen_in']) / 60, 23.9, 1)
sh, nu, vdot = shadow_effect(tr=tr)
check('Eq. (7) shadow effect (mm/s)', sh, -0.122, 3)
check_true('Sec. 5.2 spacecraft recedes from the Sun in the shadow', np.mean(vdot[nu < 1]) > 0)
check_true('Sec. 5.2 shadow more than twice Eq. (4)', abs(sh) > 2 * p['law4'], f"{abs(sh):.4f} > {2 * p['law4']:.4f}")
check('Sec. 5.2 1% of the pressure model (mm/s)', 0.01 * abs(sh), 0.0012, 4)
check('Sec. 5.2 shadow radius 50 km larger (mm/s)', abs(shadow_effect(R_EQ + 50.0, tr=tr)[0] - sh), 0.0010, 4)
th = thermal_cases(); lags = [x['lag'] for x in th]
check('Sec. 5.3 thermal lag, smallest (mm/s)', max(lags), -0.0001, 4)
check('Sec. 5.3 thermal lag, largest (mm/s)', min(lags), -0.0012, 4)
check('Sec. 5.3 whole sunlit force kept through the shadow (mm/s)', max(x['full'] for x in th), 0.0072, 4)
er = earth_radiation(tr=tr)
check_sci('Sec. 5.4 albedo peak acceleration (m/s^2)', er['albedo']['peak'], 1.1e-9, 2)
check_sci('Sec. 5.4 infrared peak acceleration (m/s^2)', er['infrared']['peak'], 5.8e-9, 2)
check('Sec. 5.4 albedo (mm/s)', er['albedo']['dvp'], -0.0024, 4)
check('Sec. 5.4 infrared (mm/s)', er['infrared']['dvp'], 0.0015, 4)
check('Sec. 5.4 albedo after modelling, 20% (mm/s)', 0.2 * abs(er['albedo']['dvp']), 0.0005, 4)
check('Sec. 5.4 infrared after modelling, 20% (mm/s)', 0.2 * abs(er['infrared']['dvp']), 0.0003, 4)
b = budget(thermal_lag_max=max(abs(x) for x in lags))
check('Table 4 shadow after modelling (mm/s)', b['after']['shadow'], 0.0016, 4)
check('Table 4 atmospheric drag (mm/s)', b['drag'], -0.0002, 4)
check('Sec. 5.7 remaining effects in quadrature (mm/s)', b['total'], 0.0021, 4)
check('Abstract, remaining effects (mm/s)', b['total'], 0.002, 3)
check('Sec. 5.7 as a share of Eq. (4) (%)', b['total'] / p['law4'] * 100, 4, 0)
check_true('Sec. 5.7 below the baseline noise limit', b['total'] < rows3[0]['sigma'])

check_true('Sec. 4 power law just below the limit once conventional effects are added', 3 * np.hypot(arcs[3.0], b['total']) > p['power'],
           f"{3 * np.hypot(arcs[3.0], b['total']):.4f} > {p['power']:.4f}")
check_sci('Sec. 5.1 drag a factor of 300 below Eq. (4)', p['law4'] / dmax, 3e2, 1)

# Section 6 and Table 5
o = outcome(p, tracking(b['total']))
bs, ps = o['baseline'], o['pessimistic']
check('Sec. 6.1 sigma_obs, baseline (mm/s)', bs['sigma_obs'], 0.00566, 5)
check('Sec. 6.1 sigma_obs, pessimistic (mm/s)', ps['sigma_obs'], 0.0142, 4)
for lab, key, sub, vb, vq in (('null: law', 'null', 'law', 1.6, 1.5), ('null: power law', 'null', 'power', 1.4, 0.9),
                              ('null: Anderson, own scatter', 'null', 'anderson_own', 12, 10),
                              ('+0.05: every rule', 'law_sized', 'rules', 8.9, 3.5), ('+0.05: power law', 'law_sized', 'power', 2.9, 2.0),
                              ('+0.05: Anderson, own scatter', 'law_sized', 'anderson_own', 9.8, 8.5),
                              ('+0.05: Anderson mixture', 'law_sized', 'anderson_mixture', 11.6, 9.4),
                              ('+0.28: law', 'anderson_sized', 'law', 7.4, 6.8)):
    dec = 0 if vb >= 10 else 1
    check(f'Table 5 {lab}, baseline (sigma)', bs[key][sub], vb, dec)
    check(f'Table 5 {lab}, pessimistic (sigma)', ps[key][sub], vq, 0 if vq >= 10 else 1)
check('Table 5 null: law at f = 0.95 (sigma)', bs['null']['law_f_high'], 1.0, 1)
check('Table 5 null: law at f = 0.40 (sigma)', bs['null']['law_f_low'], 2.3, 1)
check('Table 5 null: eleven-encounter length (sigma)', bs['null']['law11'], 0.7, 1)
check('Table 5 null: Anderson, common scatter (sigma)', bs['null']['anderson_common'], 1.7, 1)
check('Table 5 +0.05: Anderson, common scatter (sigma)', bs['law_sized']['anderson_common'], 1.4, 1)
check_true('Table 5 +0.28: every rule excluded', bs['anderson_sized']['rules'] > 3 and ps['anderson_sized']['rules'] > 3,
           f"{bs['anderson_sized']['rules']:.0f} and {ps['anderson_sized']['rules']:.0f} sigma")
check('Sec. 6.1 detection if the law holds, baseline', bs['detect']['law'], 0.86, 2)
check('Sec. 6.1 detection if the law holds, pessimistic', ps['detect']['law'], 0.59, 2)
check('Sec. 6.1 detection, eleven-encounter length, baseline', bs['detect']['law11'], 0.57, 2)
check('Sec. 6.1 detection, eleven-encounter length, pessimistic', ps['detect']['law11'], 0.27, 2)
check('Sec. 6.1 likelihood ratio of the rules for a zero, baseline', bs['lr_zero']['law'], 21, 0)
check('Sec. 6.1 likelihood ratio of the rules for a zero, pessimistic', ps['lr_zero']['law'], 7, 0)
check('Sec. 6.1 the same against the eleven-encounter fit, baseline', bs['lr_zero']['law11'], 7.0, 1)
check('Sec. 6.1 the same against the eleven-encounter fit, pessimistic', ps['lr_zero']['law11'], 2.9, 1)
check('Sec. 6.1 likelihood ratio at 2 sigma_obs', bs['lr_2sigma'], 1.6, 1)
check('Sec. 6.1 favours the law beyond (sigma_obs)', bs['lr_crossing'], 2.2, 1)
check('Sec. 6.1 detection if the power law holds, baseline', bs['detect']['power'], 0.47, 2)
check('Sec. 6.1 detection if the power law holds, pessimistic', ps['detect']['power'], 0.06, 2)
check('Sec. 6.1 null from the power law across alpha, low (sigma)', bs['power_null_range'][0], 0.6, 1)
check('Sec. 6.1 null from the power law across alpha, high (sigma)', bs['power_null_range'][1], 1.5, 1)
check('Sec. 6.1 mixture margin', bs['mixture_margin'], 12.7, 1)
check('Sec. 6.1 margin after a null, baseline', bs['margin_null'], 12.9, 1)
check('Sec. 6.1 margin after a null, pessimistic', ps['margin_null'], 12.7, 1)
check('Sec. 6.1 margin after a law-sized change, baseline (for the law mixture)', -bs['margin_law_sized'], 62, 0)
check('Sec. 6.1 margin after a law-sized change, pessimistic', ps['margin_law_sized'], 2.6, 1)
check('Sec. 6.1 margin after +0.28, baseline', bs['margin_anderson_sized'], 66, 0)
check('Sec. 6.1 margin after +0.28, pessimistic', ps['margin_anderson_sized'], 58, 0)
check('Sec. 6.1 law-sized change from the Anderson mixture (sigma)', bs['law_mix_vs_anderson_mixture'], 11.6, 1)
check('Sec. 6.1 detection under the law mixture, baseline', bs['detect_mixture']['law'], 0.36, 2)
check('Sec. 6.1 detection under the Anderson mixture, baseline', bs['detect_mixture']['anderson'], 0.34, 2)
check('Sec. 6.2 threshold, a third of Eq. (4) (mm/s)', o['threshold_law'], 0.0168, 4)
check('Sec. 6.2 threshold, a third of the Anderson prediction (mm/s)', o['threshold_anderson'], 0.093, 3)
for fl_, key, ld, lp, ad, ap_ in ((0.05, 'floor_005', 0.86, 0.04, 5.1, 0.99), (0.1, 'floor_01', 0.48, 0.01, 2.7, 0.42)):
    r = o[key]
    check(f'Sec. 6.3 floor {fl_}: law from a null (sigma)', r['law_dev'], ld, 2)
    check(f'Sec. 6.3 floor {fl_}: law detected', r['law_detect'], lp, 2)
    check(f'Sec. 6.3 floor {fl_}: Anderson from a null (sigma)', r['anderson_dev'], ad, 1)
    check(f'Sec. 6.3 floor {fl_}: Anderson detected', r['anderson_detect'], ap_, 2)

# Section 7 and Table 6 (from the rounded geometry of data/flybys_since_2015.csv; see flybys_since_2015.py)
T6 = {'Hayabusa2 2015': ('+2.77', '1.66', '+1.21', '+0.306', 'both declinations negative, S < 0'),
      'OSIRIS-REx 2017': ('+0.218', '0.130', '+2.11', '0.000', ''),
      'BepiColombo 2020': ('-0.084', '0.050', '-0.217', '0.000', 'S < 0'),
      'Hayabusa2 2020': ('-5.57', '3.33', '-2.13', '-4.92', 'perigee below 2000 km, S < 0'),
      'Solar Orbiter 2021': ('-1.14', '0.68', '-2.69', '-2.01', 'perigee below 2000 km'),
      'Lucy 2022': ('+0.93', '0.56', '+0.54', '+0.97', 'perigee below 2000 km'),
      'OSIRIS-REx 2023': ('-1.47', '0.88', '-1.31', '-1.27', 'perigee below 2000 km'),
      'JUICE 2024': ('+0.041', '0.024', '+0.035', '+0.001', 'S < 0'),
      'Lucy 2024': ('-0.78', '0.47', '-1.81', '-1.50', 'perigee below 2000 km'),
      'JUICE 2026': ('+0.009', '0.005', '+0.106', '0.000', '')}
for r in table6(par=par):
    k = r['encounter']; *vals, rules = T6[k]
    for lab, v, txt in zip(('law', 'law uncertainty', 'Anderson', 'power law'), (r['law'], r['s_law'], r['anderson'], r['power']), vals):
        d = len(txt.split('.')[1]); pv = float(txt)
        if abs(v - pv) <= 0.5 * 10**(-d) + 1e-9:
            check(f'Table 6 {k} {lab} (mm/s)', v, pv, d)
        else:
            note(f'Table 6 {k} {lab} (mm/s)', v, pv, 10**(-d), 'the stored geometry is rounded as printed; see flybys_since_2015.py')
    check_true(f'Table 6 {k} rules', ', '.join(r['rules']) == rules, ', '.join(r['rules']) or '--')
t6 = table6(par=par); low = [r for r in t6 if r['hp_km'] < 2000]
check('Sec. 7 five below 2000 km: law, smallest magnitude (mm/s)', min(abs(r['law']) for r in low), 0.8, 1)
check('Sec. 7 law, largest magnitude (mm/s)', max(abs(r['law']) for r in low), 5.6, 1)
check('Sec. 7 power law, smallest magnitude (mm/s)', min(abs(r['power']) for r in low), 1.0, 1)
check('Sec. 7 power law, largest magnitude (mm/s)', max(abs(r['power']) for r in low), 4.9, 1)
check_true('Sec. 7 five encounters below 2000 km', len(low) == 5, str(len(low)))
check_true('Sec. 7 the date rule contains none; at eight at least one other rule predicts the law',
           sum(1 for r in t6 if r['rules']) == 8 and not any('date' in x for r in t6 for x in r['rules']))

# Appendix A
a = appendix_a()
for i, v in enumerate((2556.949, -9252.286, -348.478)):
    check(f'App. A r[{i}] (km)', a['r_vec'][i], v, 3)
for i, v in enumerate((12.238508, 3.097259, 7.565488)):
    check(f'App. A v[{i}] (km/s)', a['v_vec'][i], v, 6)
check('App. A |r| (km)', a['r'], 9605.426, 3)
check('App. A |v| (km/s)', a['v'], 14.71770, 5)
check('App. A specific energy (km^2/s^2)', a['E'], 66.8079, 4)
check('App. A V_inf (km/s)', a['vinf'], 11.5592, 4)
check('App. A eps', a['e'], 4.21986, 5)
check('App. A r_p (km)', a['rp'], 9605.426, 3)
check('App. A r_p (1 + eps) (1e7 m)', a['semilatus'] / 1e7, 5.013897, 6)
check('App. A s_z incoming', a['sz_in'], 0.490801, 6)
check('App. A s_z outgoing', a['sz_out'], 0.507995, 6)
check('App. A delta_in (deg)', a['din'], 29.3932, 4)
check('App. A delta_out (deg)', a['dout'], 30.5304, 4)
check('App. A cos delta_in', a['cos_in'], 0.871272, 6)
check('App. A cos delta_out', a['cos_out'], 0.861360, 6)
check('App. A dcos', a['dcos'], 0.009912, 6)
check('App. A Eq. (A3) (mm/s)', a['dvp'], 0.0504, 4)

n_fail = results.count(False)
print(f"\n{len(results) - n_fail} of {len(results)} checks pass")
sys.exit(1 if n_fail else 0)

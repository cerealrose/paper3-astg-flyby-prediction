"""Earth flybys since 2015 (Section 7, Table 6).

The geometry of each encounter is the osculating hyperbola of the JPL Horizons state nearest perigee, in the frame of
the Earth's true equator of date, sampled every 2 min (Section 7).  data/flybys_since_2015.csv holds that geometry as
printed in Table 6, rounded (h_p to 1 km, V_inf to 0.01 km/s, declinations to 0.01 deg); from these rounded inputs the
predictions agree with the table to within one unit of the last printed digit (the Anderson values of OSIRIS-REx in
2017 and 2023 and both values of JUICE in 2024 differ by that much).  python flybys_since_2015.py --horizons refetches the states at full precision (needs network
access and the requests package).

Predictions are changes of perigee speed in mm/s: the law at L = 17.3 m with its uncertainty at f = 0.58 (the value
quoted in the caption), the Anderson relation converted to perigee and the power law of Eq. (17) of the first paper.
The last column lists the rules whose class contains the encounter (second paper)."""
import argparse
import csv
import os
import numpy as np
import astg
import likelihood as lk
import clipper as cl
from predictions import parameters

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'data', 'flybys_since_2015.csv')
F_QUOTED = 0.58


def load(path=DATA):
    with open(path, newline='') as fh:
        return [dict(r, hp_km=float(r['hp_km']), Vinf_km_s=float(r['Vinf_km_s']), delta_in_deg=float(r['delta_in_deg']),
                     delta_out_deg=float(r['delta_out_deg'])) for r in csv.DictReader(fh)]


def horizons(row):
    """Geometry from Horizons: 2-min states over +-2 days of the listed date, equator of date, nearest to perigee."""
    from horizons_clipper import query
    d = np.datetime64(row['date'])
    span = {'START_TIME': f"'{d - 2}'", 'STOP_TIME': f"'{d + 3}'", 'STEP_SIZE': "'2m'"}
    _, _, s, _ = query(row['naif_id'], span, 'BODY')
    i = int(np.argmin(np.linalg.norm(s[:, :3], axis=1)))
    g = cl.asymptotes(s[i, :3], s[i, 3:6])
    return dict(row, hp_km=g['rp'] - cl.RE, Vinf_km_s=g['vinf'], delta_in_deg=g['din'], delta_out_deg=g['dout'], source='JPL Horizons')


def table6(rows=None, par=None):
    rows = rows or load(); par = par or parameters()
    pw = par['power']; out = []
    for r in rows:
        d = astg.derived(r)
        law = astg.law_dvp(r, par['L4'])
        power = pw['K'] * d['dcos'] * (d['vinf'] / 8e3)**pw['beta'] * (d['rp'] / 7e6)**(-pw['alpha']) / d['vp'] * 1e3
        rec = dict(r, date=r['date'])
        rules = [lk.RULE_LABELS[k] for k, f in lk.RULES.items() if f(rec)]
        out.append(dict(r, law=law, s_law=abs(law) * np.hypot(par['u4'], F_QUOTED), anderson=astg.anderson_dvp(r), power=power,
                        rules=rules))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--horizons', action='store_true'); args = ap.parse_args()
    rows = load()
    if args.horizons:
        rows = [horizons(r) for r in rows]
    print('Table 6. Earth flybys since 2015 (mm/s)')
    for r in table6(rows):
        tag = ' (divert burn)' if r['divert_burn'] == 'yes' else ''
        print(f"  {r['encounter']:19s} hp {r['hp_km']:8.1f} km  Vinf {r['Vinf_km_s']:6.3f}  delta {r['delta_in_deg']:+7.2f} {r['delta_out_deg']:+7.2f}  "
              f"law {r['law']:+.3f} +- {r['s_law']:.3f}  Anderson {r['anderson']:+.3f}  power {r['power']:+.3f}  "
              f"rules: {', '.join(r['rules']) or '--'}{tag}")
    low = [r for r in table6(rows) if r['hp_km'] < 2000]
    print(f"  below 2000 km: law {min(abs(r['law']) for r in low):.1f} to {max(abs(r['law']) for r in low):.1f} mm/s, "
          f"power law {min(abs(r['power']) for r in low):.1f} to {max(abs(r['power']) for r in low):.1f}")

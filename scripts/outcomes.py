"""Reading the outcome (Section 6, Table 5, Section 6.3).

sigma_obs combines the noise-only limit of Table 3 (the baseline, and the most pessimistic case: 6 h gap, solar
pressure estimated, noise 0.2 mm/s) with the 0.0021 mm/s that remains of the conventional effects after modelling
(Table 4), in quadrature.  A deviation is |observed - P| / sqrt(sigma_obs^2 + sigma_P^2), with sigma_P the uncertainty
of the prediction in Table 2 (intrinsic scatter included); the rules predict exactly zero.

  detection        a change above +3 sigma_obs: P(obs > 3 sigma_obs) for obs ~ N(P, sigma_obs^2 + sigma_P^2)
  likelihood ratio of the rules over the law for an observed x: N(x; 0, sigma_obs^2) / N(x; P, sigma_obs^2 + sigma_P^2)
  mixtures         a detection under a mixture is w times the probability that its relation component exceeds
                   +3 sigma_obs; the probability of an outcome x under a mixture is w N(x; P, sigma_obs^2 + (f P)^2) +
                   (1 - w) N(x; 0, sigma_obs^2); B is its ratio for the law and the Anderson mixtures and the margin of
                   12.7 in AICc of the first paper becomes 12.7 - 2 ln B
  floor            the same with sigma_obs = 0.05 and 0.1 mm/s (Section 6.3)
  reading rule     the thresholds of Section 6.2: a third of Eq. (4) and a third of the Anderson prediction"""
import numpy as np
from scipy import optimize, stats
import astg
import likelihood as lk
from covariance import analyse
from perturbations import budget
from predictions import predict

PESSIMISTIC = dict(gap_h=3.0, est_srp=True, noise_mm=0.2)      # 6 h gap (+-3 h), solar pressure estimated, 0.2 mm/s


def gauss(x, mu, s):
    return stats.norm.pdf(x, mu, s)


def tracking(floor=None):
    floor = floor if floor is not None else budget()['total']
    out = {'floor': floor}
    for name, kw in (('baseline', {}), ('pessimistic', PESSIMISTIC)):
        noise = analyse(**kw)[0]
        out[name] = dict(noise=noise, sigma_obs=np.hypot(noise, floor))
    return out


def readings(p, so):
    """Deviations, detection probabilities and likelihood ratios for a measurement uncertainty so (mm/s)."""
    par = p['par']
    law = (p['law4'], p['s_law4']); l11 = (p['law11'], p['s_law11']); pw = (p['power'], p['s_power'])
    a_own = (p['anderson_p'], p['s_anderson_own']); a_com = (p['anderson_p'], p['s_anderson_common'])
    amix = (p['and_mix'], p['s_and_mix'])
    dev = lambda x, m: abs(x - m[0]) / np.hypot(so, m[1])
    detect = lambda m: stats.norm.sf(3 * so, m[0], np.hypot(so, m[1]))
    lr = lambda x, m: gauss(x, 0, so) / gauss(x, m[0], np.hypot(so, m[1]))
    f_lo, f_hi = (round(f, 2) for f in par['f4_ci'])
    law_f = lambda f: (p['law4'], p['law4'] * np.hypot(par['u4'], f))
    out = dict(sigma_obs=so)
    out['null'] = dict(law=dev(0, law), law_f_low=dev(0, law_f(f_lo)), law_f_high=dev(0, law_f(f_hi)), law11=dev(0, l11),
                       power=dev(0, pw), anderson_own=dev(0, a_own), anderson_common=dev(0, a_com))
    x = p['law4']
    out['law_sized'] = dict(rules=x / so, power=dev(x, pw), anderson_own=dev(x, a_own), anderson_common=dev(x, a_com),
                            anderson_mixture=dev(x, amix))
    out['anderson_sized'] = dict(law=dev(p['anderson_p'], law), rules=p['anderson_p'] / so)
    out['detect'] = dict(law=detect(law), law11=detect(l11), power=detect(pw))
    out['lr_zero'] = dict(law=lr(0, law), law11=lr(0, l11))
    out['lr_2sigma'] = lr(2 * so, law)
    out['lr_crossing'] = optimize.brentq(lambda k: lr(k * so, law) - 1, 0.5, 5.0)
    # power law across the 68% interval of alpha, at the scatter of the best fit
    ends = [P / np.hypot(so, par['power']['f'] * P) for P in p['power_ends'].values()]
    out['power_null_range'] = (min(ends), max(ends))
    # selection mixtures
    lm, am = par['law_mix'], par['and_mix']
    pmix = lambda xo, P, f, w: w * gauss(xo, P, np.hypot(so, f * P)) + (1 - w) * gauss(xo, 0, so)
    prob = lambda xo: (pmix(xo, p['law_mix'], lm['f'], lm['w']), pmix(xo, p['and_mix'], am['f'], am['w']))
    margin = lm['aicc'] - am['aicc']
    out['mixture_margin'] = margin
    for key, xo in (('null', 0.0), ('law_sized', p['law4']), ('anderson_sized', p['anderson_p'])):
        a, b = prob(xo)
        out['margin_' + key] = margin - 2 * np.log(a / b)
    det = lambda P, f, w: w * stats.norm.sf(3 * so, P, np.hypot(so, f * P))     # the relation component detected
    out['detect_mixture'] = dict(law=det(p['law_mix'], lm['f'], lm['w']), anderson=det(p['and_mix'], am['f'], am['w']))
    out['law_mix_vs_anderson_mixture'] = dev(p['law4'], amix)
    return out


def floor_readings(p, floor):
    law = (p['law4'], p['s_law4']); a = (p['anderson_p'], p['s_anderson_own'])
    s = lambda m: np.hypot(floor, m[1])
    return dict(law_dev=law[0] / s(law), law_detect=stats.norm.sf(3 * floor, law[0], s(law)),
                anderson_dev=a[0] / s(a), anderson_detect=stats.norm.sf(3 * floor, a[0], s(a)))


def outcome(p=None, tr=None):
    p = p or predict(); tr = tr or tracking()
    return dict(tracking=tr, baseline=readings(p, tr['baseline']['sigma_obs']), pessimistic=readings(p, tr['pessimistic']['sigma_obs']),
                floor_005=floor_readings(p, 0.05), floor_01=floor_readings(p, 0.1),
                threshold_law=p['law4'] / 3, threshold_anderson=p['anderson_p'] / 3)


if __name__ == '__main__':
    o = outcome(); tr = o['tracking']
    print(f"after modelling {tr['floor']:.4f} mm/s; sigma_obs baseline {tr['baseline']['sigma_obs']:.5f}, pessimistic {tr['pessimistic']['sigma_obs']:.4f}")
    b, q = o['baseline'], o['pessimistic']
    print('\nTable 5 (baseline / pessimistic)')
    print(f"  null: law {b['null']['law']:.1f} / {q['null']['law']:.1f} ({b['null']['law_f_high']:.1f} to {b['null']['law_f_low']:.1f} across f); "
          f"eleven-encounter {b['null']['law11']:.1f}; power {b['null']['power']:.1f} / {q['null']['power']:.1f}; Anderson own "
          f"{b['null']['anderson_own']:.1f} / {q['null']['anderson_own']:.1f}, common {b['null']['anderson_common']:.1f}")
    print(f"  near +0.05: rules {b['law_sized']['rules']:.1f} / {q['law_sized']['rules']:.1f}; power {b['law_sized']['power']:.1f} / "
          f"{q['law_sized']['power']:.1f}; Anderson own {b['law_sized']['anderson_own']:.1f} / {q['law_sized']['anderson_own']:.1f}, common "
          f"{b['law_sized']['anderson_common']:.1f}; Anderson mixture {b['law_sized']['anderson_mixture']:.1f} / {q['law_sized']['anderson_mixture']:.1f}")
    print(f"  near +0.28: law {b['anderson_sized']['law']:.1f} / {q['anderson_sized']['law']:.1f}")
    print(f"\ndetection if the law holds: {b['detect']['law']:.2f} / {q['detect']['law']:.2f}; eleven-encounter {b['detect']['law11']:.2f} / "
          f"{q['detect']['law11']:.2f}; power law {b['detect']['power']:.2f} / {q['detect']['power']:.2f}")
    print(f"likelihood ratio of the rules for a zero: {b['lr_zero']['law']:.1f} / {q['lr_zero']['law']:.1f}; against eleven-encounter "
          f"{b['lr_zero']['law11']:.1f} / {q['lr_zero']['law11']:.1f}; at 2 sigma_obs {b['lr_2sigma']:.1f}; favours the law beyond {b['lr_crossing']:.1f} sigma_obs")
    print(f"power law across alpha: a null lies {b['power_null_range'][0]:.1f} to {b['power_null_range'][1]:.1f} sigma")
    print(f"\nmixtures: margin {b['mixture_margin']:.1f}; after a null {b['margin_null']:.1f} / {q['margin_null']:.1f}; after +0.05 "
          f"{b['margin_law_sized']:.1f} / {q['margin_law_sized']:.1f}; after +0.28 {b['margin_anderson_sized']:.1f} / {q['margin_anderson_sized']:.1f}")
    print(f"  detection under the mixtures (baseline): law {b['detect_mixture']['law']:.2f}, Anderson {b['detect_mixture']['anderson']:.2f}")
    print(f"\nfloor 0.05: law {o['floor_005']['law_dev']:.2f} sigma, detection {o['floor_005']['law_detect']:.2f}; Anderson {o['floor_005']['anderson_dev']:.1f} sigma, "
          f"{o['floor_005']['anderson_detect']:.2f}")
    print(f"floor 0.1:  law {o['floor_01']['law_dev']:.2f} sigma, detection {o['floor_01']['law_detect']:.2f}; Anderson {o['floor_01']['anderson_dev']:.1f} sigma, "
          f"{o['floor_01']['anderson_detect']:.2f}")
    print(f"\nreading rule thresholds: {o['threshold_law']:.4f} and {o['threshold_anderson']:.3f} mm/s")

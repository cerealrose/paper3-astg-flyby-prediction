# Application of the ASTG-Model to Earth Flyby Encounters: On a Pre-Flyby Predictive Test of the ASTG

P. A. Nesvinga<sup>1,2</sup>, B. C. Jones<sup>3</sup> and G. G. Nyambuya<sup>1,2</sup>

<sup>1</sup> Fundamental Theoretical Physics Group, National University of Science and Technology, Bulawayo, Zimbabwe<br>
<sup>2</sup> Department of Applied Physics, National University of Science and Technology, Bulawayo, Zimbabwe<br>
<sup>3</sup> Department of Applied Mathematics, National University of Science and Technology, Bulawayo, Zimbabwe

Data and code for the third and final paper of the series. Preprint: [doi:10.5281/zenodo.24695460](https://doi.org/10.5281/zenodo.24695460)
(Zenodo, 30 November 2026), to be submitted to *Advances in Space Research*.
Code archived with the release [`v2.0-preflyby`](https://github.com/cerealrose/paper3-astg-flyby-prediction/releases/tag/v2.0-preflyby) (commit `25a1d97`):
[doi:10.5281/zenodo.24698003](https://doi.org/10.5281/zenodo.24698003) (Zenodo, 30 November 2026).

The paper applies the models of the two companion papers, ahead of the event, to the Earth gravity assist of Europa
Clipper on 3 December 2026 (perigee 20:14:11.5 UTC at 3234 km, asymptotic declinations +29.39° and +30.53° from the
Earth's equator of date). All four selection rules predict no anomaly. The phenomenological law
ΔV<sub>p</sub>/V<sub>p</sub> = (L/p<sub>s</sub>) Δcos δ with L = 17.3 m predicts +0.0504 ± 0.0302 mm/s at perigee, or
+0.0224 mm/s with its length fitted to all eleven encounters; the steep power law of the first paper predicts
+0.0161 mm/s and the Anderson relation +0.279 mm/s. Deep Space Network Doppler over ±3 days would measure a change at
perigee to 0.0053 mm/s (1σ).

## The archived version and the reading rule

Section 6.2 of the paper fixes in advance how the outcome will be read. Its second point is that the predictions are
recomputed from the reconstructed trajectory **with the code of this repository as archived before the encounter**,
without refitting the length, the scatter, the Anderson constant, the mixture parameters or the rules. That archived
version is the release [`v2.0-preflyby`](https://github.com/cerealrose/paper3-astg-flyby-prediction/releases/tag/v2.0-preflyby) (commit `25a1d97`),
archived on Zenodo on 30 November 2026 as [doi:10.5281/zenodo.24698003](https://doi.org/10.5281/zenodo.24698003). To recompute the predictions for a reconstructed perigee state, replace the
`clipper_perigee_equator_of_date` row of `data/horizons_states.csv` (and the ICRF row, for the tracking and shadow
calculations) and run `python predictions.py`.

## What the paper says is here

Appendix B of the paper reads:

> The Horizons state vectors, the osculating-element and prediction code of Sections 2 and 3, the covariance analysis of Section 4, the shadow, radiation-pressure, thermal and drag calculations of Section 5, the outcome analysis of Section 6 and the code producing Figures 1–3 are available at https://github.com/cerealrose.

| Item in the paper | Where it is |
|---|---|
| Horizons state vectors | `data/horizons_states.csv` (provenance in `data/README.md`); `scripts/horizons_clipper.py` fetches them again |
| Osculating elements, Section 2.1, Table 1 and Eq. (3) | `scripts/clipper.py`, `scripts/geometry.py` |
| Sensitivity to the remaining trajectory corrections, Section 2.2 | `scripts/predictions.py` |
| Predictions, Section 3, Table 2 and Appendix A | `scripts/predictions.py`, with the fits of the companion papers in `scripts/likelihood.py` |
| Covariance analysis, Section 4 and Table 3 | `scripts/covariance.py` |
| Drag, shadow, Earth albedo and infrared, Section 5 and Table 4 | `scripts/perturbations.py` |
| Thermal recoil of the arrays, Section 5.3 | `scripts/thermal.py` |
| Outcome analysis, Section 6, Table 5 and the thresholds of the reading rule | `scripts/outcomes.py` |
| Earth flybys since 2015, Section 7 and Table 6 | `scripts/flybys_since_2015.py`, `data/flybys_since_2015.csv` |
| Figures 1 to 3 | `scripts/figures.py`, written to `figures/` |
| Every number against the printed value | `scripts/check_against_paper.py` |

The predictions use parameters from the companion papers, recomputed here from `data/earth_flybys.csv` rather than
copied: the least-squares length of the four anomalous encounters and its intrinsic scatter, the joint
maximum-likelihood fit, the five-encounter refits with the drag-corrected Galileo II and the revised Cassini value,
the eleven-encounter fit, the power law of Eq. (17) of the first paper, the two-term angular law of the second paper
and the selection mixtures of Table 9 of the first paper. `scripts/likelihood.py` holds the likelihood models and is
shared by the three repositories.

## Running it

Python 3.9 or later with the packages in `requirements.txt`:

```
pip install -r requirements.txt
cd scripts
python check_against_paper.py
```

`check_against_paper.py` recomputes the numbers of the text, Tables 1 to 6 and Appendix A, compares each with the
value printed in the paper at the printed precision and prints one PASS or FAIL line per number (347 in all, in about
a minute; the covariance analyses take most of it). Four NOTE lines mark Table 6 values that the rounded geometry of
`data/flybys_since_2015.csv` reproduces only to within one unit of the last printed digit; `flybys_since_2015.py
--horizons` refetches that geometry at full precision. Each of the other scripts prints its own section and
`python figures.py` redraws the three figures in about a minute.

Everything runs offline from the stored states. `horizons_clipper.py` and `flybys_since_2015.py --horizons` need
network access (they also run in Google Colab). Horizons serves its latest trajectory solution, so after further orbit
determination the states it returns will differ slightly from the stored ones.

## Data

| File | Contents |
|---|---|
| `data/horizons_states.csv` | Europa Clipper (NAIF −159) at closest approach, 2026-12-03 20:15:20.7 TDB, in the ICRF and in the Earth's true equator of date, and the Sun at that instant; see `data/README.md` |
| `data/earth_flybys.csv` | The twelve documented Earth flybys of the first paper (columns described in the [first repository](https://github.com/cerealrose/paper1-astg-flyby-foundation)) |
| `data/flybys_since_2015.csv` | Geometry of the ten Earth flybys since 2015 as printed in Table 6 |

Spacecraft quantities follow the JPL press kit: arrays of 102 m<sup>2</sup> in total and a launch mass of 5800 kg. The 25 m<sup>2</sup>
added for the bus and high-gain antenna and the radiation-pressure coefficient of 1.2 are estimates, as the paper states.

## Companion papers

| Paper | Preprint | Code | Repository |
|---|---|---|---|
| Application of the ASTG-Model to Earth Flyby Encounters: Plausible Origins and Velocity Anomalies | [10.5281/zenodo.24694754](https://doi.org/10.5281/zenodo.24694754) | [10.5281/zenodo.24698495](https://doi.org/10.5281/zenodo.24698495) | [paper1-astg-flyby-foundation](https://github.com/cerealrose/paper1-astg-flyby-foundation) |
| A Drag Model for the Low-Perigee Galileo II Encounter and the Manoeuvre-Affected and Null Earth Gravity Assists | [10.5281/zenodo.24695225](https://doi.org/10.5281/zenodo.24695225) | [10.5281/zenodo.24698542](https://doi.org/10.5281/zenodo.24698542) | [paper2-astg-flyby-anomalies](https://github.com/cerealrose/paper2-astg-flyby-anomalies) |

## Earlier version

The code that accompanied the October 2026 draft, which predicted from the ASTG coupling λ<sub>1</sub> without the
intrinsic scatter, is kept in the history of this repository at commit
[`af6cac2`](https://github.com/cerealrose/paper3-astg-flyby-prediction/tree/af6cac2).

## Licence and citation

Code is under the MIT licence and the data files and figures under CC BY 4.0; see `LICENSE`. Citation details are in
`CITATION.cff`.

Contact: P. A. Nesvinga, praise.nesvinga@nust.ac.zw

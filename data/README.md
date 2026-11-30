# Data

## horizons_states.csv

Geocentric states from the JPL Horizons service at the closest approach of Europa Clipper (NAIF −159), 2026 December 3,
20:15:20.7 TDB (20:14:11.5 UTC for TDB − UTC = 69.184 s), found as the zero of the range rate. All rows come from the
trajectory segment `trj_260808-270123-dco2609230549-cruise019-pred-OD092`, a prediction from orbit determination with
tracking data through 22 September 2026.

| Label | Frame | Contents |
|---|---|---|
| `clipper_perigee_icrf` | ICRF (`REF_PLANE='FRAME'`) | Position (km) and velocity (km/s) of the spacecraft |
| `clipper_perigee_equator_of_date` | Earth true equator and node of date (`REF_PLANE='BODY'`) | The same state; the declinations of the law are measured from this equator |
| `sun_at_perigee_icrf` | ICRF | Position of the Sun (km) |

**Provenance.** The rows were retrieved in October 2026 from the Horizons revision of 30 September 2026. The paper
(Section 2.1) uses states last retrieved on 19 November 2026 from the revision of 2 November 2026, which serves the same
prediction for the encounter: its ICRF perigee state is unchanged and its state in the frame of the equator of date
differs by 0.2 m. A difference of 0.2 m at 9605 km moves the declinations by about 10<sup>−6</sup>° and changes none of the
printed values; Appendix A of the paper prints the equator-of-date state to 1 m and 1 mm/s, and it agrees with the
row here to every printed digit. `scripts/horizons_clipper.py` writes the rows again from the current Horizons solution.

## earth_flybys.csv

The twelve documented Earth flybys of the first paper, shared by the three repositories. Columns are described in the
[first repository](https://github.com/cerealrose/paper1-astg-flyby-foundation).

## flybys_since_2015.csv

The ten Earth flybys since 2015 of Table 6, with the geometry printed there: perigee altitude above the 6371 km mean
radius (rounded to 1 km), hyperbolic excess speed (to 0.01 km/s) and the declinations of the asymptotic velocity
vectors from the Earth's true equator of date (to 0.01°), from the osculating hyperbola of the Horizons state nearest
perigee, sampled every 2 min. `naif_id` and `date` are what `scripts/flybys_since_2015.py --horizons` uses to fetch
the states again at full precision; `divert_burn` marks the two encounters at which a sample capsule was released with
a divert burn near perigee.

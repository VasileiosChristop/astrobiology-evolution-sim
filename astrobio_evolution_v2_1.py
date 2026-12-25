"""
Astrobiology pipeline v2.1: Two-stage ML + co-evolving two-guild ecosystems

What changed since v2.0 (and why):

  (a) The 6-class Random Forest was dominated by heterotrophs (78% of the dataset), so
      P(photo) collapsed even on sunlit Earth and primary productivity went with it.
      v2.1 keeps the 6-class model for diagnostics only and adds a dedicated, balanced
      4-class PRIMARY PRODUCER classifier trained on the 160 autotrophic strains
      (chemo_aerobic, chemo_anaerobic, methanogen, photosynthetic). Its probabilities are
      then gated by the physical energy actually available on the world - sunlight for
      photosynthesis, redox chemistry for chemosynthesis, plus oxygen compatibility - so a
      dark ocean can never be scored as photosynthetic and a lit surface is not drowned
      out by consumers. pressure_atm is dropped from the ML features (the v2.0 ablation
      showed it only added source signal: BacDive rows are all 1 atm) and now acts only
      in the GA, where barophily is a real physiological trait.

  (b) The GA optimised one solitary organism and reward-hacked the trait boundaries
      (metabolic_rate pinned at 2.0, radiation_shield at 0.0). v2.1 evolves a linked
      two-guild mini-ecosystem per world:
        Guild 1, primary producers  - autotrophic metabolisms only, powered by the gated
                                      producer probabilities and the physical energy flux;
        Guild 2, consumers/decomposers - heterotrophs whose energy ceiling is strictly
                                      Lindeman-capped at TROPHIC_EFFICIENCY x the producer
                                      guild's biomass flux. No producers, no consumers.
      Four new mechanisms remove the boundary attractors:
        * saturating (Michaelis-Menten) uptake vs super-linear maintenance, so metabolic
          rate is resource-limited: r-strategists on rich worlds, K-strategists on
          oligotrophic ones instead of 2.0 everywhere;
        * a discrete microhabitat gene (exposed_pelagic / benthic_biofilm /
          endolithic_subsurface) that trades light and radiation exposure against
          chemical access, shelter and locomotion cost, so radiation_shield is only
          worth paying for where the organism is actually exposed;
        * a dormancy gene (spores, cysts, cryptobiosis) that buffers the world's
          env_variability at the cost of active growth time and upkeep;
        * grazing feedback: once consumers are viable they impose a mortality on
          producers that skeleton investment or benthic shelter can offset.

  v2.1 patch (after inspecting the first v2.1 results):
  1. primary_productivity = sum over producer classes of gated probability x physical energy,
     and the consumer food ceiling is now derived from it.
  2. Envelope bounds come from all strains of a class (growth limits AND optima, 2nd-98th
     percentile), not only the subset with a measured growth range.
  3. Body size is limited by microhabitat, oxygen diffusion and a super-linear transport cost;
     eyes only help motile consumers in the light; no swimming inside biofilms or rock.
  4. Rock-dwellers get much less chemical flux; surface life on land pays a UV penalty.
  5. Trait descriptions match the evolved values.
  6. Resting stages now also narrow the fluctuation the active cell feels; temperature and
     salinity swings, thermophily and dormancy costs are lower.
The size, UV, dormancy and consumer-food constants are calibration choices made to give
ecologically sensible outcomes. They are not measurements, so treat those outcomes as
model assumptions rather than independent predictions.

Hard astrobiological constraint, unchanged from v2.0 and NOT buffered by dormancy:
  liquid water and water activity are environment-level vetoes. Dormancy only buffers
  intermittent stress on a world that is habitable in the first place; it can never make
  Venus's surface or today's Mars habitable.

Install:  pip install numpy pandas scikit-learn matplotlib
Usage:
    python astrobio_evolution_v2_1.py [--extremophiles PATH] [--planets PATH] [--outdir PATH]
                                      [--seed N] [--generations N] [--pop N] [--restarts N]

Writes (to --outdir, default: results_v2_1 next to this script):
    confusion_matrix_v2_1.png, confusion_matrix_producers_v2_1.png, model_diagnostics_v2_1.png,
    planet_producer_probabilities_v2_1.png, ecosystem_guilds_v2_1.png,
    planet_predictions_v2_1.csv, evolved_ecosystems_v2_1.csv

planets_v2_1.csv columns:
    name, temperature_K, pH, pressure_atm, oxygen, gravity_g,
    medium             (land | ocean | atmosphere) -> which locomotion modes make sense
    water_activity     (0..1)  -> terrestrial life fails below ~0.58
    salinity_pct       (% NaCl equivalent)
    light              (0..1)  -> fraction of Earth-surface daylight in the habitable layer
    chemical_energy    (0..1)  -> available redox energy (H2, H2S, CH4, Fe2+ ...)
    surface_radiation  (0..1)  -> DNA-damaging flux at the exposed surface
    env_variability    (0..1)  -> episodic/seasonal fluctuation of the habitat

Where env_variability comes from (no measurement exists for any of these; they are
ordered judgements from the physical setting, like PLANET_DEFAULTS in v1.0/v2.0):
    Enceladus_Ocean 0.05, Europa_Ocean 0.05   deep, buffered, isolated subsurface oceans
    Venus_Surface 0.05                        slow rotator, thick atmosphere, no diurnal swing
    Earth_Ocean 0.15                          seasonal mixing, but a huge thermal buffer
    Titan_Surface 0.25                        seasonal methane cycle on a 29.5-year orbit
    Earth_Surface 0.35                        day/night, weather and seasons
    Enceladus_Hydrothermal_Vent 0.45          episodic vent mixing; individual vents are short-lived
    Venus_Clouds_55km 0.50                    vertical mixing moves droplets through the layer
    TRAPPIST-1e 0.50                          M-dwarf flares on a tidally locked world
    Mars_Surface 0.90                         extreme diurnal/seasonal swings, transient brines

Where salinity_pct comes from (unchanged from v2.0):
    Earth_Surface       0.1   non-saline soil water and fresh water (below ~0.13%)
    Earth_Ocean         3.5   mean seawater, 35 g/kg
    Venus_Clouds_55km   0.0   droplets are concentrated sulfuric acid, not brine; the
                              stress on life is already in water_activity = 0.004
    Venus_Surface       0.0   no liquid phase at 737 K
    Mars_Surface       20.0   assumed brine, 15-20% range; real liquids at 210 K would be
                              perchlorates near 44 wt% (Toner et al. 2015; Rivera-Valentin
                              et al. 2020), so NaCl-equivalent is only a stand-in
    Enceladus_Ocean     1.5   salt-rich plume grains, 0.5-2% by mass (Postberg et al. 2009)
    Enceladus_Hydrothermal_Vent 1.5   same ocean, sampled at an alkaline seafloor vent
    Europa_Ocean        5.0   poorly constrained, models span orders of magnitude (Hand &
                              Chyba 2007); upper end of 3.5-5% fits a_w = 0.95 best
    Titan_Surface       0.0   liquid methane/ethane does not dissolve salts
    TRAPPIST-1e         3.5   no measurement exists; Earth-seawater placeholder
"""
import argparse
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")              # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

# pressure_atm is deliberately NOT an ML feature in v2.1: every BacDive row carries the
# default 1 atm, so it taught the forest which source a row came from. It stays in the GA.
FEATURES = ["temperature_K", "pH", "oxygen", "salinity_pct"]
TARGET = "metabolism"
CV_FOLDS = 5
MODEL_SEED = 42

# Guild 1 evolves among these; Guild 2 among the heterotrophs.
PRODUCER_CLASSES = ["chemo_aerobic", "chemo_anaerobic", "methanogen", "photosynthetic"]
CONSUMER_CLASSES = ["heterotroph_aerobic", "heterotroph_anaerobic"]

# Source-bias check: ~28% of all rows (52% of the autotrophs) have no salinity value
ABLATION_SETS = {
    "Full v2.1 (T, pH, O2, salinity)": FEATURES,
    "Without salinity (T, pH, O2)": ["temperature_K", "pH", "oxygen"],
    "Without oxygen (T, pH, salinity)": ["temperature_K", "pH", "salinity_pct"],
}

# A result below this is treated as "no viable life" (same threshold as v1.0 and v2.0).
MIN_VIABLE_FITNESS = 0.05

# Trophic ecology: consumers live off what producers make (Lindeman, 1942).
TROPHIC_EFFICIENCY = 0.125     # share of energy passed up one trophic step (typically 0.10-0.15)
CHEMOSYNTHESIS_YIELD = 0.25    # energy flux of redox chemistry relative to sunlight (chemosynthetic
                               # ecosystems are far less productive than photosynthetic ones)
MIN_PRODUCER_FLUX = 0.01       # realised production below this cannot feed any consumer guild

rng = np.random.default_rng(42)


def seed_all(seed: int):
    """Re-seed both random generators (so each run is reproducible)."""
    global rng
    rng = np.random.default_rng(seed)
    random.seed(seed)


# =============================================================== ML: metabolism
# Which genome energy source does each ML metabolism class belong to?
METABOLISM_TO_SOURCE = {
    "photosynthetic": "photo",
    "photo_heterotroph": "photo",
    "chemo_anaerobic": "chemo",
    "chemo_aerobic": "chemo",
    "methanogen": "chemo",
    "heterotroph_aerobic": "heterotroph",
    "heterotroph_anaerobic": "heterotroph",
}

SHORT_NAMES = {      # for narrow tables and figure axes
    "photosynthetic": "photo",
    "chemo_aerobic": "chemo_aer",
    "chemo_anaerobic": "chemo_anaer",
    "heterotroph_aerobic": "hetero_aer",
    "heterotroph_anaerobic": "hetero_anaer",
    "methanogen": "methanogen",
}


def source_of(label: str):
    """Map an ML class to a genome energy source (explicit table, then keyword fallback)."""
    if label in METABOLISM_TO_SOURCE:
        return METABOLISM_TO_SOURCE[label]
    low = label.lower()
    if "photo" in low:
        return "photo"
    if "chemo" in low or "methan" in low or "litho" in low:
        return "chemo"
    if "hetero" in low:
        return "heterotroph"
    return None


def make_model() -> Pipeline:
    """Imputation lives inside the pipeline, so each CV fold learns its own medians."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("forest", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                          random_state=MODEL_SEED, n_jobs=-1)),
    ])


def train_model(df: pd.DataFrame, features: list = None) -> Pipeline:
    features = features or FEATURES
    return make_model().fit(df[features], df[TARGET])


def cross_validate(df: pd.DataFrame, features: list):
    """Stratified k-fold CV. Returns (scores per fold, out-of-fold predictions)."""
    X, y = df[features], df[TARGET]
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=MODEL_SEED)
    predicted = pd.Series(index=y.index, dtype=object)
    scores = []
    for train, test in cv.split(X, y):
        fold = make_model().fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test])
        predicted.iloc[test] = fold
        truth = y.iloc[test]
        scores.append({"Accuracy": accuracy_score(truth, fold),
                       "Macro-F1": f1_score(truth, fold, average="macro", zero_division=0),
                       "Weighted-F1": f1_score(truth, fold, average="weighted", zero_division=0)})
    return pd.DataFrame(scores), predicted


def evaluate(df: pd.DataFrame, title: str) -> tuple:
    """Print the CV evaluation of one classifier. Returns (scores, confusion matrix)."""
    y = df[TARGET]
    classes = sorted(y.unique())
    scores, predicted = cross_validate(df, FEATURES)

    print(f"=== {title}: stratified {CV_FOLDS}-fold cross-validation ===")
    print(f"{len(y)} rows, {len(classes)} classes, "
          f"majority-class accuracy = {y.value_counts(normalize=True).max():.3f}")
    for metric in scores:
        print(f"  {metric:<12} {scores[metric].mean():.3f} +/- {scores[metric].std():.3f}")

    print("\nPer-class report (out-of-fold predictions):")
    print(classification_report(y, predicted, labels=classes, digits=3, zero_division=0))

    matrix = pd.DataFrame(confusion_matrix(y, predicted, labels=classes),
                          index=classes, columns=classes)
    print("Confusion matrix (rows = true, columns = predicted):")
    print(matrix.rename(columns=SHORT_NAMES).to_string())
    return scores, matrix


def report_extras(extremo_df: pd.DataFrame, model: Pipeline):
    """Feature importances and the source-bias ablation. Returns both as tables."""
    importances = pd.Series(model.named_steps["forest"].feature_importances_,
                            index=FEATURES).sort_values(ascending=False)
    print("\nFeature importances, 6-class model (mean decrease in impurity):")
    print(importances.round(3).to_string())

    rows = {}
    for name, features in ABLATION_SETS.items():
        scores, _ = cross_validate(extremo_df, features)
        rows[name] = {"mean": scores["Macro-F1"].mean(), "sd": scores["Macro-F1"].std()}
    ablation = pd.DataFrame(rows).T
    print("\nSource-bias ablation, 6-class model (CV Macro-F1, same folds):")
    for name, row in ablation.iterrows():
        change = row["mean"] - ablation["mean"].iloc[0]
        print(f"  {name:<36} {row['mean']:.3f} +/- {row['sd']:.3f}   ({change:+.3f})")
    return importances, ablation


def predict_planets(model, planets_df: pd.DataFrame) -> pd.DataFrame:
    """Rows = planets, columns = metabolism classes, values = probabilities."""
    proba = model.predict_proba(planets_df[FEATURES])
    return pd.DataFrame(proba, columns=model.classes_, index=planets_df.index)


def out_of_distribution(extremo_df: pd.DataFrame, row: pd.Series) -> list:
    """Features of a planet that fall outside the range seen in the training data."""
    return [f for f in FEATURES if not (extremo_df[f].min() <= row[f] <= extremo_df[f].max())]


# ====================================================== physical energy gating
PASTEUR_O2 = 0.01        # ~1% of Earth's O2 (Pasteur point): half-speed aerobic respiration
ANAEROBE_O2_TOL = 0.05   # oxygen level at which a strict anaerobe is already half poisoned


def oxygen_gate(metabolism: str, oxygen: float) -> float:
    """0..1 compatibility of a metabolism with the world's oxygen level.

    Aerobes need O2 and saturate above the Pasteur point; strict anaerobes and methanogens
    are poisoned by it. Oxygenic photosynthesis makes its own O2, so it is not gated.
    """
    if metabolism == "photosynthetic":
        return 1.0
    if metabolism.endswith("_aerobic"):
        return oxygen / (oxygen + PASTEUR_O2)
    return 1.0 / (1.0 + oxygen / ANAEROBE_O2_TOL)


def energy_gate(metabolism: str, light: float, chemical_energy: float) -> float:
    """Physical energy flux available to this producer metabolism, in sunlight units."""
    if metabolism == "photosynthetic":
        return light
    return CHEMOSYNTHESIS_YIELD * chemical_energy


def gate_producers(probs: pd.Series, light: float, chemical_energy: float, oxygen: float) -> dict:
    """Weight the 4-class producer probabilities by the energy that physically exists.

    Returns {"flux": per-class usable energy flux, "gated": renormalised probabilities,
             "productivity": total primary productivity}. With light = 0 the photosynthetic
    probability is exactly 0 and its mass is renormalised onto the chemosynthetic classes.

    Productivity is the energy available to the GATED community: sum(gated x energy). Oxygen
    compatibility is already inside the gated probabilities, so it is not applied twice.
    """
    flux = {c: float(probs.get(c, 0.0)) * energy_gate(c, light, chemical_energy)
            * oxygen_gate(c, oxygen) for c in PRODUCER_CLASSES}
    total = sum(flux.values())
    if total > 0:
        gated = {c: v / total for c, v in flux.items()}
    else:
        gated = {c: 0.0 for c in PRODUCER_CLASSES}
    productivity = sum(gated[c] * energy_gate(c, light, chemical_energy) for c in PRODUCER_CLASSES)
    return {"flux": flux, "gated": gated, "productivity": productivity}


# ================================================================ environment
@dataclass
class Environment:
    name: str
    temperature_K: float
    pH: float
    pressure_atm: float
    oxygen: float             # 0 .. 1 (relative to Earth)
    gravity_g: float
    salinity_pct: float       # % NaCl equivalent
    light: float              # 0 (dark) .. 1 (Earth surface daylight)
    chemical_energy: float    # 0 .. 1 (H2, H2S, CH4, Fe2+ ... available redox energy)
    radiation: float          # 0 .. 1 (1 = very damaging), at the exposed surface
    env_variability: float    # 0 .. 1 (episodic / seasonal fluctuation)
    medium: str = "land"            # land | ocean | atmosphere
    water_activity: float = 1.0     # a_w, 0..1
    producer_flux: dict = field(default_factory=dict)      # gated energy flux per producer class
    producer_gated: dict = field(default_factory=dict)     # gated probabilities per producer class
    primary_productivity: float = 0.0                      # sum of gated prob. x energy


CSV_DEFAULTS = dict(light=0.5, chemical_energy=0.3, surface_radiation=0.3,
                    env_variability=0.3, water_activity=0.98, medium="land")


def build_environments(planets_df: pd.DataFrame, producer_probs: pd.DataFrame) -> list:
    envs = []
    for i, row in planets_df.iterrows():
        values = {}
        for key, default in CSV_DEFAULTS.items():
            value = row[key] if key in planets_df.columns else np.nan
            if isinstance(value, str) or pd.notna(value):
                values[key] = value
            else:
                values[key] = default
                print(f"  [note] '{row['name']}' has no {key}: assuming {default}")
        medium = str(values["medium"]).strip().lower()
        if medium not in MEDIA:
            raise ValueError(f"{row['name']}: medium must be one of {sorted(MEDIA)}, got '{medium}'")
        gates = gate_producers(producer_probs.loc[i], float(values["light"]),
                               float(values["chemical_energy"]), float(row["oxygen"]))
        envs.append(Environment(
            name=row["name"], temperature_K=float(row["temperature_K"]), pH=float(row["pH"]),
            pressure_atm=float(row["pressure_atm"]), oxygen=float(row["oxygen"]),
            gravity_g=float(row["gravity_g"]), salinity_pct=float(row["salinity_pct"]),
            light=float(values["light"]), chemical_energy=float(values["chemical_energy"]),
            radiation=float(values["surface_radiation"]),
            env_variability=float(values["env_variability"]),
            medium=medium, water_activity=float(values["water_activity"]),
            producer_flux=gates["flux"], producer_gated=gates["gated"],
            primary_productivity=gates["productivity"]))
    return envs


# ==================================================== physiological envelopes
# trait -> (lower limit column, upper limit column, optimum column, offset of the limit columns)
RANGE_COLUMNS = {
    "temperature": ("T_min", "T_max", "temperature_K", 273.15),   # limits in C, optimum in K
    "ph": ("pH_min", "pH_max", "pH", 0.0),
    "salinity": ("salinity_min", "salinity_max", "salinity_pct", 0.0),
}
MIN_STRAINS = 10      # a class with fewer measured ranges takes its tolerance from all classes
BOUND_QUANTILE = 0.02  # envelope = 2nd to 98th percentile of the strains' bounds


@dataclass
class Envelope:
    """Observed limits of one trait in one metabolism class."""
    low: float             # 2nd percentile of each strain's lowest known growth condition
    high: float            # 98th percentile of each strain's highest known growth condition
    tol_min: float         # 5th percentile, median and 95th percentile of the strains'
    tol_median: float      # tolerance (half of the measured growth range)
    tol_max: float
    strains: int           # strains that contribute to the bounds
    ranged: int            # measured growth ranges behind the tolerance values
    pooled: bool = False   # tolerance taken from all classes


def derive_envelopes(extremo_df: pd.DataFrame) -> dict:
    """envelopes[class][trait], plus the oxygen range.

    Bounds use EVERY strain: its measured limit where there is one, and its optimum, which
    is by definition a condition it grows in. Using only the strains with a measured range
    (about half) clipped phototrophs at 293 K and chemo_anaerobes at pH 9.0.
    """
    envelopes = {}
    for cls in sorted(extremo_df[TARGET].unique()):
        rows = extremo_df[extremo_df[TARGET] == cls]
        envelopes[cls] = {}
        for trait, (low_col, high_col, opt_col, offset) in RANGE_COLUMNS.items():
            lows = pd.concat([rows[low_col] + offset, rows[opt_col]], axis=1).min(axis=1).dropna()
            highs = pd.concat([rows[high_col] + offset, rows[opt_col]], axis=1).max(axis=1).dropna()
            for source, pooled in ((rows, False), (extremo_df, True)):
                ranges = source[[low_col, high_col]].dropna()
                # min == max means that one condition was tested, not that the niche is a point
                ranges = ranges[ranges[high_col] > ranges[low_col]]
                if len(ranges) >= MIN_STRAINS:
                    break
            tolerance = (ranges[high_col] - ranges[low_col]) / 2
            envelopes[cls][trait] = Envelope(
                low=lows.quantile(BOUND_QUANTILE), high=highs.quantile(1 - BOUND_QUANTILE),
                tol_min=tolerance.quantile(0.05), tol_median=tolerance.median(),
                tol_max=tolerance.quantile(0.95), strains=len(lows), ranged=len(ranges),
                pooled=pooled)
        # BacDive has no numeric O2 range, so use the class's observed oxygen values
        envelopes[cls]["oxygen"] = (rows["oxygen"].min(), rows["oxygen"].max())
    return envelopes


def report_envelopes(envelopes: dict):
    print("\n=== EMPIRICAL PHYSIOLOGICAL ENVELOPES (BacDive growth ranges and optima) ===")
    print("limits = 2nd-98th percentile; tol = median half-width; n = strains/measured ranges; "
          "* = pooled tolerance")
    for cls, env in envelopes.items():
        parts = []
        for trait, label in (("temperature", "T (K)"), ("ph", "pH"), ("salinity", "salt (%)")):
            e = env[trait]
            digits = 0 if trait == "temperature" else 1
            parts.append(f"{label} {e.low:.{digits}f}-{e.high:.{digits}f}, tol {e.tol_median:.1f} "
                         f"(n={e.strains}/{e.ranged}{'*' if e.pooled else ''})")
        print(f"  {cls:<22} " + " | ".join(parts))


# ==================================================================== genome
LOCOMOTION = ["sessile", "crawling", "swimming", "flying", "floating"]   # floating = passive suspension

# Which locomotion modes are physically sensible in each medium
MEDIA = {
    "ocean":      {"swimming", "crawling", "sessile", "floating"},
    "land":       {"crawling", "sessile", "flying"},
    "atmosphere": {"floating", "flying"},
}
MEDIUM_PENALTY = 0.01        # multiplier for a locomotion mode that does not suit the medium
AW_MIN = 0.58                # terrestrial life fails below ~0.585 water activity
AW_WIDTH = 0.03              # steepness of the penalty below AW_MIN
FLOAT_SIZE_M = 1e-4          # 100 um: largest body that stays aloft passively in air


@dataclass
class Microhabitat:
    """Where in the habitat the organism lives, and what that costs it."""
    light: float          # fraction of the world's light that reaches it
    radiation: float      # fraction of the world's surface radiation that reaches it
    chemical: float       # access to redox gradients (best at the substrate / vent wall)
    variability: float    # fraction of the world's fluctuation it actually experiences
    exposure: float       # exposure to grazers
    locomotion: float     # multiplier on locomotion cost
    allowed: set          # locomotion modes that make sense there
    max_size_m: float     # largest body that physically fits this way of life


MICROHABITATS = {
    # open water, open air or bare exposed surface: all the light, all the radiation
    "exposed_pelagic": Microhabitat(light=1.00, radiation=1.00, chemical=0.60, variability=1.00,
                                    exposure=1.00, locomotion=1.0, allowed=set(LOCOMOTION),
                                    max_size_m=10.0),
    # attached film on sediment, rock or a vent chimney: the chemical gradients are here
    "benthic_biofilm": Microhabitat(light=0.30, radiation=0.40, chemical=1.00, variability=0.60,
                                    exposure=0.50, locomotion=0.6,
                                    allowed={"sessile", "crawling"}, max_size_m=0.5),
    # inside rock or ice, or in the deep regolith: sheltered, but completely dark
    "endolithic_subsurface": Microhabitat(light=0.00, radiation=0.10, chemical=0.40,
                                          variability=0.25, exposure=0.20, locomotion=0.4,
                                          allowed={"sessile"}, max_size_m=0.005),
}

GENE_RANGES = {                       # genes with the same limits in every metabolism class
    "log_size_m": (-5.0, 1.0),        # 10 micrometres .. 10 metres
    "pressure_tol_atm": (0.0, 3.0),   # log10 of tolerated pressure
    "skeleton": (0.0, 1.0),
    "metabolic_rate": (0.1, 2.0),
    "eye_investment": (0.0, 1.0),
    "flatness": (0.0, 1.0),
    "radiation_shield": (0.0, 1.0),
    "dormancy_investment": (0.0, 1.0),
}


def class_gene_ranges(envelopes: dict) -> dict:
    """Add each class's empirical limits to the shared gene ranges."""
    ranges = {}
    for cls, env in envelopes.items():
        t, p, s = env["temperature"], env["ph"], env["salinity"]
        ranges[cls] = {
            **GENE_RANGES,
            "thermal_opt_K": (t.low, t.high), "thermal_tol_K": (t.tol_min, t.tol_max),
            "ph_opt": (p.low, p.high), "ph_tol": (p.tol_min, p.tol_max),
            "salinity_opt": (s.low, s.high), "salinity_tol": (s.tol_min, s.tol_max),
            "oxygen_opt": env["oxygen"],
        }
    return ranges


@dataclass
class Genome:
    genes: dict = field(default_factory=dict)
    metabolism: str = "chemo_anaerobic"
    locomotion: str = "crawling"
    microhabitat: str = "benthic_biofilm"

    @property
    def energy_source(self):
        return source_of(self.metabolism)

    @staticmethod
    def random(ranges, classes):
        metabolism = random.choice(classes)
        g = {k: float(rng.uniform(*r)) for k, r in ranges[metabolism].items()}
        genome = Genome(g, metabolism, random.choice(LOCOMOTION), random.choice(list(MICROHABITATS)))
        genome.constrain(ranges)
        return genome

    def constrain(self, ranges):
        """Keep genes inside the class limits and the body and gait inside the microhabitat."""
        for k, (lo, hi) in ranges[self.metabolism].items():
            self.genes[k] = min(max(self.genes[k], lo), hi)
        habitat = MICROHABITATS[self.microhabitat]
        self.genes["log_size_m"] = min(self.genes["log_size_m"], math.log10(habitat.max_size_m))
        if self.locomotion not in habitat.allowed:
            self.locomotion = "sessile"

    def mutate(self, ranges, classes, rate=0.2, sigma=0.08):
        if rng.random() < 0.03:
            self.metabolism = random.choice(classes)
        if rng.random() < 0.03:
            self.locomotion = random.choice(LOCOMOTION)
        if rng.random() < 0.05:
            self.microhabitat = random.choice(list(MICROHABITATS))
        for k, (lo, hi) in ranges[self.metabolism].items():
            if rng.random() < rate:
                self.genes[k] += float(rng.normal(0, sigma * (hi - lo)))
        self.constrain(ranges)

    @staticmethod
    def crossover(a, b):
        genes = {k: (a.genes[k] if random.random() < 0.5 else b.genes[k]) for k in a.genes}
        return Genome(genes, random.choice([a.metabolism, b.metabolism]),
                      random.choice([a.locomotion, b.locomotion]),
                      random.choice([a.microhabitat, b.microhabitat]))


# ==================================================================== fitness
OXYGEN_TOL = 0.5             # fixed: BacDive has no strain-level oxygen ranges

# Amplitude of the fluctuation a habitat with env_variability = 1.0 imposes
# (temperature in K, pH units, salinity in % NaCl). Scaled by the world's env_variability
# and then by how sheltered the organism's microhabitat is.
VARIABILITY_AMPLITUDE = (14.0, 1.5, 1.0)

# Resource-limited metabolism (Michaelis-Menten uptake vs super-linear maintenance)
UPTAKE_HALF_SAT = 0.5        # energy flux at which uptake is half of what the rate could take
BASAL_RATE_COST = 0.10       # maintenance of a rate-1.0 metabolism in a large body
RATE_COST_EXPONENT = 1.5     # >1: doubling the rate more than doubles upkeep

# Maintenance costs, in the same units as energy income
TOLERANCE_COST = 0.008       # per trait, for the median tolerance of the class
OSMO_COST = 0.10             # compatible solutes / ion pumping at 35% salt
THERMO_COST = 0.03           # protein and membrane stabilisation at THERMO_MAX_K
THERMO_START_K = 318.0       # 45 C: thermophily begins
THERMO_MAX_K = 378.0
DORMANCY_COST = 0.02         # spore coats, repair enzymes, resuscitation machinery
DORMANCY_TIME = 0.45         # share of the active growth season given up at full dormancy

GRAZING_PRESSURE = 0.45      # producer mortality imposed by a fully viable consumer guild
EPISODE_LETHALITY = 0.6      # losses per unit of felt fluctuation without resting stages
DORMANT_BUFFER = 0.4         # share of the fluctuation a full dormancy investment avoids

# Body plan (calibration choices, not measurements)
SIZE_TRANSPORT_COST = 0.30   # x size_norm**4: support and internal transport in large bodies
FLATNESS_COST = 0.04         # x flatness
SHEET_COST = 0.10            # x flatness**3: very thin sheets tear and lose heat
DIFFUSION_SIZE_M = 0.01      # anoxic-world chemotroph colonies are diffusion limited above this
DIFFUSION_COST = 0.05        # x (tenfold steps above DIFFUSION_SIZE_M)**2
MACRO_SIZE_M = 0.05          # larger bodies need both of the next two
MACRO_MIN_OXYGEN = 0.10
MACRO_MIN_PRODUCTIVITY = 0.30

# Senses, light damage, consumer food
EYE_FORAGING_GAIN = 0.30     # extra food found by a motile consumer with full eyes
EYE_COST = 0.02
UV_SURFACE_DOSE = 0.12       # extra UV damage for exposed life on sunlit land
CONSUMER_FOOD_SCALE = 5.0    # per-capita food: consumers are far fewer than producers


@dataclass
class Ecology:
    """What the rest of the ecosystem does to the guild currently being evolved."""
    food_ceiling: float = 0.0        # Lindeman cap: TROPHIC_EFFICIENCY x producer flux
    grazing: float = 0.0             # 0..1 strength of the consumer guild's grazing


def tolerance_factor(value, optimum, tolerance, fluctuation=0.0) -> float:
    """1.0 at the optimum, 0.1 at the edge of the tolerance window.

    The fluctuation term is the average over a varying environment (geometric mean fitness),
    so it lowers the peak of narrow specialists more than that of generalists.
    """
    return 10.0 ** -(((value - optimum) ** 2 + fluctuation ** 2) / tolerance ** 2)


def saturating_uptake(flux: float, rate: float) -> float:
    """Michaelis-Menten uptake: a faster metabolism cannot invent resources that are not there.

    Doubling metabolic_rate roughly doubles intake while flux is plentiful, but buys almost
    nothing once flux << UPTAKE_HALF_SAT x rate - which is what makes energy-poor worlds
    select for low-rate K-strategists.
    """
    return rate * flux / (flux + UPTAKE_HALF_SAT * rate + 1e-12)


def maintenance_cost(gen, env_cls: dict) -> float:
    """Energy spent on wide tolerance windows, osmoadaptation, thermophily and dormancy."""
    g = gen.genes
    # quadratic: twice the class's median tolerance costs four times as much
    width = ((g["thermal_tol_K"] / env_cls["temperature"].tol_median) ** 2
             + (g["ph_tol"] / env_cls["ph"].tol_median) ** 2
             + (g["salinity_tol"] / env_cls["salinity"].tol_median) ** 2)
    heat = min(max((g["thermal_opt_K"] - THERMO_START_K) / (THERMO_MAX_K - THERMO_START_K), 0.0), 1.0)
    return (TOLERANCE_COST * width + OSMO_COST * g["salinity_opt"] / 35.0 + THERMO_COST * heat
            + DORMANCY_COST * g["dormancy_investment"])


def liquid_water_factor(T: float, P_atm: float) -> float:
    """0..1: is liquid water (the solvent this model assumes) possible at all?

    - below the triple-point pressure (~0.006 atm) water cannot be liquid
    - freezing: active metabolism is known down to ~253 K (brines)
    - boiling: Clausius-Clapeyron boiling point, capped at the critical point (647 K);
      above it water is supercritical (e.g. Venus's surface)
    """
    if P_atm < 0.00603:
        return 0.0
    freeze = float(np.clip((T - 248.0) / 10.0, 0.0, 1.0))
    inv = 1.0 / 373.15 - 2.04e-4 * np.log(P_atm)
    t_boil = min(647.0, 1.0 / inv) if inv > 0 else 647.0
    boil = float(np.clip((t_boil - T) / 5.0, 0.0, 1.0))
    return freeze * boil


def water_activity_factor(aw: float) -> float:
    """1.0 down to AW_MIN, then a steep Gaussian drop (~0 by a_w = 0.5)."""
    if aw >= AW_MIN:
        return 1.0
    return float(np.exp(-((AW_MIN - aw) / AW_WIDTH) ** 2))


def medium_factor(gen, size_m: float, env: Environment) -> float:
    """Penalty for locomotion that suits neither the medium nor the microhabitat."""
    habitat = MICROHABITATS[gen.microhabitat]
    fits = gen.locomotion in MEDIA[env.medium] and gen.locomotion in habitat.allowed
    f = 1.0 if fits else MEDIUM_PENALTY
    if env.medium == "atmosphere" and gen.locomotion == "floating":
        sink = max(0.0, np.log10(size_m * env.gravity_g / FLOAT_SIZE_M))   # 0 below ~100 um
        f *= float(np.exp(-3.0 * sink))
    return f


def environment_vetoes(env: Environment) -> list:
    """Environment-level physical limits that no genome - and no dormancy - can overcome.

    Dormancy buffers intermittent stress on a habitable world; it never buffers a permanent
    absence of liquid water, which is why these checks sit outside the GA entirely.
    """
    checks = {"liquid water": liquid_water_factor(env.temperature_K, env.pressure_atm),
              "water activity": water_activity_factor(env.water_activity)}
    return [name for name, v in checks.items() if v < 0.01]


def fitness_terms(gen: Genome, env: Environment, envelopes: dict, eco: Ecology) -> dict:
    """All components of fitness. Multiplicative terms are in [0, 1]; 'energy' is the surplus."""
    g = gen.genes
    habitat = MICROHABITATS[gen.microhabitat]
    size = 10 ** g["log_size_m"]
    size_norm = (g["log_size_m"] + 5.0) / 6.0   # 0.0 (10 um) .. 1.0 (10 m)
    producer = gen.metabolism in PRODUCER_CLASSES

    # --- medium and microhabitat: which locomotion makes sense here ---------
    medium = medium_factor(gen, size, env)

    # --- strict physical limits (multiplicative) ---------------------------
    solvent = liquid_water_factor(env.temperature_K, env.pressure_atm)
    aw = water_activity_factor(env.water_activity)

    # --- niche width against the fluctuation the organism actually feels ----
    swing = env.env_variability * habitat.variability
    # resting cells sit out the extremes, so the active cell meets a narrower range
    dormancy_efficiency = g["dormancy_investment"] ** 0.5       # diminishing returns
    felt = swing * (1.0 - DORMANT_BUFFER * dormancy_efficiency)
    var_T, var_pH, var_salt = (a * felt for a in VARIABILITY_AMPLITUDE)
    thermal_tol = g["thermal_tol_K"] * (1.0 + 0.6 * size_norm)   # bigger bodies: more thermal inertia
    thermal = tolerance_factor(env.temperature_K, g["thermal_opt_K"], thermal_tol, var_T)
    ph = tolerance_factor(env.pH, g["ph_opt"], g["ph_tol"], var_pH)
    salinity = tolerance_factor(env.salinity_pct, g["salinity_opt"], g["salinity_tol"], var_salt)
    oxygen = tolerance_factor(env.oxygen, g["oxygen_opt"], OXYGEN_TOL)
    oxygen *= oxygen_gate(gen.metabolism, env.oxygen)

    over = math.log10(env.pressure_atm + 1e-9) - g["pressure_tol_atm"]
    pressure = 1.0 if over <= 0 else float(np.exp(-3.0 * over))

    # radiation only reaches what is exposed, so shielding only pays where it is needed
    # pigments have diminishing returns, so a small investment already buys real protection
    dose = 0.8 * env.radiation * habitat.radiation
    if env.medium == "land":                     # water and cloud droplets screen UV better
        dose += UV_SURFACE_DOSE * env.light * habitat.light
    radiation = 1.0 - dose * (1.0 - g["radiation_shield"] ** 0.5)

    required = min(1.0, (size * env.gravity_g) ** 0.45 / 1.8)   # square-cube law
    support = {"sessile": 0.6, "crawling": 1.0, "swimming": 0.3, "flying": 1.3,
               "floating": 0.2}[gen.locomotion]
    if env.medium == "ocean":                                    # buoyancy supports the body
        support *= 0.5
    structure = float(np.clip(g["skeleton"] / (required * support + 1e-6), 0.0, 1.0) ** 1.5)

    # --- dormancy against episodic stress ----------------------------------
    # Survival rises with the square root of the investment. Sheltering
    # inside rock or a biofilm has already reduced `swing` above, so it is not counted twice.
    stress_survival = 1.0 - EPISODE_LETHALITY * swing * (1.0 - dormancy_efficiency)
    active_time = 1.0 - DORMANCY_TIME * g["dormancy_investment"]

    # --- grazing feedback on the producer guild ----------------------------
    if producer and eco.grazing > 0:
        defended = 0.5 * g["skeleton"] + 0.5 * (1.0 - habitat.exposure)
        grazing_survival = 1.0 - GRAZING_PRESSURE * eco.grazing * habitat.exposure * (1.0 - defended)
    else:
        grazing_survival = 1.0

    # --- ML biochemical compatibility --------------------------------------
    if producer:
        # Gated producer probability, relative to the best-fitting producer class on this
        # world: how plausible this biochemistry is HERE. The amount of energy available is
        # already carried by `flux` below, so it must not be counted twice - and a world
        # where two metabolisms are equally plausible must not penalise both for it.
        best = max(env.producer_gated.values())
        ml = env.producer_gated.get(gen.metabolism, 0.0) / best if best > 0 else 0.0
    else:
        ml = oxygen_gate(gen.metabolism, env.oxygen)

    # --- energy balance: saturating intake vs super-linear upkeep -----------
    size_benefit = 0.5 + 0.8 * (size_norm ** 0.7)
    if producer:
        if gen.metabolism == "photosynthetic":
            flux = env.light * habitat.light * (0.6 + 0.5 * g["flatness"])
        else:
            flux = (CHEMOSYNTHESIS_YIELD * env.chemical_energy * habitat.chemical
                    * (0.7 + 0.4 * g["flatness"]))
        flux *= size_benefit
    else:
        mobility = {"sessile": 0.3, "floating": 0.5, "crawling": 1.15, "swimming": 1.25,
                    "flying": 1.35}[gen.locomotion]
        # Trophic position grows with body size (small grazer ~1 -> large predator ~2); each
        # step up the chain keeps only TROPHIC_EFFICIENCY of the energy, and the whole guild
        # is capped by what the producers made.
        position = size_norm
        flux = (eco.food_ceiling * CONSUMER_FOOD_SCALE * TROPHIC_EFFICIENCY ** position
                * mobility * size_benefit)
    intake = saturating_uptake(flux, g["metabolic_rate"])

    # eyes find food; they are never an energy source. Only motile consumers > ~1 mm in the
    # light gain anything, everyone else just pays for them.
    motile = gen.locomotion in ("crawling", "swimming", "flying")
    if not producer and motile and env.light * habitat.light > 0.05:
        big_enough = float(np.clip((g["log_size_m"] + 3.0) / 0.5, 0.0, 1.0))  # 0 at 1 mm
        intake *= 1.0 + EYE_FORAGING_GAIN * g["eye_investment"] ** 0.7 * big_enough
    eye_cost = EYE_COST * g["eye_investment"]

    temp_factor = 2.0 ** ((env.temperature_K - g["thermal_opt_K"]) / 10.0)   # Q10 rule
    kleiber = (size ** 0.75) / (size ** 0.75 + 0.05)                         # 0 (tiny) .. 1 (large)
    basal = BASAL_RATE_COST * g["metabolic_rate"] ** RATE_COST_EXPONENT * (0.3 + 0.7 * kleiber)
    locomotion_cost = {"sessile": 0.0, "floating": 0.02, "crawling": 0.12, "swimming": 0.10,
                       "flying": 0.30}[gen.locomotion] * habitat.locomotion
    locomotion_cost *= 0.3 + 0.7 * kleiber       # moving a tiny body is cheap
    if gen.locomotion == "flying":
        locomotion_cost *= env.gravity_g / (env.pressure_atm ** 0.4)
        if env.medium == "atmosphere":      # can never land: continuous powered flight
            locomotion_cost *= 3.0

    # body plan: transport cost grows super-linearly; without oxygen, colonies also starve inside
    size_cost = SIZE_TRANSPORT_COST * size_norm ** 4
    anoxic_chemotroph = (producer and gen.metabolism != "photosynthetic"
                         and env.oxygen < MACRO_MIN_OXYGEN)
    if anoxic_chemotroph and size > DIFFUSION_SIZE_M:
        size_cost += DIFFUSION_COST * math.log10(size / DIFFUSION_SIZE_M) ** 2
    macro = 1.0
    if size > MACRO_SIZE_M and (env.oxygen < MACRO_MIN_OXYGEN
                                or env.primary_productivity < MACRO_MIN_PRODUCTIVITY):
        macro = math.exp(-8.0 * math.log10(size / MACRO_SIZE_M))

    cost = (basal * min(temp_factor, 3.0)
            + size_cost
            + locomotion_cost
            + 0.15 * g["skeleton"]
            + 0.10 * g["radiation_shield"]
            + eye_cost
            + 0.02 * g["pressure_tol_atm"]    # piezolyte / membrane cost
            + FLATNESS_COST * g["flatness"] + SHEET_COST * g["flatness"] ** 3
            + maintenance_cost(gen, envelopes[gen.metabolism]))

    # Dormancy trades growing time for survival: a resting cell neither feeds nor respires,
    # so it keeps a smaller share of the surplus rather than paying the full cost of living.
    budget = intake - cost
    net_energy = budget * active_time

    return {
        "intake": intake,
        "budget": budget,
        "medium/locomotion": medium,
        "liquid water": solvent,
        "water activity": aw,
        "temperature": thermal,
        "pH": ph,
        "salinity": salinity,
        "oxygen": oxygen,
        "pressure": pressure,
        "radiation": radiation,
        "gravity/structure": structure,
        "body size (oxygen/energy supply)": macro,
        "episodic stress": max(0.0, stress_survival),
        "grazing": max(0.0, grazing_survival),
        "ML biochemistry": ml,
        "energy": net_energy,
    }


SEARCH_FLOOR = 1e-9      # see score_genome(): keeps the GA from searching a flat zero landscape


def score_genome(gen: Genome, env: Environment, envelopes: dict, eco: Ecology) -> tuple:
    """Return (fitness, selection score).

    Fitness is the biological quantity: an organism that cannot balance its energy budget
    has a fitness of exactly zero. That makes the landscape flat wherever nothing can yet
    pay its way, so the GA would drift at random instead of climbing towards the budget.
    The selection score adds a vanishing gradient below the break-even line - always far
    smaller than any real fitness, so it can never make a dead organism outrank a live one.
    """
    terms = fitness_terms(gen, env, envelopes, eco)
    net = terms.pop("energy")
    budget = terms.pop("budget")      # before dormancy: the floor must not reward resting
    terms.pop("intake")
    multiplier = 1.0
    for v in terms.values():
        multiplier *= v
    if net > 0:
        value = float(net * multiplier)
        return value, value
    return 0.0, float(SEARCH_FLOOR * multiplier * math.exp(max(budget, -50.0)))


def fitness(gen: Genome, env: Environment, envelopes: dict, eco: Ecology) -> float:
    return score_genome(gen, env, envelopes, eco)[0]


def biomass_flux(gen: Genome, env: Environment, envelopes: dict, eco: Ecology) -> float:
    """Community primary production: what the gated energy supports, as realised by Guild 1.

    production = primary_productivity x the producer's access to that energy from its
    microhabitat x its active time x survival. This, not the net per-capita surplus, is
    what Guild 2 can claim a Lindeman share of.
    """
    terms = fitness_terms(gen, env, envelopes, eco)
    if terms.pop("energy") <= 0:
        return 0.0
    terms.pop("budget")
    terms.pop("intake")
    terms.pop("ML biochemistry")       # already inside the gated primary_productivity
    habitat = MICROHABITATS[gen.microhabitat]
    access = habitat.light if gen.metabolism == "photosynthetic" else habitat.chemical
    production = (env.primary_productivity * access
                  * (1.0 - DORMANCY_TIME * gen.genes["dormancy_investment"]))
    for v in terms.values():
        production *= v
    return float(max(0.0, production))


def limiting_factor(gen: Genome, env: Environment, envelopes: dict, eco: Ecology) -> str:
    """Name of the term that kills fitness the most (for the 'no life' message)."""
    t = fitness_terms(gen, env, envelopes, eco)
    t.pop("intake")
    t.pop("budget")
    if t["energy"] <= 0:
        if gen.metabolism in CONSUMER_CLASSES:
            return "negative energy balance (producers supply too little food)"
        return "negative energy balance"
    t.pop("energy")
    return min(t, key=t.get)


# =================================================================== evolution
def evolve(env, envelopes, classes, eco, pop_size=300, generations=250, elite=5,
           restarts=3, base_seed=42):
    """Run the GA several times from different seeds and keep the best genome of one guild."""
    ranges = class_gene_ranges(envelopes)
    best = None
    for r in range(restarts):
        seed_all(base_seed + 1000 * r)
        pop = [Genome.random(ranges, classes) for _ in range(pop_size)]
        for _ in range(generations):
            # selection runs on the search score; the reported value is always the fitness
            scored = sorted(((score_genome(p, env, envelopes, eco)[1], p) for p in pop),
                            key=lambda x: -x[0])
            new_pop = [p for _, p in scored[:elite]]
            while len(new_pop) < pop_size:
                a = max(random.sample(scored, 4), key=lambda x: x[0])[1]
                b = max(random.sample(scored, 4), key=lambda x: x[0])[1]
                child = Genome.crossover(a, b)
                child.mutate(ranges, classes)
                new_pop.append(child)
            pop = new_pop
        final = sorted(((fitness(p, env, envelopes, eco), p) for p in pop), key=lambda x: -x[0])
        if best is None or final[0][0] > best[0]:
            best = final[0]
    return best   # (fitness, genome)


def evolve_ecosystem(env, envelopes, rounds=2, **kwargs) -> dict:
    """Co-evolve the two guilds: producers -> consumers -> producers under grazing -> consumers.

    Guild 1's realised fitness is its biomass flux. Guild 2 is strictly Lindeman-capped at
    TROPHIC_EFFICIENCY x that flux, and once Guild 2 is viable it grazes Guild 1 back.
    """
    grazing = 0.0
    producer = consumer = None
    consumer_fit = 0.0
    for _ in range(rounds):
        producer_eco = Ecology(grazing=grazing)
        producer_fit, producer = evolve(env, envelopes, PRODUCER_CLASSES, producer_eco, **kwargs)
        flux = biomass_flux(producer, env, envelopes, producer_eco)
        if flux < MIN_PRODUCER_FLUX:
            consumer, consumer_fit = None, 0.0
            break
        eco = Ecology(food_ceiling=TROPHIC_EFFICIENCY * flux)
        consumer_fit, consumer = evolve(env, envelopes, CONSUMER_CLASSES, eco, **kwargs)
        grazing = min(1.0, consumer_fit / MIN_VIABLE_FITNESS) if consumer_fit > 0 else 0.0

    producer_eco = Ecology(grazing=grazing)
    consumer_eco = Ecology(food_ceiling=TROPHIC_EFFICIENCY * flux)
    return {
        "flux": flux,
        "producer": {"genome": producer, "fitness": producer_fit,
                     "viable": producer_fit >= MIN_VIABLE_FITNESS,
                     "limiting": limiting_factor(producer, env, envelopes, producer_eco)},
        "consumer": {"genome": consumer, "fitness": consumer_fit if consumer else 0.0,
                     "viable": bool(consumer) and consumer_fit >= MIN_VIABLE_FITNESS,
                     "limiting": (limiting_factor(consumer, env, envelopes, consumer_eco) if consumer
                                  else "producer flux below the trophic minimum")},
        "grazing": grazing,
    }


# ================================================================== phenotype
def describe(gen: Genome) -> str:
    g = gen.genes
    size = 10 ** g["log_size_m"]
    size_txt = (f"{size*1e6:.0f} um" if size < 1e-3 else
                f"{size*1e3:.1f} mm" if size < 1e-2 else
                f"{size*100:.1f} cm" if size < 1 else f"{size:.1f} m")
    body = ("flattened, sheet-like" if g["flatness"] > 0.66 else
            "compact, rounded" if g["flatness"] < 0.33 else "moderately elongated")
    support = ("rigid, heavily reinforced" if g["skeleton"] > 0.66 else
               "semi-rigid" if g["skeleton"] > 0.33 else "soft, flexible")
    eyes = ("large light-sensing eyes" if g["eye_investment"] > 0.6 else
            "simple light spots" if g["eye_investment"] > 0.25 else "no eyes (chemical/pressure senses)")
    shield = ("dense radiation-shielding pigments/coating" if g["radiation_shield"] > 0.6
              else "protective screening pigments" if g["radiation_shield"] >= 0.05
              else "little radiation protection")
    rest = ("dedicated sporulation/dormancy stage" if g["dormancy_investment"] > 0.30 else
            "facultative resting cysts/spores" if g["dormancy_investment"] >= 0.08 else
            "no resting stage")
    diet = {"photo": "photosynthetic", "chemo": "chemosynthetic",
            "heterotroph": "consumer/decomposer"}[gen.energy_source]
    return (f"{size_txt}, {body} body, {support} structure; {diet} ({gen.metabolism}), "
            f"{gen.locomotion} in {gen.microhabitat}; {eyes}; {shield}; {rest}; "
            f"metabolic rate {g['metabolic_rate']:.2f}, dormancy {g['dormancy_investment']:.2f}; "
            f"thermal optimum {g['thermal_opt_K']:.0f} K (+/-{g['thermal_tol_K']:.0f}), "
            f"pH optimum {g['ph_opt']:.1f} (+/-{g['ph_tol']:.1f}), "
            f"salinity optimum {g['salinity_opt']:.1f}% (+/-{g['salinity_tol']:.1f}), "
            f"pressure tolerance ~{10**g['pressure_tol_atm']:.0f} atm.")


# ==================================================================== figures
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues_v2_1", ["#ffffff", "#9cc6f5", "#257de0", "#0d3f7d"])
FEATURE_LABELS = {"temperature_K": "Temperature", "pH": "pH", "oxygen": "Oxygen",
                  "salinity_pct": "Salinity"}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
})


def save_figure(fig, path: Path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_heatmap(ax, values: np.ndarray, texts, xlabels, ylabels):
    """Heatmap of values in [0, 1] with a text label in every cell."""
    ax.imshow(values, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            ax.text(j, i, texts[i][j], ha="center", va="center", color="white" if v > 0.5 else INK)
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=30, ha="right", color=INK)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.set_xticks(np.arange(-0.5, len(xlabels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ylabels)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)


def plot_confusion(matrix: pd.DataFrame, title: str, path: Path):
    share = matrix.div(matrix.sum(axis=1), axis=0).to_numpy()
    texts = [[f"{n}\n{p:.0%}" for n, p in zip(*rows)] for rows in zip(matrix.to_numpy(), share)]
    fig, ax = plt.subplots(figsize=(1.3 * len(matrix) + 2.6, 1.0 * len(matrix) + 2.0))
    draw_heatmap(ax, share, texts, matrix.columns, matrix.index)
    ax.set(xlabel="Predicted metabolism", ylabel="True metabolism")
    ax.set_title(title)
    save_figure(fig, path)


def plot_diagnostics(importances: pd.Series, ablation: pd.DataFrame, path: Path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 3.6), layout="constrained")
    for ax, names, values, errors, title, xlabel in (
        (left, [FEATURE_LABELS[f] for f in importances.index], importances.to_numpy(), None,
         "Feature importance, 6-class model", "Mean decrease in impurity"),
        (right, [n.replace(" (", "\n(") for n in ablation.index], ablation["mean"].to_numpy(),
         ablation["sd"].to_numpy(), "Source-bias ablation", "Macro-F1 (mean +/- SD over folds)"),
    ):
        ax.barh(names, values, xerr=errors, height=0.55, color=BLUE,
                error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
        ends = values if errors is None else values + errors
        for i, (value, end) in enumerate(zip(values, ends)):
            ax.text(end + 0.015 * ends.max(), i, f"{value:.3f}", va="center")
        ax.set_xlim(0, ends.max() * 1.15)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.tick_params(length=0)
    save_figure(fig, path)


def plot_producer_probabilities(envs: list, path: Path):
    """Raw 4-class producer probabilities next to the physically gated ones."""
    names = [e.name for e in envs]
    gated = np.array([[e.producer_gated[c] for c in PRODUCER_CLASSES] for e in envs])
    labels = [SHORT_NAMES[c] for c in PRODUCER_CLASSES]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(envs) + 2.2))
    draw_heatmap(ax, gated, [[f"{v:.0%}" for v in row] for row in gated], labels, names)
    ax.set_title("Primary producer probability after physical energy gating\n"
                 "(4-class model x available light / redox energy / oxygen compatibility)")
    save_figure(fig, path)


def plot_ecosystems(results: list, path: Path):
    """Guild 1 vs Guild 2 fitness per world, with the evolved strategy labelled."""
    shown = [r for r in results if r["ecosystem"] is not None]
    if not shown:
        return
    names = [r["env"].name for r in shown]
    guilds = (("producer", "Guild 1: primary producers", BLUE),
              ("consumer", "Guild 2: consumers/decomposers", ORANGE))
    y = np.arange(len(shown))
    fig, ax = plt.subplots(figsize=(11, 0.95 * len(shown) + 2.4))
    for offset, (key, label, color) in zip((-0.19, 0.19), guilds):
        values = [r["ecosystem"][key]["fitness"] for r in shown]
        ax.barh(y + offset, values, height=0.34, color=color, label=label)
        for i, (value, r) in enumerate(zip(values, shown)):
            guild = r["ecosystem"][key]
            if guild["genome"] is None or guild["fitness"] <= 0:
                text = "no organism balanced its energy budget"
            else:
                g = guild["genome"]
                text = (f"{SHORT_NAMES[g.metabolism]}, {g.microhabitat}, "
                        f"rate {g.genes['metabolic_rate']:.2f}, "
                        f"dormancy {g.genes['dormancy_investment']:.2f}")
                if not guild["viable"]:
                    text += "  (not viable)"
            ax.text(value + 0.012, i + offset, text, va="center", fontsize=8, color=INK)
    ax.axvline(MIN_VIABLE_FITNESS, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(MIN_VIABLE_FITNESS, -0.75, " viability threshold", fontsize=8, color=MUTED)
    ax.set_yticks(y, names)
    ax.set_ylim(len(shown) - 0.5, -0.9)
    ax.set_xlim(0, max(0.2, max(r["ecosystem"][k]["fitness"] for r in shown
                                for k in ("producer", "consumer")) * 2.1))
    ax.set_xlabel("Evolved fitness")
    ax.set_title("Evolved two-guild ecosystems per world")
    ax.tick_params(length=0)
    ax.legend(loc="lower right", frameon=False)
    save_figure(fig, path)


def plot_niches(results: list, envelopes: dict, path: Path):
    """Evolved optimum and tolerance next to each world's conditions and the class envelope."""
    rows = [(r["env"], guild, r["ecosystem"][guild]["genome"])
            for r in results if r["ecosystem"] is not None
            for guild in ("producer", "consumer") if r["ecosystem"][guild]["genome"] is not None]
    if not rows:
        return
    panels = (("temperature", "thermal_opt_K", "thermal_tol_K", "temperature_K", "Temperature (K)"),
              ("ph", "ph_opt", "ph_tol", "pH", "pH"),
              ("salinity", "salinity_opt", "salinity_tol", "salinity_pct", "Salinity (% NaCl eq.)"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 1.8 + 0.55 * len(rows)), sharey=True)
    for ax, (trait, opt, tol, env_key, label) in zip(axes, panels):
        for i, (env, _, genome) in enumerate(rows):
            limits = envelopes[genome.metabolism][trait]
            ax.plot([limits.low, limits.high], [i, i], color=GRID, linewidth=11,
                    solid_capstyle="butt")
            ax.errorbar(genome.genes[opt], i, xerr=genome.genes[tol], fmt="o", color=BLUE,
                        markersize=10, elinewidth=2, capsize=4)
            ax.plot(getattr(env, env_key), i, marker="D", linestyle="none", markersize=6,
                    color=ORANGE, markeredgecolor="white", zorder=5)
        ax.set_title(label)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(rows)),
                       [f"{env.name}\n{guild}: {genome.metabolism}" for env, guild, genome in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    axes[2].set_xlim(left=-1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GRID),
               Line2D([], [], marker="D", color=ORANGE, linestyle="none", markeredgecolor="white"),
               Line2D([], [], marker="o", color=BLUE, markersize=10)]
    fig.legend(handles, ["Class envelope (2nd-98th pct.)", "Conditions on the world",
                         "Evolved optimum +/- tolerance"],
               loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.55 / fig.get_figheight(), 1, 1))
    save_figure(fig, path)


# ==================================================================== summary
GUILD_LABELS = {"producer": "Guild 1 producer", "consumer": "Guild 2 consumer"}


def summarise(results: list) -> pd.DataFrame:
    """One row per world and guild: ML prediction next to the evolved organism's traits."""
    rows = []
    for r in results:
        env = r["env"]
        base = {"planet": env.name, "ml_metabolism_6class": r["top_label"],
                "ml_probability_6class": r["top_prob"],
                "top_gated_producer": max(env.producer_gated, key=env.producer_gated.get),
                "primary_productivity": env.primary_productivity,
                "env_variability": env.env_variability,
                "producer_biomass_flux": r["ecosystem"]["flux"] if r["ecosystem"] else 0.0,
                "consumer_food_ceiling": (TROPHIC_EFFICIENCY * r["ecosystem"]["flux"]
                                          if r["ecosystem"] else 0.0),
                "grazing_pressure": r["ecosystem"]["grazing"] if r["ecosystem"] else 0.0}
        for guild in ("producer", "consumer"):
            row = dict(base, guild=GUILD_LABELS[guild])
            if r["ecosystem"] is None:
                row.update(viable=False, fitness=0.0, limiting_factor=r["limiting"])
            else:
                g = r["ecosystem"][guild]
                row.update(viable=g["viable"], fitness=g["fitness"],
                           limiting_factor="" if g["viable"] else g["limiting"])
                if g["genome"] is not None:
                    row.update(metabolism=g["genome"].metabolism, locomotion=g["genome"].locomotion,
                               microhabitat=g["genome"].microhabitat,
                               size_m=10 ** g["genome"].genes["log_size_m"], **g["genome"].genes)
            rows.append(row)
    return pd.DataFrame(rows).drop(columns="log_size_m", errors="ignore")


def print_ecosystems(results: list):
    print("\n=== ECOSYSTEM SUMMARY: Guild 1 (producers) and Guild 2 (consumers) ===")
    header = (f"{'World':<28} {'Guild':<18} {'Metabolism':<16} {'Microhabitat':<22} "
              f"{'Rate':>5} {'Dorm':>5} {'Fitness':>8}  Limiting factor")
    print(header)
    print("-" * len(header))
    for r in results:
        for guild in ("producer", "consumer"):
            line = f"{r['env'].name:<28} {GUILD_LABELS[guild]:<18} "
            if r["ecosystem"] is None:
                print(line + f"{'-':<16} {'-':<22} {'-':>5} {'-':>5} {0.0:>8.3f}  {r['limiting']}")
                continue
            g = r["ecosystem"][guild]
            if g["genome"] is None:
                print(line + f"{'-':<16} {'-':<22} {'-':>5} {'-':>5} {0.0:>8.3f}  {g['limiting']}")
                continue
            if g["fitness"] <= 0:
                # nothing in the population balanced its energy budget, so the best genome
                # is whatever the search floor happened to favour: do not report its traits
                print(line + f"{'-':<16} {'-':<22} {'-':>5} {'-':>5} {0.0:>8.3f}  {g['limiting']}")
                continue
            genes = g["genome"].genes
            note = "" if g["viable"] else g["limiting"]
            print(line + f"{SHORT_NAMES[g['genome'].metabolism]:<16} {g['genome'].microhabitat:<22} "
                  f"{genes['metabolic_rate']:>5.2f} {genes['dormancy_investment']:>5.2f} "
                  f"{g['fitness']:>8.3f}  {note}")


# ======================================================================= main
def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--extremophiles", default=str(here / "extremophiles_v2.csv"))
    ap.add_argument("--planets", default=str(here / "planets_v2_1.csv"))
    ap.add_argument("--outdir", default=str(here / "results_v2_1"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--generations", type=int, default=250)
    ap.add_argument("--pop", type=int, default=300)
    ap.add_argument("--restarts", type=int, default=3)
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    extremo_df = pd.read_csv(args.extremophiles)
    planets_df = pd.read_csv(args.planets)
    producers_df = extremo_df[extremo_df[TARGET].isin(PRODUCER_CLASSES)].reset_index(drop=True)

    # --- stage 1: the full 6-class model, kept for diagnostics only ---------
    full_model = train_model(extremo_df)
    full_scores, full_matrix = evaluate(extremo_df, "ML STAGE 1 (diagnostic): 6-class model")
    importances, ablation = report_extras(extremo_df, full_model)

    # --- stage 2: the balanced 4-class primary producer model ---------------
    print()
    producer_model = train_model(producers_df)
    producer_scores, producer_matrix = evaluate(
        producers_df, "ML STAGE 2 (used by the GA): 4-class primary producer model")
    print(f"\nTwo-stage comparison (stratified {CV_FOLDS}-fold CV):")
    print(f"  {'Model':<34} {'Accuracy':>16} {'Macro-F1':>16}")
    for name, scores in (("6-class, all 732 strains", full_scores),
                         (f"4-class producers, {len(producers_df)} strains", producer_scores)):
        print(f"  {name:<34} {scores['Accuracy'].mean():>9.3f} +/-{scores['Accuracy'].std():<5.3f} "
              f"{scores['Macro-F1'].mean():>9.3f} +/-{scores['Macro-F1'].std():<5.3f}")

    full_probs = predict_planets(full_model, planets_df)
    producer_probs = predict_planets(producer_model, planets_df)
    envelopes = derive_envelopes(extremo_df)
    report_envelopes(envelopes)
    print()
    envs = build_environments(planets_df, producer_probs)

    print("\n=== GATED PRODUCER PROBABILITIES PER WORLD ===")
    print("raw = 4-class model; gated = after multiplying by the physical energy that exists")
    for i, env in enumerate(envs):
        raw = ", ".join(f"{SHORT_NAMES[c]} {producer_probs.loc[i, c]:.0%}" for c in PRODUCER_CLASSES)
        gated = ", ".join(f"{SHORT_NAMES[c]} {env.producer_gated[c]:.0%}" for c in PRODUCER_CLASSES)
        print(f"\n  {env.name}  (light {env.light:g}, chem. energy {env.chemical_energy:g}, "
              f"O2 {env.oxygen:g})")
        print(f"    raw   : {raw}")
        print(f"    gated : {gated}")
        print(f"    primary productivity = {env.primary_productivity:.3f}")

    print("\n=== ASTROBIOLOGY v2.1: two-guild ecosystems ===")
    results = []
    for i, env in enumerate(envs):
        probs = full_probs.iloc[i]
        ood = out_of_distribution(extremo_df, planets_df.iloc[i])
        print(f"\n--- {env.name}  (T={env.temperature_K:.0f} K, pH={env.pH:.1f}, "
              f"P={env.pressure_atm:g} atm, O2={env.oxygen:g}, salinity={env.salinity_pct:g}%, "
              f"g={env.gravity_g:g}, medium={env.medium}, a_w={env.water_activity:g}, "
              f"variability={env.env_variability:g}) ---")
        print(f"  ML 6-class    : {probs.idxmax()} ({probs.max() * 100:.1f}% confidence; diagnostic only)")
        print(f"  Producer base : primary productivity {env.primary_productivity:.3f}, "
              f"led by {SHORT_NAMES[max(env.producer_gated, key=env.producer_gated.get)]}")
        if ood:
            print(f"  [!] outside training data range ({', '.join(ood)}): ML output is an extrapolation")

        result = {"env": env, "top_label": probs.idxmax(), "top_prob": probs.max(),
                  "ecosystem": None, "limiting": ""}
        results.append(result)

        # Environment-level physical veto: dormancy cannot buffer this, so skip the GA
        vetoes = environment_vetoes(env)
        if vetoes:
            result["limiting"] = ", ".join(vetoes)
            label = "factor" if len(vetoes) == 1 else "factors"
            print(f"  Ecosystem     : No viable life evolved (limiting {label}: {result['limiting']})")
            continue

        ecosystem = evolve_ecosystem(env, envelopes, pop_size=args.pop,
                                     generations=args.generations, restarts=args.restarts,
                                     base_seed=args.seed)
        result["ecosystem"] = ecosystem
        for guild in ("producer", "consumer"):
            g = ecosystem[guild]
            name = GUILD_LABELS[guild]
            if g["genome"] is None:
                print(f"  {name:<18}: none ({g['limiting']})")
            elif g["viable"]:
                print(f"  {name:<18}: fitness {g['fitness']:.3f}")
                print(f"  {'':<18}  {describe(g['genome'])}")
            else:
                print(f"  {name:<18}: not viable (best fitness {g['fitness']:.4f}; "
                      f"limiting factor: {g['limiting']})")
        print(f"  Trophic base      : realised production {ecosystem['flux']:.3f} "
              f"-> consumer ceiling {TROPHIC_EFFICIENCY * ecosystem['flux']:.4f} "
              f"({TROPHIC_EFFICIENCY:.0%} Lindeman transfer)")
        if ecosystem["grazing"] > 0:
            print(f"  Grazing feedback  : consumers impose {ecosystem['grazing']:.0%} "
                  f"of full grazing pressure on the producers")

    print_ecosystems(results)

    plot_confusion(full_matrix, "Confusion matrix, 6-class diagnostic model\n"
                                "(rows, % of each true class)",
                   outdir / "confusion_matrix_v2_1.png")
    plot_confusion(producer_matrix, "Confusion matrix, 4-class primary producer model\n"
                                    "(rows, % of each true class)",
                   outdir / "confusion_matrix_producers_v2_1.png")
    plot_diagnostics(importances, ablation, outdir / "model_diagnostics_v2_1.png")
    plot_producer_probabilities(envs, outdir / "planet_producer_probabilities_v2_1.png")
    plot_ecosystems(results, outdir / "ecosystem_guilds_v2_1.png")
    plot_niches(results, envelopes, outdir / "evolved_niches_v2_1.png")

    predictions = full_probs.copy()
    predictions.insert(0, "planet", planets_df["name"])
    for c in PRODUCER_CLASSES:
        predictions[f"producer_raw_{c}"] = producer_probs[c]
        predictions[f"producer_gated_{c}"] = [e.producer_gated[c] for e in envs]
    predictions["primary_productivity"] = [e.primary_productivity for e in envs]
    predictions.to_csv(outdir / "planet_predictions_v2_1.csv", index=False, float_format="%.4g")
    summarise(results).to_csv(outdir / "evolved_ecosystems_v2_1.csv", index=False,
                              float_format="%.4g")
    print(f"\nFigures and tables saved in: {outdir}")


if __name__ == "__main__":
    main()

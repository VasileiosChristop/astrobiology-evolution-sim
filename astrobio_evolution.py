"""
Astrobiology pipeline: Machine Learning + Evolutionary Simulation

  1. A RandomForest is trained on extremophiles.csv to predict metabolism from
     (temperature, pH, pressure, oxygen).
  2. For every planet in planets.csv it produces class probabilities.
  3. Those probabilities become a "biochemical viability" multiplier inside the
     fitness function of a genetic algorithm that evolves organisms for that planet.
  4. Strict physical limits (liquid water, thermal window, pH, pressure, radiation)
     stay in fitness(): the Random Forest ALWAYS outputs a class, even for Venus's
     surface, so it cannot be trusted to say "nothing can live here".
  5. Heterotrophs are limited by the producer base: primary productivity =
     light x P(photo) + CHEMOSYNTHESIS_YIELD x chemical_energy x P(chemo), passed up the food
     chain with TROPHIC_EFFICIENCY per step, and larger bodies sit higher in the chain.

Usage:
    python astrobio_evolution.py [--extremophiles PATH] [--planets PATH]
                                 [--seed N] [--generations N] [--pop N]

planets.csv columns:
    name, temperature_K, pH, pressure_atm, oxygen, gravity_g,
    medium          (land | ocean | atmosphere)  -> which locomotion modes make sense
    water_activity  (0..1)                       -> terrestrial life fails below ~0.58
Optional columns  light, chemical_energy, radiation  (all 0..1). Missing values fall back
to PLANET_DEFAULTS, then to GENERIC_DEFAULTS.
"""
import argparse
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

FEATURES = ["temperature_K", "pH", "pressure_atm", "oxygen"]
TARGET = "metabolism"

# A result below this is treated as "no viable life" (see calibration notes in README/chat).
MIN_VIABLE_FITNESS = 0.05

# Trophic ecology: heterotrophs live off what producers make (the planet's primary productivity).
TROPHIC_EFFICIENCY = 0.125     # share of energy passed up one trophic step (typically 0.10-0.15)
HETERO_SUPPLY_REF = 0.004      # food supply (productivity * TE**position) that fully feeds a heterotroph
CHEMOSYNTHESIS_YIELD = 0.25    # energy flux of redox chemistry relative to sunlight (chemosynthetic
                               # ecosystems are far less productive than photosynthetic ones)

rng = np.random.default_rng(42)


def seed_all(seed: int):
    """Re-seed both random generators (so each planet's run is reproducible)."""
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


def train_model(extremo_df: pd.DataFrame) -> RandomForestClassifier:
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(extremo_df[FEATURES], extremo_df[TARGET])
    return model


def report_cross_validation(extremo_df: pd.DataFrame, folds: int = 5):
    """Print stratified k-fold accuracy next to the majority-class baseline."""
    counts = extremo_df[TARGET].value_counts()
    k = int(min(folds, counts.min()))          # a class cannot be split into more folds than members
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    scores = cross_val_score(RandomForestClassifier(n_estimators=200, random_state=42),
                             extremo_df[FEATURES], extremo_df[TARGET], cv=cv, scoring="accuracy")
    baseline = counts.max() / len(extremo_df)
    print(f"ML check: {k}-fold CV accuracy = {scores.mean() * 100:.1f}% (+/- {scores.std() * 100:.1f}%)  "
          f"| majority-class baseline = {baseline * 100:.1f}%  "
          f"| {len(extremo_df)} species, {len(counts)} classes")


def predict_planets(model, planets_df: pd.DataFrame) -> pd.DataFrame:
    """Rows = planets, columns = metabolism classes, values = probabilities."""
    proba = model.predict_proba(planets_df[FEATURES])
    return pd.DataFrame(proba, columns=model.classes_, index=planets_df.index)


def source_viability(probs: pd.Series) -> dict:
    """Sum class probabilities per genome energy source -> viability multiplier in [0, 1]."""
    out = {"photo": 0.0, "chemo": 0.0, "heterotroph": 0.0}
    for label, p in probs.items():
        src = source_of(label)
        if src is None:
            print(f"  [warning] metabolism class '{label}' has no energy-source mapping; ignored")
            continue
        out[src] += float(p)
    return out


def out_of_distribution(extremo_df: pd.DataFrame, row: pd.Series) -> list:
    """Features of a planet that fall outside the range seen in the training data."""
    flags = []
    for f in FEATURES:
        if not (extremo_df[f].min() <= row[f] <= extremo_df[f].max()):
            flags.append(f)
    return flags


# ================================================================ environment
@dataclass
class Environment:
    name: str
    temperature_K: float
    pH: float
    pressure_atm: float
    oxygen: float             # 0 .. 1 (relative to Earth)
    gravity_g: float
    light: float              # 0 (dark) .. 1 (Earth surface daylight)
    chemical_energy: float    # 0 .. 1 (H2, H2S, CH4, Fe2+ ... available redox energy)
    radiation: float          # 0 .. 1 (1 = very damaging)
    medium: str = "land"            # land | ocean | atmosphere
    water_activity: float = 1.0     # a_w, 0..1
    viability: dict = field(default_factory=dict)   # ML: {"photo": p, "chemo": p, "heterotroph": p}
    primary_productivity: float = 0.0   # light * P(photo) + chemical_energy * P(chemo)


# Rough, hand-chosen estimates for the bodies in planets.csv (override via CSV columns).
# light: fraction of Earth-surface daylight reaching the habitable layer
# chemical_energy: availability of redox energy sources
# radiation: DNA-damaging flux (no magnetosphere / thin atmosphere / flares = high)
PLANET_DEFAULTS = {
    "Earth_Surface":      dict(light=1.00,  chemical_energy=0.20, radiation=0.10),
    "Earth_Ocean":        dict(light=0.80,  chemical_energy=0.20, radiation=0.05),
    "Venus_Clouds_55km":  dict(light=0.60,  chemical_energy=0.30, radiation=0.40),
    "Venus_Surface":      dict(light=0.02,  chemical_energy=0.50, radiation=0.05),
    "Mars_Surface":       dict(light=0.43,  chemical_energy=0.10, radiation=0.80),
    "Enceladus_Ocean":    dict(light=0.00,  chemical_energy=0.60, radiation=0.20),
    "Europa_Ocean":       dict(light=0.00,  chemical_energy=0.50, radiation=0.20),
    "Titan_Surface":      dict(light=0.001, chemical_energy=0.40, radiation=0.10),
    "TRAPPIST-1e":        dict(light=0.40,  chemical_energy=0.20, radiation=0.70),
}
GENERIC_DEFAULTS = dict(light=0.5, chemical_energy=0.3, radiation=0.3)


def build_environments(planets_df: pd.DataFrame, probs_df: pd.DataFrame) -> list:
    envs = []
    for i, row in planets_df.iterrows():
        defaults = PLANET_DEFAULTS.get(row["name"])
        if defaults is None:
            print(f"  [note] no defaults for '{row['name']}': using generic light/chemistry/radiation "
                  f"(add light, chemical_energy, radiation columns to planets.csv)")
            defaults = GENERIC_DEFAULTS
        extra = {}
        for key in ("light", "chemical_energy", "radiation"):
            val = row[key] if key in planets_df.columns else np.nan
            extra[key] = float(val) if pd.notna(val) else defaults[key]
        medium = str(row["medium"]).strip().lower() if "medium" in planets_df.columns else "land"
        if medium not in MEDIA:
            raise ValueError(f"{row['name']}: medium must be one of {sorted(MEDIA)}, got '{medium}'")
        if "water_activity" in planets_df.columns:
            aw = float(row["water_activity"])
        else:
            aw = 0.98
            print(f"  [note] no water_activity column: assuming {aw} for '{row['name']}'")
        viab = source_viability(probs_df.loc[i])
        # Producers: light is only usable if photosynthesis is biochemically plausible here,
        # redox energy only if chemosynthesis is (both weighted by the ML class probabilities).
        productivity = (extra["light"] * viab["photo"]
                        + CHEMOSYNTHESIS_YIELD * extra["chemical_energy"] * viab["chemo"])
        envs.append(Environment(
            name=row["name"], temperature_K=float(row["temperature_K"]), pH=float(row["pH"]),
            pressure_atm=float(row["pressure_atm"]), oxygen=float(row["oxygen"]),
            gravity_g=float(row["gravity_g"]), medium=medium, water_activity=aw,
            viability=viab, primary_productivity=productivity, **extra))
    return envs


# ==================================================================== genome
ENERGY_SOURCES = ["photo", "chemo", "heterotroph"]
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

GENE_RANGES = {
    "log_size_m": (-5.0, 1.0),        # 10 micrometres .. 10 metres
    "thermal_opt_K": (230, 400),      # upper bound ~ record for known life (~395 K)
    "pressure_tol_atm": (0.0, 3.0),   # log10 of tolerated pressure
    "ph_opt": (0.0, 14.0),
    "ph_width": (0.5, 4.0),           # tolerance around the pH optimum
    "skeleton": (0.0, 1.0),
    "metabolic_rate": (0.1, 2.0),
    "eye_investment": (0.0, 1.0),
    "flatness": (0.0, 1.0),
    "radiation_shield": (0.0, 1.0),
}


@dataclass
class Genome:
    genes: dict = field(default_factory=dict)
    energy_source: str = "chemo"
    locomotion: str = "crawling"

    @staticmethod
    def random():
        g = {k: float(rng.uniform(*r)) for k, r in GENE_RANGES.items()}
        return Genome(g, random.choice(ENERGY_SOURCES), random.choice(LOCOMOTION))

    def mutate(self, rate=0.2, sigma=0.08):
        for k, (lo, hi) in GENE_RANGES.items():
            if rng.random() < rate:
                self.genes[k] = float(np.clip(self.genes[k] + rng.normal(0, sigma * (hi - lo)), lo, hi))
        if rng.random() < 0.03:
            self.energy_source = random.choice(ENERGY_SOURCES)
        if rng.random() < 0.03:
            self.locomotion = random.choice(LOCOMOTION)

    @staticmethod
    def crossover(a, b):
        genes = {k: (a.genes[k] if random.random() < 0.5 else b.genes[k]) for k in GENE_RANGES}
        return Genome(genes, random.choice([a.energy_source, b.energy_source]),
                      random.choice([a.locomotion, b.locomotion]))


# ==================================================================== fitness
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


def medium_factor(locomotion: str, size_m: float, env: Environment) -> float:
    """Heavy penalty for locomotion that does not suit the medium; gravity limit on aerial floaters."""
    f = 1.0 if locomotion in MEDIA[env.medium] else MEDIUM_PENALTY
    if env.medium == "atmosphere" and locomotion == "floating":
        sink = max(0.0, np.log10(size_m * env.gravity_g / FLOAT_SIZE_M))   # 0 below ~100 um
        f *= float(np.exp(-3.0 * sink))
    return f


def environment_vetoes(env: Environment) -> list:
    """Environment-level physical limits that no genome can overcome (factor < 1%)."""
    checks = {"liquid water": liquid_water_factor(env.temperature_K, env.pressure_atm),
              "water activity": water_activity_factor(env.water_activity)}
    return [name for name, v in checks.items() if v < 0.01]


def fitness_terms(gen: Genome, env: Environment) -> dict:
    """All components of fitness. Multiplicative terms are in [0, 1]; 'energy' is the surplus."""
    g = gen.genes
    size = 10 ** g["log_size_m"]
    size_norm = (g["log_size_m"] + 5.0) / 6.0   # 0.0 (10 um) .. 1.0 (10 m)

    # --- medium: which locomotion fits land / ocean / atmosphere --------------
    medium = medium_factor(gen.locomotion, size, env)

    # --- strict physical limits (multiplicative) ---------------------------
    solvent = liquid_water_factor(env.temperature_K, env.pressure_atm)
    aw = water_activity_factor(env.water_activity)

    thermal_width = 25.0 + 15.0 * size_norm      # bigger bodies: more thermal inertia
    thermal = float(np.exp(-((env.temperature_K - g["thermal_opt_K"]) / thermal_width) ** 2))

    ph = float(np.exp(-((env.pH - g["ph_opt"]) / g["ph_width"]) ** 2))

    over = np.log10(env.pressure_atm + 1e-9) - g["pressure_tol_atm"]
    pressure = 1.0 if over <= 0 else float(np.exp(-3.0 * over))

    radiation = 1.0 - 0.8 * env.radiation * (1.0 - g["radiation_shield"])

    required = min(1.0, (size * env.gravity_g) ** 0.45 / 1.8)   # square-cube law
    support = {"sessile": 0.6, "crawling": 1.0, "swimming": 0.3, "flying": 1.3,
               "floating": 0.2}[gen.locomotion]
    if env.medium == "ocean":                                    # buoyancy supports the body
        support *= 0.5
    structure = float(np.clip(g["skeleton"] / (required * support + 1e-6), 0.0, 1.0) ** 1.5)

    # --- ML biochemical viability for this energy source --------------------
    ml = env.viability.get(gen.energy_source, 0.0)

    # --- energy balance (income vs. cost, with diminishing returns) ---------
    size_benefit = 0.5 + 0.8 * (size_norm ** 0.7)
    meta_mult = g["metabolic_rate"] ** 0.55

    if gen.energy_source == "photo":
        income = env.light * (0.6 + 0.5 * g["flatness"]) * size_benefit
    elif gen.energy_source == "chemo":
        income = env.chemical_energy * (0.7 + 0.4 * g["flatness"]) * (0.7 + 0.3 * size_benefit)
    else:  # heterotroph: needs mobility, and food that producers actually make
        mobility = {"sessile": 0.3, "floating": 0.5, "crawling": 1.15, "swimming": 1.25,
                    "flying": 1.35}[gen.locomotion]
        # Trophic position grows with body size (small grazer ~1 -> large predator ~2); each step
        # up the chain keeps only TROPHIC_EFFICIENCY of the energy.
        position = 1.0 + size_norm
        food_supply = env.primary_productivity * TROPHIC_EFFICIENCY ** position
        supply_factor = min(1.0, food_supply / HETERO_SUPPLY_REF)
        income = 1.15 * mobility * size_benefit * supply_factor
    efficiency = (0.4 + 0.6 * env.oxygen) if gen.energy_source != "chemo" else (0.7 + 0.3 * env.oxygen)
    income *= efficiency * meta_mult

    # eyes: only motile organisms > ~1 mm, only where there is light
    motile = 0.0 if gen.locomotion in ("sessile", "floating") else 1.0
    big_enough = float(np.clip((g["log_size_m"] + 3.0) / 0.5, 0.0, 1.0))   # 0 at 1 mm, 1 at ~3 mm
    lit = float(np.clip((env.light - 0.01) / 0.1, 0.0, 1.0))
    eye_benefit = 0.25 * (g["eye_investment"] ** 0.7) * motile * big_enough * lit
    eye_cost = 0.12 * g["eye_investment"]

    temp_factor = 2.0 ** ((env.temperature_K - g["thermal_opt_K"]) / 10.0)   # Q10 rule
    base = g["metabolic_rate"] * (size ** 0.75) / (size ** 0.75 + 0.05)      # Kleiber-like
    locomotion_cost = {"sessile": 0.0, "floating": 0.02, "crawling": 0.12, "swimming": 0.10,
                       "flying": 0.30}[gen.locomotion]
    if gen.locomotion == "flying":
        locomotion_cost *= env.gravity_g / (env.pressure_atm ** 0.4)
        if env.medium == "atmosphere":      # can never land: continuous powered flight
            locomotion_cost *= 3.0
    ph_cost = 0.05 * (g["ph_width"] - 0.5) / 3.5      # generalists pay for broad pH tolerance

    cost = (0.35 * base * min(temp_factor, 3.0)
            + locomotion_cost
            + 0.15 * g["skeleton"]
            + 0.10 * g["radiation_shield"]
            + eye_cost
            + 0.04 * g["pressure_tol_atm"]    # piezolyte / membrane cost
            + 0.04 * g["flatness"]            # fragility / heat-loss cost
            + ph_cost)

    return {
        "medium/locomotion": medium,
        "liquid water": solvent,
        "water activity": aw,
        "temperature": thermal,
        "pH": ph,
        "pressure": pressure,
        "radiation": radiation,
        "gravity/structure": structure,
        "ML biochemistry": ml,
        "energy": income + eye_benefit - cost,
    }


def fitness(gen: Genome, env: Environment) -> float:
    t = fitness_terms(gen, env)
    energy = max(0.0, t.pop("energy"))
    f = energy
    for v in t.values():
        f *= v
    return float(f)


def limiting_factor(gen: Genome, env: Environment) -> str:
    """Name of the term that kills fitness the most (for the 'no life' message)."""
    t = fitness_terms(gen, env)
    if t["energy"] <= 0:
        if gen.energy_source == "heterotroph":
            return "negative energy balance (producers supply too little food)"
        return "negative energy balance"
    t.pop("energy")
    return min(t, key=t.get)


# =================================================================== evolution
def evolve(env, pop_size=300, generations=250, elite=5, restarts=3, base_seed=42):
    """Run the GA several times from different seeds and keep the best result."""
    best = None
    for r in range(restarts):
        seed_all(base_seed + 1000 * r)
        pop = [Genome.random() for _ in range(pop_size)]
        for _ in range(generations):
            scored = sorted(((fitness(p, env), p) for p in pop), key=lambda x: -x[0])
            new_pop = [p for _, p in scored[:elite]]
            while len(new_pop) < pop_size:
                a = max(random.sample(scored, 4), key=lambda x: x[0])[1]
                b = max(random.sample(scored, 4), key=lambda x: x[0])[1]
                child = Genome.crossover(a, b)
                child.mutate()
                new_pop.append(child)
            pop = new_pop
        scored = sorted(((fitness(p, env), p) for p in pop), key=lambda x: -x[0])
        if best is None or scored[0][0] > best[0]:
            best = scored[0]
    return best   # (fitness, genome)


# ================================================================== phenotype
def describe(gen: Genome) -> str:
    g = gen.genes
    size = 10 ** g["log_size_m"]
    size_txt = (f"{size*1e6:.0f} um" if size < 1e-3 else
                f"{size*100:.1f} cm" if size < 1 else f"{size:.1f} m")
    body = ("flattened, sheet-like" if g["flatness"] > 0.66 else
            "compact, rounded" if g["flatness"] < 0.33 else "moderately elongated")
    support = ("rigid, heavily reinforced" if g["skeleton"] > 0.66 else
               "semi-rigid" if g["skeleton"] > 0.33 else "soft, flexible")
    eyes = ("large light-sensing eyes" if g["eye_investment"] > 0.6 else
            "simple light spots" if g["eye_investment"] > 0.25 else "no eyes (chemical/pressure senses)")
    shield = ("dense radiation-shielding pigments/coating" if g["radiation_shield"] > 0.6
              else "little radiation protection")
    diet = {"photo": "photosynthetic", "chemo": "chemosynthetic",
            "heterotroph": "predator/grazer"}[gen.energy_source]
    return (f"{size_txt}, {body} body, {support} structure; {diet}, {gen.locomotion}; {eyes}; {shield}; "
            f"thermal optimum {g['thermal_opt_K']:.0f} K, pH optimum {g['ph_opt']:.1f} "
            f"(+/-{g['ph_width']:.1f}), pressure tolerance ~{10**g['pressure_tol_atm']:.0f} atm.")


# ======================================================================= main
def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--extremophiles", default=str(here / "extremophiles.csv"))
    ap.add_argument("--planets", default=str(here / "planets.csv"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--generations", type=int, default=250)
    ap.add_argument("--pop", type=int, default=300)
    args = ap.parse_args()

    extremo_df = pd.read_csv(args.extremophiles)
    planets_df = pd.read_csv(args.planets)

    model = train_model(extremo_df)
    report_cross_validation(extremo_df)
    probs_df = predict_planets(model, planets_df)
    envs = build_environments(planets_df, probs_df)

    print("=== ASTROBIOLOGY: ML metabolism prediction + evolutionary simulation ===")
    for i, env in enumerate(envs):
        probs = probs_df.iloc[i]
        top_label = probs.idxmax()
        ood = out_of_distribution(extremo_df, planets_df.iloc[i])

        print(f"\n--- {env.name}  (T={env.temperature_K:.0f} K, pH={env.pH:.1f}, "
              f"P={env.pressure_atm:g} atm, O2={env.oxygen:g}, g={env.gravity_g:g}, "
              f"medium={env.medium}, a_w={env.water_activity:g}) ---")
        print(f"  ML metabolism : {top_label} ({probs.max() * 100:.1f}% confidence)")
        v = env.viability
        print(f"  ML by source  : photo {v['photo']*100:.0f}% | chemo {v['chemo']*100:.0f}% | "
              f"heterotroph {v['heterotroph']*100:.0f}%")
        print(f"  Producer base : primary productivity {env.primary_productivity:.3f} "
              f"(light {env.light:g} x photo + {CHEMOSYNTHESIS_YIELD:g} x chem. energy "
              f"{env.chemical_energy:g} x chemo)")
        if ood:
            print(f"  [!] outside training data range ({', '.join(ood)}): ML output is an extrapolation")

        # Environment-level physical veto: no need to run the GA at all
        vetoes = environment_vetoes(env)
        if vetoes:
            label = "factor" if len(vetoes) == 1 else "factors"
            print(f"  Evolved life  : No viable life evolved (limiting {label}: {', '.join(vetoes)})")
            continue

        fit, best = evolve(env, pop_size=args.pop, generations=args.generations, base_seed=args.seed)
        if fit < MIN_VIABLE_FITNESS:
            print(f"  Evolved life  : No viable life evolved "
                  f"(best fitness {fit:.4f}; limiting factor: {limiting_factor(best, env)})")
        else:
            print(f"  Evolved life  : fitness {fit:.3f}")
            print(f"                  {describe(best)}")


if __name__ == "__main__":
    main()

"""
build_dataset_v2.py - Build the v2.0 training set for the Astrobiology
Evolutionary Simulator.

Install:  pip install pandas numpy
Run:      python build_dataset_v2.py

Reads:    bacdive_extremophiles_v2_full.csv, extremophiles.csv (v1.0)
Writes:   extremophiles_v2.csv

Biological hygiene rules (QC patch):
  * Chromatiaceae contains genera that are NOT phototrophs. Unless a strain has an
    explicit photo* nutrition type, NON_PHOTOTROPHIC_GENERA go through the normal
    heterotroph rule and AMMONIA_OXIDIZERS become chemo_aerobic.
  * Phototrophs with missing or "aerobe; anaerobe" oxygen tolerance get the value
    v1.0 used for the same kind of organism (see PHOTO_OXYGEN).
  * Halobacterium salinarum is treated as aerobic, its primary physiology.
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
BACDIVE_CSV = BASE_DIR / "bacdive_extremophiles_v2_full.csv"
V1_CSV = BASE_DIR / "extremophiles.csv"
OUTPUT_CSV = BASE_DIR / "extremophiles_v2.csv"

# Same 0-1 scale as v1.0 (1.0 = aerobic, 0.0 = anaerobic)
OXYGEN_VALUE = {"aerobic": 1.0, "anaerobic": 0.0}

# Oxygen for phototrophs that BacDive leaves unresolved, using v1.0's own encoding:
PHOTO_OXYGEN = {
    "oxygenic": 1.0,                # v1.0: every cyanobacterium and alga
    "anoxygenic_facultative": 0.2,  # v1.0: Chloroflexus_aurantiacus
    "anoxygenic": 0.0,              # v1.0: Chlorobaculum_tepidum, Halorhodospira_halophila
}

CORE_COLS = ["species", "temperature_K", "pH", "pressure_atm", "oxygen", "metabolism"]
EXTRA_COLS = [
    "salinity_pct",
    "bacdive_id", "domain", "extremophile_category",
    "T_min", "T_max", "T_opt", "pH_min", "pH_max", "pH_opt",
    "salinity_min", "salinity_max", "salinity_opt", "salinity_opt_clean",
    "oxygen_tolerance", "source",
]

# ---------------- Oxygen and trait vocabularies ----------------
AEROBIC = {
    "aerobe", "microaerophile", "aerobe; microaerophile",
    "facultative aerobe", "aerobe; facultative anaerobe",
    "aerobe; facultative aerobe",
}
ANAEROBIC = {
    "anaerobe", "facultative anaerobe", "facultative anaerobe; microaerophile",
    "aerotolerant", "aerotolerant; anaerobe", "anaerobe; microaerophile",
    "anaerobe; facultative anaerobe",
    "anaerobe; facultative anaerobe; microaerophile",
}
LITHO = {
    "chemolithoautotroph", "chemolithotroph", "chemoautolithotroph",
    "lithoautotroph", "lithotroph",
}
HETERO = {
    "chemoorganotroph", "heterotroph", "chemoheterotroph",
    "chemoorganoheterotroph", "organoheterotroph", "organotroph",
}
INORGANIC = {
    "nitrate", "nitrite", "sulfate", "sulfite", "thiosulfate",
    "elemental sulfur", "hydrogen", "carbon dioxide", "ammonia", "ferrous iron",
    # other spellings and salts of the same kind of substrate
    "sulfur", "sulfide", "hydrogen sulfide", "ammonium", "ammonium chloride",
    "fe2+", "iron(2+)", "co2", "h2", "nitrous oxide", "sodium chloride",
    "sodium nitrate", "potassium nitrate", "sodium nitrite",
    "sodium sulfate", "sodium thiosulfate",
}

# ---------------- Taxonomic exceptions ----------------
# Tagged "phototrophs" only because their family, Chromatiaceae, is mostly phototrophic
NON_PHOTOTROPHIC_GENERA = {
    "rheinheimera", "pararheinheimera", "alishewanella", "arsukibacterium",
}
AMMONIA_OXIDIZERS = {"nitrosococcus"}

# Phototroph genera in the BacDive export, by type of photosynthesis. A genus in
# neither set gets no oxygen value by guesswork: the row is dropped and reported.
ANOXYGENIC_GENERA = {
    # purple sulfur bacteria
    "allochromatium", "caldichromatium", "chromatium", "halochromatium",
    "imhoffiella", "isochromatium", "lamprobacter", "lamprocystis",
    "marichromatium", "phaeochromatium", "rhabdochromatium", "thermochromatium",
    "thioalkalicoccus", "thiobaca", "thiocapsa", "thiococcus", "thiocystis",
    "thiodictyon", "thiohalocapsa", "thiolamprovum", "thiophaeococcus",
    "thiorhodococcus", "thiorhodovibrio",
    # purple non-sulfur and aerobic anoxygenic bacteria
    "phaeobacterium", "rhodobacter", "rhodoblastus", "rhodoplanes", "rhodovulum",
    "roseococcus",
    # green sulfur bacteria
    "chlorobaculum", "chlorobium", "chloroherpeton", "pelodictyon",
    "prosthecochloris",
    # filamentous anoxygenic phototrophs
    "chloroflexus", "roseiflexus",
}
OXYGENIC_GENERA = {   # cyanobacteria
    "aegeococcus", "albertania", "aliterella", "anabaena", "aphanizomenon",
    "aphanothece", "baaleninema", "blennothrix", "calothrix", "cephalothrix",
    "chroococcidiopsis", "chroococcus", "coleofasciculus", "crinalium",
    "cyanobacteria", "cyanobium", "cyanocohniella", "cymatolege", "desmonostoc",
    "dulcicalothrix", "fischerella", "gibliniella", "gloeocapsopsis",
    "gomphosphaeria", "halomicronema", "halospirulina", "kamptonema",
    "leptochromothrix", "leptodesmis", "leptolyngbya", "lyngbya", "merismopedia",
    "microcoleus", "microcystis", "myxacorys", "nodosilinea", "nodularia",
    "nostoc", "nunduva", "oculatella", "ophiophycus", "oscillatoria",
    "parasynechococcus", "perforafilum", "phormidium", "planktothricoides",
    "planktothrix", "prochlorothrix", "pseudanabaena", "pseudocyanosarcina",
    "pseudophormidium", "raphidiopsis", "rubidibacter", "salileptolyngbya",
    "scytonema", "sodalinema", "spirulina", "stigonema", "symphyonema",
    "synechococcus", "synechocystis", "thalassoporum", "tildeniella",
    "timaviella", "tolypothrix", "toxifilum", "trichormus", "tumidithrix",
    "vermifilum",
}

# Species whose main physiology is known better than the BacDive entry suggests
O2_STATUS_OVERRIDE = {"halobacterium salinarum": "aerobic"}


# ---------------- Helpers ----------------
def tokens(value):
    """Split a semicolon-separated cell into a set of lowercase tokens."""
    if pd.isna(value):
        return set()
    return {t.strip().lower() for t in str(value).split(";") if t.strip()}


def species_key(name):
    """'Genus_species', 'Candidatus Genus species subsp. x' -> 'genus species'."""
    if pd.isna(name):
        return None
    words = str(name).replace("_", " ").lower().split()
    if words and words[0] == "candidatus":
        words = words[1:]
    if len(words) < 2:
        return None
    # 'sp.' is not a species: keep the whole name so strains don't falsely match
    if words[1].rstrip(".") == "sp":
        return " ".join(w.rstrip(".") for w in words)
    return " ".join(words[:2])


def genus_of(name):
    """'Candidatus Genus species' -> 'genus'."""
    words = str(name).replace("_", " ").lower().replace("candidatus ", "").split()
    return words[0] if words else ""


def is_explicit_phototroph(row):
    """True if the strain itself has a photo* nutrition type (not just a family tag)."""
    return any(t.startswith("photo") for t in tokens(row["metabolism"]))


def is_methanogen(row):
    by_tag = "methanogens" in tokens(row["extremophile_category"])
    by_name = (str(row["domain"]).strip().lower() == "archaea"
               and str(row["species"]).startswith("Methano"))
    return by_tag or by_name


def o2_status(row):
    if is_methanogen(row):
        return "anaerobic"
    override = O2_STATUS_OVERRIDE.get(species_key(row["species"]))
    if override:
        return override
    if genus_of(row["species"]) in AMMONIA_OXIDIZERS and not is_explicit_phototroph(row):
        return "aerobic"
    # Sorting makes the order of multiple values irrelevant
    value = "; ".join(sorted(tokens(row["oxygen_tolerance"])))
    if value in {"; ".join(sorted(tokens(v))) for v in AEROBIC}:
        return "aerobic"
    if value in {"; ".join(sorted(tokens(v))) for v in ANAEROBIC}:
        return "anaerobic"
    return None


def classify(row):
    """Return the metabolism class, applying rules in strict priority order."""
    category = tokens(row["extremophile_category"])
    traits = tokens(row["metabolism"])
    explicit = {t for t in traits if not t.startswith(("uses:", "produces:"))}
    status = row["o2_status"]
    genus = genus_of(row["species"])
    photo_tag = "phototrophs" in category and genus not in NON_PHOTOTROPHIC_GENERA

    if is_methanogen(row):
        return "methanogen"
    if is_explicit_phototroph(row):
        return "photosynthetic"
    if genus in AMMONIA_OXIDIZERS:
        return "chemo_aerobic"
    if photo_tag:
        return "photosynthetic"
    if "chemolithotrophs" in category or explicit & LITHO:
        return f"chemo_{status}" if pd.notna(status) else None

    organic = {t for t in traits
               if t.startswith("uses:") and t[5:].strip() not in INORGANIC}
    if explicit & HETERO or len(organic) >= 2:
        return f"heterotroph_{status}" if pd.notna(status) else None
    return None


def oxygen_value(row):
    """Oxygen on v1.0's 0-1 scale; phototrophs without a clear status use PHOTO_OXYGEN."""
    if pd.notna(row["o2_status"]):
        return OXYGEN_VALUE[row["o2_status"]]
    if row["metabolism"] != "photosynthetic":
        return np.nan
    genus = genus_of(row["species"])
    if genus in OXYGENIC_GENERA:
        return PHOTO_OXYGEN["oxygenic"]
    if genus in ANOXYGENIC_GENERA:
        facultative = bool(tokens(row["oxygen_tolerance"]))   # e.g. "aerobe; anaerobe"
        return PHOTO_OXYGEN["anoxygenic_facultative" if facultative else "anoxygenic"]
    return np.nan


def midpoint(df, prefix):
    """Use <prefix>_opt; otherwise the mean of min and max (both required)."""
    middle = (df[f"{prefix}_min"] + df[f"{prefix}_max"]) / 2
    return df[f"{prefix}_opt"].fillna(middle)


def report_reclassified(special, kept):
    """List the Chromatiaceae rows that the 'phototrophs' tag used to mislabel."""
    print(f"\nNon-phototrophic Chromatiaceae in the BacDive export: {len(special)} rows")
    rows = kept[kept["bacdive_id"].isin(special["bacdive_id"])]
    print(f"Reclassified from 'photosynthetic' (rows with real T and pH): {len(rows)}")
    for _, row in rows.sort_values("species").iterrows():
        tolerance = row["oxygen_tolerance"] if pd.notna(row["oxygen_tolerance"]) else "not given"
        print(f"  {row['species']:<30} -> {row['metabolism']:<22} "
              f"oxygen={row['oxygen']:g}  (BacDive: {tolerance})")
    for genus in sorted(NON_PHOTOTROPHIC_GENERA | AMMONIA_OXIDIZERS):
        total = (special["species"].map(genus_of) == genus).sum()
        used = (rows["species"].map(genus_of) == genus).sum()
        print(f"  {genus.capitalize():<18} {total:>3} in export, {used:>3} in dataset")


# ---------------- Build the two sources ----------------
def prepare_bacdive():
    df = pd.read_csv(BACDIVE_CSV, encoding="utf-8-sig").drop_duplicates("bacdive_id")
    print(f"BacDive rows loaded           : {len(df)}")
    genus = df["species"].map(genus_of)
    special = df[genus.isin(NON_PHOTOTROPHIC_GENERA | AMMONIA_OXIDIZERS)
                 & ~df.apply(is_explicit_phototroph, axis=1)]

    # Temperature and pH: real values only, never imputed
    df["temperature_K"] = midpoint(df, "T") + 273.15
    df = df[df["temperature_K"].notna()].copy()
    print(f"  with temperature            : {len(df)}")

    df["pH"] = midpoint(df, "pH")
    df = df[df["pH"].notna()].copy()
    print(f"  ...and real pH              : {len(df)}")

    df["salinity_opt_clean"] = midpoint(df, "salinity")   # NaN stays NaN

    df["salinity_pct"] = df["salinity_opt_clean"]         # ML feature; imputed only in the ML pipeline

    df["o2_status"] = df.apply(o2_status, axis=1)
    df["metabolism"] = df.apply(classify, axis=1)   # replaces the raw trait text
    df = df[df["metabolism"].notna()].copy()
    print(f"  ...and a metabolism class   : {len(df)}")

    df["oxygen"] = df.apply(oxygen_value, axis=1).astype(float)
    unresolved = df["oxygen"].isna()
    if unresolved.any():
        print(f"  dropped, oxygen unresolved  : {', '.join(df.loc[unresolved, 'species'])}")
        df = df[~unresolved].copy()

    report_reclassified(special, df)

    df["species"] = df["species"].str.strip().str.replace(r"\s+", "_", regex=True)
    df["pressure_atm"] = 1.0
    df["source"] = "bacdive"
    return df


def merge(bacdive, v1):
    bacdive = bacdive.copy()
    v1 = v1.copy()
    bacdive["key"] = bacdive["species"].map(species_key)
    v1["key"] = v1["species"].map(species_key)

    overlap = v1["key"].notna() & v1["key"].isin(bacdive["key"].dropna())

    # Inherit unusual pressures (piezophiles) from v1.0
    special = v1[(v1["pressure_atm"] != 1.0) & v1["key"].notna()]
    pressures = special.drop_duplicates("key").set_index("key")["pressure_atm"]
    bacdive["pressure_atm"] = bacdive["key"].map(pressures).fillna(1.0)

    # Report overlaps where the two sources disagree on the class
    old = v1[overlap].set_index("key")["metabolism"]
    conflicts = []
    for key, old_class in old.items():
        new = bacdive.loc[bacdive["key"] == key, "metabolism"].value_counts()
        if set(new.index) != {old_class}:
            conflicts.append(f"  {key}: v1={old_class}, BacDive={new.to_dict()}")

    literature = v1[~overlap].assign(source="v1_literature")
    columns = CORE_COLS + EXTRA_COLS
    merged = pd.concat(
        [bacdive.reindex(columns=columns), literature.reindex(columns=columns)],
        ignore_index=True,
    )
    merged["bacdive_id"] = merged["bacdive_id"].astype("Int64")   # keeps IDs as integers
    return merged, int(overlap.sum()), conflicts


# ---------------- Save and report ----------------
def report(df, overlaps, conflicts):
    print(f"\nSaved {OUTPUT_CSV.name}: {len(df)} rows")
    print(f"v1.0 rows replaced by BacDive species matches: {overlaps}")
    if conflicts:
        print("\nClass disagreements between v1.0 and BacDive (please check):")
        print("\n".join(conflicts))

    print("\nMetabolism class x source:")
    print(pd.crosstab(df["metabolism"], df["source"],
                      margins=True, margins_name="total").to_string())

    print("\n% missing in core columns (must all be 0.0):")
    print(df[CORE_COLS].isna().mean().mul(100).round(1).to_string())

    print("\n% missing per column:")
    print(df.isna().mean().mul(100).round(1).to_string())

    for column in ("temperature_K", "pH"):
        print(f"\n{column} by class:")
        stats = df.groupby("metabolism")[column].agg(["count", "min", "median", "max"])
        print(stats.round(2).to_string())


def main():
    v1 = pd.read_csv(V1_CSV, encoding="utf-8-sig")
    missing = [c for c in CORE_COLS if c not in v1.columns]
    if missing:
        raise SystemExit(f"{V1_CSV.name} lacks columns: {missing}")

    merged, overlaps, conflicts = merge(prepare_bacdive(), v1)
    merged["temperature_K"] = merged["temperature_K"].astype(float).round(2)
    merged["pH"] = merged["pH"].astype(float).replace([np.inf, -np.inf], np.nan)

    incomplete = [c for c in CORE_COLS if merged[c].isna().any()]
    if incomplete:
        raise SystemExit(f"Core columns with missing values: {incomplete}")
    merged.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    report(merged, overlaps, conflicts)


if __name__ == "__main__":
    main()

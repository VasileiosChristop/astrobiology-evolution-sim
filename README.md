# Astrobiology Evolutionary Simulator (v2.1)

A hybrid Machine Learning and Evolutionary Ecology framework for modeling microbial habitability, primary productivity, and two-guild ecosystem co-evolution across planetary and icy-moon environments.

---

## Overview

Rather than relying on purely heuristic habitability indices, this simulator grounds metabolic suitability in empirical microbiology (**732 validated extremophile strains** curated from the DSMZ BacDive database and peer-reviewed literature) and couples it to a resource-limited, two-guild Genetic Algorithm (GA).

### Pipeline Architecture

1. **Curated Empirical Dataset (`extremophiles_v2.csv`)**
   - **732 strains** across 6 metabolic classes (`heterotroph_aerobic`: 397, `heterotroph_anaerobic`: 175, `chemo_aerobic`: 45, `methanogen`: 40, `chemo_anaerobic`: 39, `photosynthetic`: 36), built from 625 BacDive isolates merged (deduplicated) with 107 literature records.
   - **0.0% missingness** in core physiological features (`temperature_K`, `pH`, `pressure_atm`, `oxygen`, `metabolism`) with taxonomic QC (e.g., reclassifying non-phototrophic *Chromatiaceae* genera such as *Rheinheimera* and *Alishewanella*).
   - Empirical class-specific physiological envelopes (`T`, `pH`, `salinity`) derived directly from BacDive growth ranges.

2. **Two-Stage Random Forest & Physical Energy Gating**
   - **Stage 1 (Diagnostic, 6 classes, n = 732):** Leak-free `Pipeline(SimpleImputer, RandomForestClassifier(class_weight="balanced"))` trained on `temperature_K`, `pH`, `oxygen`, and `salinity_pct` (Stratified 5-Fold CV: **Accuracy = 0.754 ± 0.055**, **Macro-F1 = 0.536 ± 0.097**, **Weighted-F1 = 0.761 ± 0.047**). Source-bias ablation confirmed that dropping `pressure_atm` slightly improves generalization while `salinity_pct` adds +0.039 Macro-F1; pressure is retained exclusively in the GA's barophilic/physical model.
   - **Stage 2 (Primary Producers, 4 classes, n = 160):** Dedicated balanced classifier over autotrophic guilds (`chemo_aerobic`, `chemo_anaerobic`, `methanogen`, `photosynthetic`; Stratified 5-Fold CV: **Accuracy = 0.613 ± 0.057**, **Macro-F1 = 0.588 ± 0.064**) so heterotroph prevalence does not suppress primary production.
   - **Physical Energy Gating:** Producer probabilities are gated by actual planetary light, redox/chemical energy, and oxygen compatibility (e.g., strictly zeroing photosynthesis in dark subsurface oceans).

3. **Linked Two-Guild Genetic Algorithm (`astrobio_evolution_v2_1.py`)**
   - **Guild 1 (Primary Producers)** and **Guild 2 (Consumers/Decomposers)** co-evolve under **Lindeman trophic efficiency (~12%)**, ensuring heterotrophs can only persist where primary production exceeds their metabolic ceiling.
   - **Resource-Limited r/K Selection:** Saturating energy uptake vs. maintenance cost prevents metabolic-rate saturation in oligotrophic worlds.
   - **Spatial Microhabitats (`exposed_pelagic`, `benthic_biofilm`, `endolithic_subsurface`):** Enforces realistic trade-offs between light access, chemical gradients, UV radiation shielding, locomotion, and allometric size limits.
   - **Dormancy & Sporulation (`dormancy_investment`):** Buffers intermittent environmental variability (`env_variability`) at the expense of active growth time, without ever bypassing permanent liquid-water or water-activity (`a_w`) limits.
   - **Trophic Feedback:** Viable grazing pressure from Guild 2 selects for structural defense (`skeleton`/cell-wall investment) in Guild 1.

---

## Key Results (v2.1)

| World | Guild 1 (Primary Producer) | Guild 2 (Consumer / Decomposer) | Key Emergent Ecology |
| :--- | :--- | :--- | :--- |
| **Earth Ocean** | `photosynthetic` (fitness `0.250`, exposed) | `heterotroph_aerobic` (fitness `0.137`, benthic) | Full 2-level ecosystem; high grazing drives producer defense |
| **Earth Surface** | `photosynthetic` (fitness `0.165`, exposed) | `heterotroph_aerobic` (fitness `0.055`, benthic) | Full 2-level ecosystem; UV shielding (`0.31`) & dormancy (`0.37`) |
| **Enceladus Vent** | `chemo_anaerobic` (fitness `0.071`, benthic) | *Not viable* (energy limited) | Active hydrothermal chemosynthesis with moderate dormancy (`0.10`) |
| **Enceladus Ocean** | `methanogen` (fitness `0.063`, benthic) | *Not viable* (energy / pressure limited) | Cold oligotrophic K-strategist (`rate 0.85`, `dormancy 0.00`) |
| **Europa Ocean** | *Not viable* (`0.011`, temperature limited) | *Not viable* | Cold bulk ocean below empirical autotroph thermal threshold |
| **Venus / Mars / Titan / TRAPPIST-1e** | *Not viable* (`0.000`) | *Not viable* (`0.000`) | Strictly excluded by liquid-water & water-activity (`a_w`) limits |

### Visualizations

![Two-Guild Ecosystems](results_v2_1/ecosystem_guilds_v2_1.png)

![Gated Primary Producer Probabilities](results_v2_1/planet_producer_probabilities_v2_1.png)

![Evolved Physiological Niches](results_v2_1/evolved_niches_v2_1.png)

![4-Class Producer Confusion Matrix](results_v2_1/confusion_matrix_producers_v2_1.png)

![Feature Importance and Ablation](results_v2_1/model_diagnostics_v2_1.png)

---

## Repository Structure

```text
astrobiology-evolution-sim/
├── astrobio_evolution_v2_1.py        # Two-stage ML + two-guild GA simulator (v2.1)
├── planets_v2_1.csv                  # Planetary & icy-moon environmental parameters (10 worlds)
├── extremophiles_v2.csv              # Curated 732-strain microbial physiology dataset
├── build_dataset_v2.py               # Reproducible dataset cleaning & merging pipeline
├── bacdive_extremophiles_v2_full.csv # Raw BacDive API export (1,535 strains)
├── extremophiles.csv                 # Original v1.0 literature dataset (112 strains)
├── bacdive_ids/                      # Source BacDive strain ID exports
└── results_v2_1/                     # Generated CSV outputs and diagnostic figures
```

---

## Quick Start

Requires Python 3.9+ with `numpy`, `pandas`, `scikit-learn`, and `matplotlib`.

```bash
# Run the full v2.1 ML + evolutionary simulation pipeline
python astrobio_evolution_v2_1.py

# (Optional) Rebuild extremophiles_v2.csv from raw BacDive + v1.0 literature sources
python build_dataset_v2.py
```

Outputs and figures are saved automatically to `results_v2_1/`.

---

## Roadmap

- **v2.2 (Planned):** Resource Partitioning & Fitness Sharing to break Gause competitive exclusion and allow multi-species adaptive radiation within single planetary niches.

## License

MIT License — see `LICENSE` for details.
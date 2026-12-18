# Astrobiology Evolutionary Simulator

A hybrid computational astrobiology tool in Python that combines **Machine Learning** (trained on terrestrial extremophiles) with an **Evolutionary Genetic Algorithm** to model potential microbial and macroscopic life across planetary environments.

## Overview

Given a planet's environmental parameters, the pipeline answers three questions:
1. **Can water-based life survive here?** (Thermodynamic & water-activity filtering)
2. **Which metabolism is most probable?** (Random Forest classification trained on extremophile data)
3. **What physical traits would evolve?** (Genetic algorithm governed by physical and ecological trade-offs)

## Methodology

### 1. Metabolism Prediction (Machine Learning)
* **Model:** `RandomForestClassifier` (`scikit-learn`) trained on `extremophiles.csv` (112 curated terrestrial extremophile and microbial species across 6 metabolic classes).
* **Features:** Temperature (K), pH, Pressure (atm), and Oxygen availability.
* **Evaluation:** Evaluated using 5-fold cross-validation (~44.7% ± 7.9% accuracy vs. 25.0% majority-class baseline, reflecting the natural overlap of metabolisms in habitable environments).
* **Extrapolation Detection:** Automatically flags planetary parameters that fall outside the training data range.

### 2. Physical & Ecological Constraints
* **Liquid Water & Water Activity ($a_w$):** Filters out frozen, supercritical, or sub-triple-point worlds, as well as environments below the terrestrial water activity limit ($a_w < 0.585$, such as Venus's sulfuric acid clouds at $a_w = 0.004$).
* **Medium (`land`, `ocean`, `atmosphere`):** Enforces realistic locomotion and structural physics (buoyancy in oceans, gravity/skeleton constraints on land, aerosol/flight constraints in atmospheres).
* **Trophic Pyramid (Primary Productivity):** Scales heterotroph energy availability by the planet's primary productivity (light + chemical energy) and trophic transfer efficiency, preventing unrealistic apex predators in energy-poor dark oceans.

### 3. Evolutionary Simulation (Genetic Algorithm)
For viable worlds, a population of organisms evolves over hundreds of generations via selection, crossover, and mutation. The `fitness()` function balances energy gain against metabolic and structural costs (gravity, radiation, thermal/pH/pressure optima).

## Sample Results

| Environment | Status | ML Top Metabolism | Evolved Phenotype Summary |
| :--- | :--- | :--- | :--- |
| **Earth (Surface)** | Viable (fitness 1.36) | Aerobic Heterotroph | 2.1 m, rigid reinforced structure, radiation-shielding pigments, large eyes |
| **Earth (Ocean)** | Viable (fitness 0.74) | Photosynthetic | 10.0 m, soft flexible body, swimming, minimal radiation shielding |
| **Enceladus (Ocean)** | Viable (fitness 0.21) | Anaerobic Heterotroph | 221 µm, soft swimming microorganism, no eyes (chemical/pressure senses), pH 9.0, ~50 atm |
| **Venus (Clouds, 55 km)** | Not Viable | Anaerobic Chemo/Heterotroph | Rejected — limiting factor: water activity ($a_w = 0.004$) |
| **Venus / Mars / Titan (Surface)** | Not Viable | — | Rejected — limiting factors: liquid water & water activity |

## Quick Start

### Requirements
* Python 3.9+
* `numpy`, `pandas`, `scikit-learn`

### Run the Simulation
```bash
pip install numpy pandas scikit-learn
python astrobio_evolution.py
```
## Project Structure
* `astrobio_evolution.py` — Main pipeline (ML training, cross-validation, physical filters, genetic algorithm).
* `extremophiles.csv` — Curated prototype dataset of 112 extremophile/microbial species.
* `planets.csv` — Planetary and moon environmental profiles.

## Limitations & Future Work
This project is a **proof-of-concept (v1.0)** built for exploratory modeling:
* Replace the curated prototype dataset with large peer-reviewed microbial trait databases (e.g., **BacDive** or **Madin et al., 2020**).
* Incorporate parameter uncertainty via Monte Carlo simulations using **NASA Exoplanet Archive** ranges.

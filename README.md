# Causal Machine Learning for Maternal Health Outcomes

## Overview

This repository demonstrates a reproducible causal machine learning workflow for estimating heterogeneous treatment effects (HTEs) in observational maternal and infant health research. The project integrates propensity score weighting, machine learning, and causal inference methods to evaluate how treatment effects vary across patient subgroups.

> **Note:** The original PRAMS dataset cannot be shared because it is distributed under a CDC Data Use Agreement. This repository provides the analytical workflow and will include simulated data for demonstration purposes.

---

## Research Question

How does cesarean delivery influence maternal and infant health outcomes, and which patient populations experience the greatest differences in treatment effects?

---

## Methods

- Data preprocessing and feature engineering
- Propensity score estimation
- Stabilized inverse probability of treatment weighting (IPTW)
- Covariate balance assessment
- X-Learner for heterogeneous treatment effect estimation
- XGBoost for outcome modeling
- Subgroup analyses
- Publication-quality visualizations

---

## Repository Structure

```
code/
data/
figures/
results/
docs/
```

---

## Software

- R
- xgboost
- WeightIt
- cobalt
- survey
- tidyverse
- ggplot2

---

## Author

**Emmanuel U. Azu**  
Doctoral Researcher in Biostatistics  
Georgia Southern University

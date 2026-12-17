# Enveda CASMI 2026 — Bronze Medal Solution (712th / 7,275 Teams)

Official **Kaggle Bronze Medal** solution for **Enveda CASMI 2026 — Molecule ID From Mass Spectra** (**0.374 Private LB** / **0.523 Public LB**, jumping **+1,161 places** on the Private Leaderboard).

## Overview

While top public notebooks (`0.531–0.532` Public LB) relied heavily on leaderboard-tuned post-processing rules and library shields—which dropped to `0.370` on the hidden Private test set—layering **5 orthogonal PyTorch neural scorers** trained from scratch improved out-of-distribution generalization and beat the `0.532` public baseline by **+0.004 to +0.009** on Private LB.

## Architecture & Custom Models

1. **Tautomer-Aware Contrastive Spectrum–Molecule Transformer (`taut_ds`)**
   - Canonicalizes candidate SMILES via RDKit `TautomerEnumerator` before fingerprint generation so tautomers map consistently.
   - Trained with temperature-scaled symmetric contrastive loss and an auxiliary fingerprint prediction head.
2. **Isomer-Focused Contrastive Dual-Encoder (`v3_ds`)**
   - Trained on within-formula hard isomer negatives to separate structurally close candidates sharing identical molecular formulas.
3. **36,015-Dim Neutral-Loss & Fragment ResMLP (`nl_resmlp`)**
   - Encodes MS/MS spectra at `0.05 Da` resolution across `24,000` fragment bins and `12,000` precursor neutral-loss bins alongside precursor *m/z* and 14 adduct features to predict IDF-weighted 2048-bit Morgan fingerprints.
4. **Multi-Scale 1D-CNN Spectral Encoder (`nl_1dcnn`)**
   - Processes 24-channel fragment and neutral-loss sequences using strided 1D convolutions and parallel `k=3` / `k=9` kernels with global mean + max pooling.
5. **2D Molecular GNN Peak-to-Atom Alignment Scorer (`v7_graph`)**
   - Scores candidate molecular graphs against spectral peak tokens using MaxSim cross-modal attention.

## Results Summary

| Submission | Public LB | Private LB | Notes |
| :--- | :---: | :---: | :--- |
| Top Public Baseline (`Iter17`) | 0.532 | 0.370 | Overfit to public split |
| **Selected Winning Run (`Version 6`)** | **0.523** | **0.374** | **Official Bronze Medal (+1,161 places)** |
| Unselected Ablation (`Version 7`) | 0.517 | 0.379 | Unanimous multi-model Rank-1 consensus |

## Repository Structure

- `enveda-casmi26-v13-hybrid-isomer-ensemble.ipynb` — Final inference & multi-model ranking notebook
- `README.md` — Architecture overview, methodology, and results

## Author

- **Mahzaib** — Software Engineering Student | AI & ML Engineer  
- **GitHub:** [Mahzaib600](https://github.com/Mahzaib600)  
- **Kaggle:** [mahzaib1970](https://www.kaggle.com/mahzaib1970)


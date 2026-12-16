# kepler-exoplanet-hunter

**Vetting Kepler Transit Signals: Comparing Rule-Based Physics, Classical Machine Learning, and 1D CNNs to Find Planet Candidates**

---

### Quick Launch

<p align="center">
  <a href="https://colab.research.google.com/github/RileyMarek/kepler-exoplanet-hunter/blob/main/Main_Workspace_Vetting_Kepler_Transit_Signals.ipynb">
    <img src="assets/launch-colab.svg" alt="Launch in Google Colab" width="315" height="52" />
  </a>
  <br/>
  <sub><em>(Tip: <b>Ctrl + Click</b> or <b>Middle-Click</b> to launch in a new tab)</em></sub>
</p>

> **Direct Colab Link:**  
> `https://colab.research.google.com/github/RileyMarek/kepler-exoplanet-hunter/blob/main/Main_Workspace_Vetting_Kepler_Transit_Signals.ipynb`

> **GitHub Repository:**  
> `https://github.com/RileyMarek/kepler-exoplanet-hunter`

---

## How to Run the Analysis

### Option 1: Full End-to-End Run in Google Colab (Recommended)
1. Click the green **Launch in Google Colab** button above (loads the latest `main` commit).
2. Switch to a GPU runtime for the 1D CNN: **Runtime** $\to$ **Change runtime type** $\to$ **T4 GPU**.
3. Run **Runtime** $\to$ **Run all**.
   - **Shared Drive Setup:** Section 0 mounts Google Drive and resolves `Vetting Kepler Transit Signals Research Project/data/`. If the folder was shared with you, right-click it in Google Drive $\to$ *Add shortcut to Drive* $\to$ *My Drive* so Colab finds it automatically.
   - **Runtime Note:** First-time execution takes ~25–55 minutes because **Section 6.2a** downloads and bins ~2,200 Kepler stars from NASA MAST into `cnn_lightcurves_cache.npz` (with checkpoints every 100 stars). Subsequent runs reuse the Drive cache and finish in ~3–5 minutes.

### Option 2: Modular Section Execution (Fresh Runtime)
Sections 6.1–6.3 automatically load the frozen splits (`train.csv`, `val.csv`, `test.csv`) and `feature_list.txt` from Drive or `out/`:
- **Classical ML Validation (7 Models):** Run **Section 0** $\to$ **Section 6.1** (`6.1a`–`6.1c`).
- **PyTorch 1D CNN Training:** Run **Section 0** $\to$ **Section 6.2** (`6.2a`–`6.2c`).
- **Final Blind Test & Error Analysis (All 8 Models):** Run **Section 0** $\to$ **Section 6.3** (`6.3a`–`6.3c`). *(Run 6.2 first or ensure `cnn_test_preds.csv` is saved in Drive to include the 1D CNN alongside the 7 tabular models.)*

### Option 3: Regenerate Splits Locally (CLI)
To rebuild the frozen dataset splits from a raw DR24 TCE CSV outside Colab:
```bash
python prepare_data.py <path_to_dr24_csv> --outdir out
```

---

## Team Workflow & Google Colab Sync Guide

This repository is synced directly with Google Colab so the whole team (Riley, Jackson, Taylor) can run, edit, and push updates without local environment setup.

```text
1. Click Launch Button  ──>  2. Run / Edit in Browser  ──>  3. Save changes in GitHub (or File > Save a copy in GitHub)
```

1. **Launch:** Open the latest `main` branch via the **Launch in Google Colab** button.
2. **Sync Back to GitHub:** Click **Save changes in GitHub** in the top banner (or **File** $\to$ **Save a copy in GitHub...** with repo `RileyMarek/kepler-exoplanet-hunter`, branch `main`, and file path `Main_Workspace_Vetting_Kepler_Transit_Signals.ipynb`).
3. **Collaborator Access:** Repository collaborators with write access push directly to `main` from their browser.

---

## Notebook Structure (Sections 0–6.3c)

| Section | Main Contributor | Scope & Deliverables |
| :--- | :--- | :--- |
| **Section 0** | **Collaborative** | Mounts Google Drive, resolves `DATA_DIR`, and imports shared ML/plotting dependencies. |
| **Section 1 (`1.1`–`1.4`)** | **Jackson Lusk** | Ingests DR24 TCE catalog (`15,737` labeled TCEs across `9,865` stars); drops `UNK`, rogue TCEs, and `10` leaky `av_*` columns; engineers `24` features (`17` physical + `7` derived); runs `StratifiedGroupKFold` by `kepid` (`0%` star overlap); exports splits & `class_balance.png`. |
| **Section 2 (`2.1`–`2.3`)** | **Taylor Tran** | Downloads, detrends, and phase-folds light curves via `lightkurve`; **Visualization 1** (U-shaped Planet Candidate vs. V-shaped Eclipsing Binary); deterministic 4-rule Physics Baseline scored on `val.csv`. |
| **Section 3 (`3.1`–`3.3`)** | **Riley Marek** | **Visualization 2** (`log_snr`, `log_depth`, `tce_duration` class distributions); class-weighted Logistic Regression & Random Forest; Gini feature importance rankings. |
| **Section 4 (`4.1`–`4.3`)** | **Collaborative** | Tri-method validation benchmark table & grouped bar chart; dual PR/ROC curves; error analysis & F1 stratified by SNR regime. |
| **Section 5** | **Collaborative** | Archived Midpoint Project Check-In discussion post draft. |
| **Section 6.1 (`6.1a`–`6.1c`)** | **Riley Marek** | Remaining classical ML models (**Decision Tree**, **SVM RBF**, **XGBoost**, **Tabular MLP**) tuned via 3-fold `StratifiedGroupKFold`; PR threshold calibration (`t*`); 7-model validation table, PR/ROC curves & XGBoost feature importances. |
| **Section 6.2 (`6.2a`–`6.2c`)** | **Taylor Tran / Collaborative** | Stratified host-star subset (`~2,200` stars) with parallel MAST caching (`cnn_lightcurves_cache.npz`); PyTorch dual-branch **AstroNet 1D CNN** (Global `2001` bins + Local `201` bins) with augmentation & weighted BCE loss; training curves & validation/test prediction export. |
| **Section 6.3 (`6.3a`–`6.3c`)** | **Collaborative** | Blind evaluation on held-out `test.csv` (full 7-model & matched 8-model tables) + automated Proposal Success Criteria audit; test PR/ROC curves, model ranking & confusion matrices; SNR degradation, grazing-binary vs. low-SNR failure breakdown & misclassified light-curve plots. |

---

## File Organization

```text
kepler-exoplanet-hunter/
├── assets/
│   └── launch-colab.svg                                # Custom solid-green Colab launch button
├── out/                                                # Frozen dataset splits & baseline artifacts (tracked in Git)
│   ├── train.csv                                       # 11,281 signals (7,047 stars)
│   ├── val.csv                                         # 2,219 signals (1,410 stars)
│   ├── test.csv                                        # 2,237 signals (1,408 stars, blind evaluation only)
│   ├── feature_list.txt                                # 24 final physical & engineered feature names
│   └── class_balance.png                               # Ground-truth class imbalance plot (3.37:1)
├── Main_Workspace_Vetting_Kepler_Transit_Signals.ipynb # Primary end-to-end Colab notebook (Sections 0–6.3c)
├── prepare_data.py                                     # Standalone CLI script for DR24 cleaning & grouped splitting
├── .gitignore                                          # Ignores raw catalogs/FITS/data/ while tracking out/*.csv
└── README.md                                           # Launch guide, workflow, notebook map & file layout
```

> **Runtime Artifacts Stored in Google Drive (`DATA_DIR`):** Large raw files (`q1_q17_dr24_tce.csv`), cached light-curve arrays (`cnn_lightcurves_cache.npz`), model weights (`astronet_1dcnn_best.pt`), prediction exports (`cnn_val_preds.csv`, `cnn_test_preds.csv`), and generated benchmark figures/CSVs are written to the team's shared Google Drive rather than committed to Git.

# Trial Minimisation in EEG: Subject Independent Learning Curves for Six ERP Components under a Matched Protocol

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![MNE-Python](https://img.shields.io/badge/MNE--Python-1.6+-00a087.svg)](https://mne.tools/)
[![Manuscript](https://img.shields.io/badge/Manuscript-in%20preparation-lightgrey.svg)]()

> Code and results for the manuscript:  
> **"Trial Minimisation in EEG: Subject Independent Learning Curves for Six ERP Components under a Matched Protocol"**  
> *Saurabh Kumar Verma, Aditi Vinodkumar Nair, Chirag Srivastava, Shridevi S (corresponding author), and Harish Gunasekaran.*  
> Centre for Neuroinformatics, Vellore Institute of Technology, Chennai, India.  
> *H. Gunasekaran is also with Specs SAS (BCI), Snap Inc., Paris, France.*

---

## Scope of the study

**One sentence:** we measure how many training trials, pooled from other subjects, five models need before they classify single trials from a new subject above chance, on six ERP CORE components (N400, ERN, N170, P3, N2pc, MMN) under one leave-one-subject-out (LOSO) protocol.

| Item | What the manuscript reports |
|:---|:---|
| Dataset | ERP CORE only (Kappenman et al., 2021): 40 participants, 35 to 40 usable per component |
| Components analysed | N400, ERN, N170, P3, N2pc, MMN (LRP is excluded) |
| Task | Binary classification per component; chance balanced accuracy (BA) is 0.5 |
| Models | Random forest, XGBoost, graph attention network (GAT), 1D CNN, EEGNet |
| Trial counts N (pooled training trials) | RF, XGBoost, GAT: 5, 10, 20, 30, 50, 75, 100, 150, 200. 1D CNN, EEGNet: 20, 50, 100, 200 |
| Validation | LOSO; validation split by subject; normalisation fitted on training data only |
| Statistics | Subject bootstrap intervals, first N above chance, slopes per ln N, paired Wilcoxon tests with Holm correction, fold ledger |
| Exploratory | Neuro Fidelity Score (NFS) with a cross component null test. It failed the null, so it is reported as a negative result |

`ERN` here is a **stimulus locked** contrast between correct and error trials, not the response locked ERN of ERP CORE. ERN is therefore excluded from every NFS statement.

**Not part of the manuscript:** the OpenNeuro ds006018 and ds002680 pipelines, the SVM runs, full-trial deep-learning runs, the notebooks and the web platform. They were developed alongside this study, were not run under the matched protocol above, and their numbers must not be compared with the manuscript's results.

---

## Pipeline

```
ERP CORE raw EEG (40 participants, six components)
   |
   +-- Preprocessing: 0.1-40 Hz band pass, ICA fitted per recording, average reference,
   |                  epochs -200..800 ms, baseline -200..0 ms, reject > 100 uV
   |
   +-- Features (RF, XGBoost, GAT): 1,920 values = band power + PLV + wPLI + spectral entropy
   |
   +-- LOSO fold: one subject held out; N training trials pooled across the other subjects,
   |              drawn without replacement and stratified by class; seed fixed by fold and N
   |
   +-- Models: Random forest | XGBoost | GAT | 1D CNN | EEGNet
   |
   +-- Scoring: balanced accuracy on all trials of the held out subject
   |
   +-- Statistics and exploratory NFS
```

**Preprocessing and the held out subject.** ICA is fitted separately to every complete continuous recording, and this includes the held out subject's own recording. Labels are never used, and no unmixing parameters pass between subjects, but the method still needs a full recording of the new subject before classification. It is therefore **not** calibration free in the strict sense, and the N results describe how many *pooled labelled trials from other subjects* are needed.

**Labelled-data budget.** The GAT, 1D CNN and EEGNet also use up to 200 validation trials per fold for early stopping (these do not count towards N); random forest and XGBoost use none. The first N values for the three networks therefore look optimistic next to the tree models at small N.

---

## Data

ERP CORE (Kappenman et al., 2021) is public on the Open Science Framework. Raw files are not stored in this repository. Processed epochs and features can be rebuilt with the scripts in `code/`.

| Component | Subjects | Epochs (smaller / larger class) | Majority share | Held out subjects with one class |
|:---|:---:|:---:|:---:|:---:|
| N400 | 35 | 2,717 / 2,981 | 52% | 0 |
| ERN | 37 | 3,631 / 3,895 | 52% | 0 |
| N170 | 37 | 1,658 / 1,722 | 51% | 1 |
| P3 | 36 | 370 / 1,458 | 80% | 1 |
| N2pc | 36 | 4,624 / 4,654 | 50% | 0 |
| MMN | 40 | 5,316 / 20,933 | 80% | 0 |

Across the six components there are 221 subject and component sets, and each is one LOSO fold per N.

---

## Key results (all numbers are in `results/`)

Mean balanced accuracy at N = 200 / N = 20:

| Component | CNN 1D | EEGNet | GAT | RF | XGB |
|:---|:---:|:---:|:---:|:---:|:---:|
| N400 | 0.615 / 0.522 | 0.567 / 0.524 | 0.576 / 0.528 | 0.556 / 0.535 | 0.561 / 0.523 |
| ERN | 0.564 / 0.524 | 0.581 / 0.486 | 0.501 / 0.505 | 0.511 / 0.504 | 0.517 / 0.505 |
| N170 | 0.534 / 0.515 | 0.553 / 0.484 | 0.502 / 0.514 | 0.508 / 0.495 | 0.498 / 0.505 |
| P3 | 0.500 / 0.501 | 0.500 / 0.535 | 0.488 / 0.512 | 0.499 / 0.500 | 0.501 / 0.513 |
| N2pc | 0.498 / 0.495 | 0.494 / 0.507 | 0.499 / 0.488 | 0.498 / 0.504 | 0.496 / 0.503 |
| MMN | 0.500 / 0.500 | 0.502 / 0.503 | 0.498 / 0.502 | 0.500 / 0.500 | 0.502 / 0.499 |

- **No single minimum exists.** All five models decode the N400 above chance from 5 to 20 trials, but BA at N = 20 is only 0.52 to 0.535.
- The two deep networks separate correct from error trials (ERN contrast) from 20 to 50 trials and decode the N170 at N = 200.
- P3, N2pc and MMN stay at chance for every model, apart from a practically useless EEGNet result on MMN (BA 0.5025). There is **no positive control**, so these null results say more about the models and features than about the components.
- Slopes per ln N: 0.030 (CNN) and 0.017 (EEGNet) against 0.005 to 0.008 for the tree models. On P3 and MMN the deep networks predict the majority class because no class weights were used.
- Six of 30 paired N = 200 versus N = 20 tests survive Holm correction. Five of 60 model-pair tests survive, all on ERN.
- NFS failed the cross component null (own reference ranked first for 3 of 45 RF maps, 8 of 45 GAT maps and 9 of 40 XGBoost maps; 9, 9 and 8 are expected by chance). It does not measure fidelity to a component.

---

## Which file produces which table and figure

| Manuscript item | File in `results/` | Produced by |
|:---|:---|:---|
| Table 2 (fold accounting) | `fold_accounting.csv` | `code/analysis_v3.py` |
| Table 3, Fig. 4 (learning curves) | `learning_curves.csv` | `code/analysis_v3.py` |
| Table 4, Fig. 5 (first N above chance) | `first_N_above_chance.csv` | `code/analysis_v3.py` |
| Table 5, Fig. 6a (slopes) | `slope_ci.csv` | `code/analysis_v3.py` |
| Table 6, Fig. 6b (N = 200 versus N = 20) | `tests_N200_vs_N20.csv` | `code/analysis_v3.py` |
| Subjects per component (Section 2.1) | `subjects_per_component.csv` | counted from `per_fold/` |
| Model-pair tests (Section 3.3) | `tests_model_pairs.csv` | `code/analysis_v3.py` |
| Section 3.3, slopes over all six components | `per_fold/` | `code/sensitivity_slopes_all6.py` |
| Section 3.4 (raw accuracy, AUC) | `eeg_dl_v3.csv`, `eeg_mmn_dl_v3.csv`, `cnn_dl_v3.csv` | `code/run_dl_v3.py`, `code/run_dl_v4.py` (these write `dl_v3.csv`, copied into `results/` under the names shown) |
| Table 7 (NFS values) | `classical_v2.csv`, `gat_nfs_v2.csv` | `code/run_classical_nfs.py`, `code/run_gat_nfs.py` |
| Table 7, Fig. 7 (cross component null) | `nfs_null_v2.csv` | `code/cross_paradigm_null.py` |
| Per subject, per step accuracy | `per_fold/` | the training scripts above |
| NFS maps | `nfs_maps_classical/`, `nfs_maps_gat/` | the NFS scripts above |

Table 1 (subjects and epochs per component) is computed from the processed epoch files. `subjects_per_component.csv` lists which of sub-001 to sub-040 are absent from each component.

**Note on rerunning.** The training scripts write to their own output folders (`results_cls_v2/`, `results_gat_v3/`, `results_dl_v3*/`), and `code/analysis_v3.py` reads fold files from those folders. The CSVs in `results/` are the copies the manuscript was built from.

---

## Compute

The main experiments ran on an NVIDIA A100 GPU. The NFS reruns and later analyses ran on a CPU with seven threads.

---

## Pipeline faults found and fixed

Several faults raised no error and produced results that looked good, so every number was checked against the raw data before it was accepted. The faults that touch the reported results are described in Section 2.3 of the manuscript. The full development log is below.

<details>
<summary><b>Click to expand the development audit log (16 faults)</b></summary>

1. **Event-Code Identifier Mismatch (Preprocessing):** Trigger parser defaulted to sequential IDs, mislabeling 18/20 sampled trials in one paradigm. Resolved via explicit event dictionaries.
2. **Epoch-Concatenation Metadata Corruption (Preprocessing):** Sample-index metadata corrupted during sub-group merges. Fixed by explicitly re-indexing.
3. **Orphaned Stale Output Files (Preprocessing):** 1,261 un-migrated pre-fix files were silently reloaded. Detected via filesystem timestamp audit and purged.
4. **Keyword-Substring Token Collisions (Preprocessing):** Substring match (`"go"` in `"nogo"`, `"related"` in `"unrelated"`) collapsed N400 to a single class. Fixed via strict whole-token equality (`CONDITION_SPEC`).
5. **Duplicate Epoch Double-Counting (Preprocessing):** General trial files loaded alongside split condition files. Fixed by enforcing isolated condition paths.
6. **NFS 33 vs. 30 Channel-Count Mismatch (Stage 1 ML):** Reference topography contained 3 non-EEG EOG channels (`HEOG_left`, `HEOG_right`, `VEOG_lower`), silently zeroing NFS everywhere. An initial patch failed to regenerate outputs; isolated, re-fixed, and verified across both `results_stage4_classical_ml` and `results_stage4_gpu`.
7. **BFloat16 / NumPy Incompatibility (Deep Learning):** Inference in `torch.autocast(dtype=torch.bfloat16)` caused `TypeError: Got unsupported ScalarType BFloat16` when converting to NumPy arrays. Resolved with explicit float32 casting.
8. **BatchNorm / LOSO Statistics Drift (Deep Learning):** Running batch statistics learned over 9 subjects failed on the 10th unseen subject under LOSO, freezing validation balanced accuracy at 0.5000. Replaced with GroupNorm.
9. **Raw EEG Microvolt Amplitude Scale (Deep Learning - Root Cause):** Unnormalized raw EEG signals ($\sigma \approx 8 \times 10^{-6}$ V) produced vanishing gradients, causing frozen probabilities ($\sigma_{prob} = 0.000$). Resolved by fitting per-channel Z-score normalization strictly on train splits.
10. **Dataset Prefix Splitting Bug (Deep Learning):** `key.split("_", 1)` split `ERP_CORE_N400` into `ERP` and `CORE_N400`, failing all 7 ERP CORE paradigms. Fixed with explicit prefix matching (`ERP_CORE`, `DS006018`, `DS002680`).
11. **GAT Edge-Attribute Disconnection (GAT):** PLV/wPLI edge matrices were computed but omitted in `GATConv` calls. Wired via `edge_dim=4` into multi-head attention.
12. **GlobalMeanPool Spatial Degradation (GAT):** Averaging graph nodes destroyed spatial electrode signatures (isolated diagnostic showed baseline drop from 0.5548 to 0.5050). Documented and preserved in accordance with WBS specification.
13. **Unseeded Kernel Randomness (GAT):** Non-deterministic CUDA kernels yielded variable scores across restarts. Fixed by enforcing internal deterministic seeding inside `run_paradigm_step()`.
14. **Script Variable Scope & Ordering (GAT):** Output directories were referenced before initialization, breaking background detached executions. Resolved by restructuring script preamble.
15. **CUDA Device Enumeration Mismatch (Shared Infrastructure):** Discrepancy between system physical GPUs (8) and PyTorch-visible devices (7) crashed device queries. Mitigated via process-scoped `CUDA_VISIBLE_DEVICES`.
16. **Pseudo-Replication in ds002680 Statistical Testing (Validation):** Pooling subject $\times$ variant pairs treated 14 unique participants as 144 independent observations, artificially inflating significance ($p < 10^{-16}$). Corrected by subject-wise averaging ($N = 12$ independent subjects), confirming genuine fronto-central significance ($p = 0.003 - 0.006$).
</details>

---

## 🌐 Scientific Web Platform (`eeg_trial_minimization_web`)

The repository also contains a separate software platform for visualising trial-minimisation results, running inference and streaming EEG. It is **not part of the manuscript's experiments**, and its pages were built during development; the manuscript's results are those in `results/` (see above).

```
eeg_trial_minimization_web/
├── backend/                  FastAPI (Python 3.10-3.12) server
│   ├── api/                  REST endpoints (datasets, experiments, inference, streaming, health)
│   ├── adapters/             Hardware adapters (H100 BLE, NeuroCap 8-ch, Playback, Simulated)
│   ├── models/               PyTorch architectures (EEGNet, CNN-1D, Conditional WGAN-GP)
│   ├── services/             Experiment runners, streaming engines, model registry
│   └── tests/                Comprehensive pytest suite
├── frontend/                 React 18 + Vite + Tailwind CSS + TypeScript
│   ├── src/pages/            Interactive research pages:
│   │   ├── Overview.tsx              Executive summary & verified research benchmarks
│   │   ├── TrialMinimisation.tsx     Interactive trial reduction curves & boundary checks
│   │   ├── ModelComparison.tsx       Multi-paradigm accuracy & confusion matrix explorer
│   │   ├── GANAugmentation.tsx       1D WGAN-GP synthetic trial generator & FID auditor
│   │   ├── LiveEEG.tsx               60 FPS Canvas multi-channel oscilloscope
│   │   ├── HardwareConnections.tsx   BLE & Serial EEG cap manager (H100 BLE integration)
│   │   ├── EEGPreprocessing.tsx      Bandpass, ICA, and artifact visualizer
│   │   └── ResultsReports.tsx        Scientific export engine & PDF generation
│   └── tailwind.config.js    Modern academic dark-mode palette
└── run_platform.bat / .ps1   One-click Windows launcher for backend + frontend
```

### Launching the Web Platform

#### Option A: Quickstart Launcher (Windows)
```powershell
cd D:\erp_trial_min_backup_20260626\erp_trial_min\eeg_trial_minimization_web
.\run_platform.ps1
```

#### Option B: Manual Startup
```powershell
# 1. Backend (Terminal 1)
cd eeg_trial_minimization_web
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# 2. Frontend (Terminal 2)
cd eeg_trial_minimization_web\frontend
npm install
npm run dev
```
Open **`http://localhost:5173`** in your browser. The backend API documentation is available at **`http://localhost:8000/docs`**.

---

## Repository Layout

```
.
+-- code/                      Pipeline scripts (preprocessing, features, models, analysis)
+-- results/                   CSV summaries, fold accounting, per fold records, NFS maps
+-- results_stage4_classical_ml/  Classical ML run artefacts and logs
+-- results_gat/               GAT run artefacts
+-- notebooks/                 Exploratory notebooks (not part of the manuscript)
+-- preprocessing/             Batch preprocessing scan and evoked scripts
+-- eeg_trial_minimization_web/  Separate web platform (not part of the manuscript)
+-- requirements.txt           Python dependencies
+-- config.yaml                Project paths and configuration
```

---

## Reproduction

```bash
git clone https://github.com/saurabhkumarverma44/eeg-trial-minimization-ERP-CORE-OPENneuro-datasets-.git
cd eeg-trial-minimization-ERP-CORE-OPENneuro-datasets-
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python code/preprocessing_batch/run_erpcore_all.py          # ERP CORE only
python code/stage3_feature_extraction/run_stage3_all.py     # 1,920 features and trial subsampling
python code/run_classical_nfs.py                            # RF, XGBoost, NFS maps
python code/run_dl_v4.py                                    # 1D CNN, EEGNet
python code/run_gat_nfs.py                                  # GAT
python code/analysis_v3.py                                  # curves, first N, slopes, tests
python code/cross_paradigm_null.py                          # cross component null
```

The summary CSVs in `results/` are the files the manuscript tables were built from, so the manuscript can be checked without rerunning anything. A full rerun needs the raw ERP CORE data and a GPU for the deep models.

---

## Authors

- **Saurabh Kumar Verma**, Centre for Neuroinformatics, Vellore Institute of Technology, Chennai, India
- **Aditi Vinodkumar Nair**, Centre for Neuroinformatics, Vellore Institute of Technology, Chennai, India
- **Chirag Srivastava**, Centre for Neuroinformatics, Vellore Institute of Technology, Chennai, India
- **Shridevi S** *(corresponding author)*, Centre for Neuroinformatics, Vellore Institute of Technology, Chennai, India (`shridevi.s@vit.ac.in`)
- **Harish Gunasekaran**, Specs SAS (BCI), Snap Inc., Paris, France; Centre for Neuroinformatics, VIT, Chennai, India

*Citation (update the venue once the manuscript is accepted):*
```bibtex
@unpublished{verma2026trialminimisation,
  title={Trial Minimisation in EEG: Subject Independent Learning Curves for Six ERP Components under a Matched Protocol},
  author={Verma, Saurabh Kumar and Nair, Aditi Vinodkumar and Srivastava, Chirag and Shridevi, S. and Gunasekaran, Harish},
  note={Manuscript in preparation},
  year={2026}
}
```

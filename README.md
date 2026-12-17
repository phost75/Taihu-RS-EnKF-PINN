# Taihu-RS-EnKF-PINN v1.0

**Multi-Sensor Satellite Data Assimilation (Sentinel-2 + MODIS), Closed-Loop 3D Unstructured-Grid Ecological Modelling (`TaihuFVM`), and Physics-Informed Neural Surrogates (`Taihu-PINN`) for Lake Taihu Algal Bloom Forecasting**

[![License: MIT + CC BY-NC 4.0](https://img.shields.io/badge/License-MIT%20(Code)%20%2B%20CC%20BY--NC%204.0%20(DLL)-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](requirements.txt)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-orange.svg)](requirements.txt)
[![Platform](https://img.shields.io/badge/Engine-Windows%20x64%20DLL%20(C--ABI)-lightgrey.svg)](bin/README_BINARIES.md)

---

## Software Availability Metadata (*Environmental Modelling & Software*)

| Field | Specification |
| :--- | :--- |
| **Name of software** | `Taihu-RS-EnKF-PINN v1.0` (integrating compiled 3D `TaihuFVM` engine `taihuwarnfvm.dll`) |
| **Developer & Contact** | Tao Han (`Than@niglas.ac.cn`), Nanjing Institute of Geography and Limnology, Chinese Academy of Sciences (NIGLAS-CAS) |
| **Year first available** | 2026 |
| **Hardware required** | Standard 64-bit workstation (≥ 16 GB RAM; standard CPU sufficient, GPU optional) |
| **Software required** | Windows 10/11 (64-bit) for compiled `bin/taihuwarnfvm.dll` execution (no Fortran compiler or Intel oneAPI required); Python ≥ 3.10, PyTorch ≥ 2.2, NumPy, SciPy, Pandas, Scikit-learn, Rasterio, Google Earth Engine API (cross-platform for PINN, LETKF, GEE, and verification modules) |
| **Program languages** | Python, PyTorch, JavaScript (Google Earth Engine), compiled 64-bit C-ABI binary (`taihuwarnfvm.dll`) |
| **Program size** | ~3.8 MB (open scripts + compiled 3D DLL, OpenMP runtime, Lake Taihu mesh, and summary metrics) |
| **Availability & Cost** | Free for academic and research use (`https://github.com/phost75/Taihu-RS-EnKF-PINN`). Open-source Python/PyTorch/GEE codebase under **MIT License**; compiled `bin/taihuwarnfvm.dll` distributed as academic freeware binary under **CC BY-NC 4.0** (Fortran source withheld for institutional IP protection; full executable reproducibility via open C-ABI `ctypes` + bit-exact `TAIHUFVM_RST_V01` checkpoint codec). |

---

## Architecture Overview

`Taihu-RS-EnKF-PINN` implements an end-to-end closed-loop aquatic ecological digital twin across four modular layers:

1. **Cloud Multi-Sensor Retrieval (`gee/`, `scripts/01_extract_s2_modis_era5.py`)**:
   - Ingests Copernicus Sentinel-2A/B/C MSI Level-2A (`20 m`, Baseline ≥ 04.00), NASA MODIS Collection 6.1 `MCD43A4` (`500 m` daily BRDF reflectance) and `MOD11A1` (`1 km` daytime LSWT), and ECMWF `ERA5-Land` hourly meteorological forcing via Google Earth Engine / Planetary Computer STAC.
   - Implements shoreline-distance scale-aware MODIS representation error modeling:
     `sigma_MOD(d_shore) = 0.289 + 0.180 * exp(-d_shore / 2.5 km)` vs. `sigma_S2 = 0.18`.
2. **Bit-Exact 3D Finite-Volume Coupling & LETKF (`bin/`, `scripts/taihufvm_letkf_core.py`, `scripts/02a_fvm_worker.py`, `scripts/02b_run_3d_taihufvm_letkf.py`)**:
   - Couples Python directly to the compiled 3D unstructured-grid `TaihuFVM` engine (`bin/taihuwarnfvm.dll`; 2,588 nodes, 4,812 triangular elements, 5 terrain-following sigma-layers, 8 WQM states, 2 suspended sediment classes, coupled wind-wave resuspension).
   - `TaihuRestartCodec` reads and injects 3D log-anamorphosis LETKF updates (`Gaspari-Cohn L_h = 8 km`) into `13.09 MB` `TAIHUFVM_RST_V01` binary checkpoints with `< 1e-16` round-trip accuracy, updating surface/subsurface Chl-a, TSS, LSWT, and unobserved 3D `IP`, `NH4+-N`, `NO3--N`, and `DO`.
3. **Autograd ADR-Bio Physics-Informed Neural Surrogate (`scripts/03_train_pinn_and_rapid_enkf.py`)**:
   - Continuous-space Residual Fourier-Feature PyTorch operator (`Taihu-PINN`) enforcing exact 2D advection–diffusion–reaction PDE residuals via `torch.autograd.grad` (`lambda_PDE = 0.20`), cutting PDE residuals by **47.8%** and delivering a **~4,770×** runtime speedup (`10.7 ms/day` vs. `51.1 s/day` 3D Fortran).
   - Drives a 32-member scale-aware stochastic LETKF across 70 operational days (2024 & 2025).
4. **Operational Probabilistic & Five-Intake Early-Warning Evaluation (`scripts/04_evaluate_skill_and_intakes.py`, `scripts/05_generate_figures.py`)**:
   - Scores 1-to-7-day lake-wide and five municipal drinking-water intake forecasts (`I1_Mashan`, `I2_Shazhu`, `I3_Zhushan`, `I4_Yixing`, `I5_Xidong`) using RMSE, CRPS, Spread–Skill Ratio (SSR), BSS, ROC-AUC, CSI, POD, FAR, and PSS.

---

## Repository Structure

```text
Taihu-RS-EnKF-PINN/
├── bin/                                  # Compiled Windows x64 TaihuFVM engine (CC BY-NC 4.0, NO Fortran source)
│   ├── taihuwarnfvm.dll                  # Precompiled 3D hydrodynamic–sediment–WQM solver (C-ABI)
│   ├── libiomp5md.dll                    # Intel OpenMP runtime library (standalone, no oneAPI needed)
│   ├── README_BINARIES.md                # Full exported C-ABI symbol documentation
│   └── file/
│       ├── modeldata                     # Lake Taihu 2,588-node / 4,812-element unstructured mesh & parameters
│       └── river.dat                     # Five major tributary inflow/outflow boundaries
├── scripts/                              # Open-source Python assimilation, PINN & evaluation code (MIT)
│   ├── taihufvm_letkf_core.py            # Bit-exact TAIHUFVM_RST_V01 codec & 3D log-anamorphosis LETKF
│   ├── 01_extract_s2_modis_era5.py       # Cloud Sentinel-2 / MODIS / ERA5-Land retrieval & cross-calibration
│   ├── 02a_fvm_worker.py                 # Process-isolated compiled 3D TaihuFVM worker (portable bin/ loader)
│   ├── 02b_run_3d_taihufvm_letkf.py      # 10-member 3D physical ensemble & closed-loop 3D OSE orchestrator
│   ├── 03_train_pinn_and_rapid_enkf.py   # PyTorch autograd Taihu-PINN training, ablation & 32-member LETKF
│   ├── 04_evaluate_skill_and_intakes.py  # 1–7 d probabilistic skill & 5-intake early-warning verification
│   └── 05_generate_figures.py            # Publication figure generation (Figs. 1–8 & Graphical Abstract)
├── gee/                                  # Google Earth Engine cloud retrieval scripts (MIT)
│   ├── gee_sentinel2_modis_rt_taihu.js   # GEE Code Editor JavaScript pipeline
│   └── gee_sentinel2_modis_rt_taihu.py   # GEE Python API batch export pipeline
├── examples/
│   └── verify_binary_and_pinn_demo.py    # 10-second reviewer smoke test (DLL + Restart Codec + Autograd PINN)
├── data_summary/                         # Verified JSON/CSV benchmark metrics corresponding to Tables 1–5
├── LICENSE                               # Dual license (MIT for open scripts + CC BY-NC 4.0 for bin/)
├── requirements.txt                      # Python environment dependencies
└── README.md
```

---

## Quick Verification (< 10 Seconds)

To verify both the standalone compiled 3D `TaihuFVM` binary (`bin/taihuwarnfvm.dll`, `TAIHUFVM_RST_V01` bit-exact checkpoint injection) and the PyTorch automatic-differentiation `Taihu-PINN` operator immediately after cloning:

```bash
pip install -r requirements.txt
python examples/verify_binary_and_pinn_demo.py
```

Expected output confirms:
- Standalone loading of `bin/taihuwarnfvm.dll` without Intel oneAPI (`2,588` nodes, `4,812` elements, `5` sigma-layers);
- Bit-exact `TAIHUFVM_RST_V01` (`13.09 MB`) round-trip discrepancy `< 1e-16` and stable post-injection 3D integration;
- Sub-15 ms PyTorch `Taihu-PINN` forward inference over 2,588 nodes with exact `torch.autograd.grad` gradients and Laplacians.

---

## Full End-to-End Reproduction Pipeline

```bash
# 1. Retrieve & cross-calibrate Sentinel-2A/B/C, MODIS MCD43A4/MOD11A1, and ERA5-Land
python scripts/01_extract_s2_modis_era5.py

# 2. Execute 10-member 3D TaihuFVM physical ensemble & 6 closed-loop 3D LETKF OSEs
python scripts/02b_run_3d_taihufvm_letkf.py

# 3. Train PyTorch autograd Taihu-PINN (lambda_PDE ablation) & run 70-day 32-member LETKF
python scripts/03_train_pinn_and_rapid_enkf.py

# 4. Compute deterministic, probabilistic (CRPS/SSR/BSS), and 5-intake warning metrics
python scripts/04_evaluate_skill_and_intakes.py

# 5. Reproduce Figs. 1-8 and Graphical Abstract
python scripts/05_generate_figures.py
```

---

## Citation

If you use `Taihu-RS-EnKF-PINN` or the compiled `taihuwarnfvm.dll` engine in academic work, please cite:

> Han, T., Cai, J., Zhuang, W., Yang, Z., Zhu, G. (2026). *Assimilating Multi-Sensor Sentinel-2 and MODIS Observations into a 3D Unstructured-Grid Ecological Model via Ensemble Kalman Filtering and Physics-Informed Neural Surrogates for Lake Taihu Algal Bloom Forecasting*. Submitted to *Environmental Modelling & Software*. Repository: https://github.com/phost75/Taihu-RS-EnKF-PINN

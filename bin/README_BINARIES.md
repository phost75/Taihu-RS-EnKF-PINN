# Compiled 3D `TaihuFVM` Simulation Engine (`bin/`)

This directory provides the precompiled 64-bit Windows C-ABI simulation engine used for closed-loop 3D data assimilation in **Taihu-RS-EnKF-PINN v1.0** without requiring a Fortran compiler or Intel oneAPI installation.

## Contents

| File | Size | Purpose |
| :--- | :---: | :--- |
| `taihuwarnfvm.dll` | ~1.89 MB | Compiled Windows x64 C-ABI 3D unstructured-grid finite-volume hydrodynamic, wind-wave sediment, and 8-state water-quality engine (`TaihuFVM`; 2,588 nodes, 4,812 elements, 5 sigma-layers) |
| `libiomp5md.dll` | ~1.62 MB | Intel OpenMP runtime library required by `taihuwarnfvm.dll` |
| `file/modeldata` | ~144 KB | Lake Taihu unstructured finite-volume mesh geometry and default ecological parameters |
| `file/river.dat` | ~0.9 KB | Five major tributary inflow/outflow boundary definitions |

## Exported C-ABI Entry Points (`ctypes` Interface)

| Symbol | Signature | Description |
| :--- | :--- | :--- |
| `Initialize()` / `Uninitialize()` | `void ()` | Allocate mesh/state arrays from `file/modeldata` & `file/river.dat` / release memory |
| `RunSteps(n)` | `void (int)` | Advance 3D baroclinic hydrodynamic–sediment–WQM solver by `n` steps (60 s/step; 1,440 steps = 1 day) |
| `SetNumThreads(n)` | `void (int)` | Set OpenMP thread count |
| `SetAllModuleSwitches(wqm, bio, sed, lag, ice, age)` | `void (6*int)` | Toggle water-quality, sediment/wave, and auxiliary physical modules |
| `SetTaihuCouplingSwitches(wave_sed, kd_sed, ben_nut)` | `void (3*int)` | Toggle wave–sediment, turbidity–light (`Kd`), and benthic nutrient couplings |
| `SetWindForcingOverride(flag, spd, dir)` | `void (int, double, double)` | Override spatially uniform wind speed (m/s) and direction (deg) |
| `SetSpatialWindField(flag, u_elem, v_elem)` | `void (int, double*, double*)` | Inject element-wise 2D wind field (4,812 elements) |
| `ResetTemperature(t_c)` / `SetBioThermalParams(t_opt, beta)` | `void (double[, double])` | Set water temperature (°C) and algal thermal-optimum parameters |
| `SetRiverDischarge(rid, q_m3s)` | `void (int, double)` | Perturb tributary discharge (m³/s) for ensemble spin-up |
| `GetOutputData(ua, va, chla)` / `GetWQMData(idx, arr)` | `void (...)` | Read 2D depth-averaged velocities and 8 water-quality variables |
| `GetSedData(cls, conc, bed)` / `GetLightAttenuationData(kd)` | `void (...)` | Read mud/sand suspended concentrations and underwater light attenuation `Kd` |
| `SaveRestart(path, err)` / `LoadRestart(path, err)` | `void (const char*, int*)` | Write/read bit-exact 13.09 MB `TAIHUFVM_RST_V01` 3D state checkpoints |

## Licensing Notice

Core Fortran source code (`taihufvmtecNew`) is withheld for institutional intellectual-property protection. Compiled binaries in `bin/` are distributed free of charge for non-commercial academic research, education, and peer-review verification under **CC BY-NC 4.0** (see root [`LICENSE`](../LICENSE)).

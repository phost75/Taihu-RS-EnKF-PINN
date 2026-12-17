# -*- coding: utf-8 -*-
"""
Step 2a: Process-isolated compiled 3D TaihuFVM Fortran worker supporting:
  Mode 'ensemble_spinup': Perturbed 3D physics run (spatial wind, bio thermal params,
                          river discharge, initial 3D WQM/SED perturbations) saving
                          final 3D restart state for background covariance Pb_3D.
  Mode 'closed_loop_da' : Multi-day 3D closed-loop run driven by real 3-hourly ERA5-Land
                          forcing with sequential 3D Localized EnKF (LETKF) state injection
                          via bit-exact SaveRestart -> Python LETKF -> LoadRestart!

Records BOTH pre-update forecast states (for leak-free forecast-skill validation) AND
post-update analysis states + full 2,588-node hydrodynamics (ua, va, depth) for PINN training.
"""
import os
import sys
import json
import time
import shutil
import struct
import ctypes
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
BIN_DIR = os.environ.get("TAIHUFVM_BIN_DIR", os.path.join(REPO_ROOT, "bin"))
SRC_FVM_DIR = BIN_DIR
DLL_PATH = os.path.join(BIN_DIR, "taihuwarnfvm.dll")
sys.path.insert(0, SCRIPT_DIR)

from taihufvm_letkf_core import TaihuRestartCodec, assimilate_3d_state_enkf

NUMND = 2588
NUMNE = 4812
KB = 5


def setup_run_dir(run_dir, n_days_sim=20):
    fdir = os.path.join(run_dir, "file")
    os.makedirs(fdir, exist_ok=True)
    src_fdir = os.path.join(SRC_FVM_DIR, "file")
    for fn in os.listdir(src_fdir):
        sp = os.path.join(src_fdir, fn)
        dp = os.path.join(fdir, fn)
        if os.path.isfile(sp) and fn != "modeldata" and not os.path.exists(dp):
            shutil.copy2(sp, dp)
    # Repack file/modeldata with extended duration (25 days = 36,000 steps) so RunSteps NEVER hits numsteps early!
    with open(os.path.join(src_fdir, "modeldata"), "rb") as f:
        raw_md = f.read()
    mesh_hdr = raw_md[:139128]
    # Exact parameter block matching compiled TaihuFVM binary parameter layout (identical to Taihu_CompoundStormHW_EST)
    fnut = [-1791.3, 287.02, 4.6478, -0.5501]
    ft = [-0.0002, 0.0067, -0.0488, -0.1498]
    flight = [0.0167, 0.3667]
    fc = [-0.0102, 0.2267]
    buf = bytearray()
    buf += struct.pack("<4d4d2d2d", *(fnut + ft + flight + fc))
    buf += struct.pack("<did", 1.0, 1, 0.5)
    buf += struct.pack("<i", 0)
    buf += struct.pack("<5d", 0.95, 0.80, 0.60, 0.45, 0.30)
    buf += struct.pack("<d", 20.0)
    for row in [(2.0, 1.0, 1.0), (3.1, 0.9, 0.9), (4.2, 0.7, 0.8), (5.5, 0.4, 0.7), (10.0, 0.2, 0.0)]:
        buf += struct.pack("<3d", *row)
    for row in [(0.6, 80.0), (0.4, 50.0), (0.2, 30.0)]:
        buf += struct.pack("<2d", *row)
    buf += struct.pack("<3d", 60.0, 40.0, 30.0)
    # 25-day window (2024-08-01 00:00 -> 2024-08-26 00:00 = 36,000 steps > any 10-15 day campaign)
    buf += struct.pack("<4i4i", 2024, 8, 1, 0, 2024, 8, 26, 0)
    # 5 dummy valid Lake Taihu initial stations (overwritten by Day 0 baseline/assimilation immediately)
    buf += struct.pack("<i", 5)
    for lon, lat in [(120.12, 31.42), (120.28, 31.42), (120.02, 31.26), (120.18, 31.22), (120.25, 31.08)]:
        xx = (96.526 * lon - 11573.0) * 1000.0
        yy = (111.94 * lat - 3462.9) * 1000.0
        buf += struct.pack("<4d", xx, yy, 24.0, 0.035)
    # 25*24 = 600 hourly ext_rows (forcing overridden every 3h via SetWindForcingOverride & ResetTemperature)
    n_ext = 600
    buf += struct.pack("<i", n_ext)
    for _ in range(n_ext):
        buf += struct.pack("<ddid", 135.0, 3.2, 1, 29.0)
    with open(os.path.join(fdir, "modeldata"), "wb") as f:
        f.write(mesh_hdr + bytes(buf))


def load_dll(run_dir):
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(BIN_DIR)
    os.chdir(run_dir)
    dll = ctypes.CDLL(DLL_PATH)
    c_i, c_d, c_s = ctypes.c_int, ctypes.c_double, ctypes.c_char_p
    p_i, p_d = ctypes.POINTER(c_i), ctypes.POINTER(c_d)
    dll.Initialize.argtypes = []
    dll.Uninitialize.argtypes = []
    dll.RunSteps.argtypes = [c_i]
    dll.SetNumThreads.argtypes = [c_i]
    dll.SetAllModuleSwitches.argtypes = [c_i] * 6
    dll.SetTaihuCouplingSwitches.argtypes = [c_i] * 3
    dll.SetRiverAgeSwitches.argtypes = [c_i] * 2
    dll.SetTemperatureSwitch.argtypes = [c_i]
    dll.ResetTemperature.argtypes = [c_d]
    dll.SetWindForcingOverride.argtypes = [c_i, c_d, c_d]
    dll.SetSpatialWindField.argtypes = [c_i, p_d, p_d]
    dll.SetBioThermalParams.argtypes = [c_d, c_d]
    dll.SetRiverDischarge.argtypes = [c_i, c_d]
    dll.GetOutputData.argtypes = [p_d, p_d, p_d]
    dll.GetWQMData.argtypes = [c_i, p_d]
    dll.GetSedData.argtypes = [c_i, p_d, p_d]
    dll.GetWaveData.argtypes = [p_d, p_d, p_d, p_d]
    dll.GetLightAttenuationData.argtypes = [p_d]
    dll.GetBenthicNutrientFlux.argtypes = [p_d, p_d]
    dll.SaveRestart.argtypes = [c_s, p_i]
    dll.LoadRestart.argtypes = [c_s, p_i]
    return dll


def read_snapshot(dll):
    p_d = ctypes.POINTER(ctypes.c_double)
    ua = np.zeros(NUMNE, dtype=np.float64)
    va = np.zeros(NUMNE, dtype=np.float64)
    wqm_def = np.zeros(NUMND, dtype=np.float64)
    do_a = np.zeros(NUMND, dtype=np.float64)
    phy = np.zeros(NUMND, dtype=np.float64)
    nh4 = np.zeros(NUMND, dtype=np.float64)
    no3 = np.zeros(NUMND, dtype=np.float64)
    ip = np.zeros(NUMND, dtype=np.float64)
    mud = np.zeros(NUMND, dtype=np.float64)
    sand = np.zeros(NUMND, dtype=np.float64)
    bed = np.zeros(NUMND, dtype=np.float64)
    kd = np.zeros(NUMND, dtype=np.float64)
    hs = np.zeros(NUMND, dtype=np.float64)
    tp = np.zeros(NUMND, dtype=np.float64)
    tw = np.zeros(NUMND, dtype=np.float64)
    tt = np.zeros(NUMND, dtype=np.float64)
    fnh4 = np.zeros(NUMND, dtype=np.float64)
    fip = np.zeros(NUMND, dtype=np.float64)

    dll.GetOutputData(ua.ctypes.data_as(p_d), va.ctypes.data_as(p_d), wqm_def.ctypes.data_as(p_d))
    dll.GetWQMData(1, do_a.ctypes.data_as(p_d))
    dll.GetWQMData(3, phy.ctypes.data_as(p_d))
    dll.GetWQMData(4, nh4.ctypes.data_as(p_d))
    dll.GetWQMData(5, no3.ctypes.data_as(p_d))
    dll.GetWQMData(7, ip.ctypes.data_as(p_d))
    dll.GetSedData(1, mud.ctypes.data_as(p_d), bed.ctypes.data_as(p_d))
    dll.GetSedData(2, sand.ctypes.data_as(p_d), bed.ctypes.data_as(p_d))
    dll.GetLightAttenuationData(kd.ctypes.data_as(p_d))
    dll.GetWaveData(hs.ctypes.data_as(p_d), tp.ctypes.data_as(p_d),
                    tw.ctypes.data_as(p_d), tt.ctypes.data_as(p_d))
    dll.GetBenthicNutrientFlux(fnh4.ctypes.data_as(p_d), fip.ctypes.data_as(p_d))
    return {
        "ua": ua.astype(np.float32),
        "va": va.astype(np.float32),
        "chla": (phy * 20.0).astype(np.float32),
        "tss": ((mud + sand) * 1000.0).astype(np.float32),
        "ip": ip.astype(np.float32),
        "nh4": nh4.astype(np.float32),
        "no3": no3.astype(np.float32),
        "do": do_a.astype(np.float32),
        "kd": kd.astype(np.float32),
        "taub": tt.astype(np.float32),
        "fip": fip.astype(np.float32),
    }


def apply_smooth_perturbation(rst_path, seed, node_xy_km, chla_init_mean=None):
    """Inject spatially correlated smooth 3D initial-condition perturbations into a restart file."""
    rng = np.random.default_rng(seed)
    codec = TaihuRestartCodec(rst_path)
    wqm = codec.get_wqm()
    sed = codec.get_sed()
    t1 = codec.get_t1()

    # Smooth 2D Gaussian-RBF random field across Lake Taihu (correlation scale ~12 km)
    x = node_xy_km[:, 0]
    y = node_xy_km[:, 1]
    def smooth_field(std_val):
        f = np.zeros(NUMND, dtype=np.float64)
        for _ in range(12):
            cx = rng.uniform(x.min(), x.max())
            cy = rng.uniform(y.min(), y.max())
            amp = rng.normal(0.0, 1.0)
            L = rng.uniform(8.0, 18.0)
            f += amp * np.exp(-0.5 * ((x - cx)**2 + (y - cy)**2) / (L**2))
        f = (f - f.mean()) / max(f.std(), 1e-6)
        return f * std_val

    # Set baseline spatial Chl-a if provided, then perturb
    if chla_init_mean is not None:
        base_c = np.clip(chla_init_mean, 3.0, 260.0)
        for k in range(KB):
            wqm[1:, k, 2] = base_c / 20.0

    # Correlated perturbations across Chl-a, TSS, IP, NH4, NO3, T
    f_phy = smooth_field(0.35)
    f_tss = smooth_field(0.30)
    f_nut = 0.55 * f_phy + smooth_field(0.22)
    f_tmp = smooth_field(0.85)
    for k in range(KB):
        wqm[1:, k, 2] = np.clip(wqm[1:, k, 2] * np.exp(f_phy), 0.1, 16.0)
        wqm[1:, k, 6] = np.clip(wqm[1:, k, 6] * np.exp(f_nut), 0.005, 0.22)
        wqm[1:, k, 3] = np.clip(wqm[1:, k, 3] * np.exp(0.7 * f_nut), 0.03, 2.0)
        wqm[1:, k, 4] = np.clip(wqm[1:, k, 4] * np.exp(0.5 * f_nut), 0.10, 4.0)
        sed[1:, k, 0] = np.clip(sed[1:, k, 0] * np.exp(f_tss), 0.002, 0.30)
        sed[1:, k, 1] = np.clip(sed[1:, k, 1] * np.exp(f_tss), 0.0005, 0.10)
        t1[1:, k] = np.clip(t1[1:, k] + f_tmp, 12.0, 38.0)

    codec.set_wqm(wqm)
    codec.set_sed(sed)
    codec.set_t1(t1)
    codec.save(rst_path)


def run_ensemble_spinup(cfg):
    t0 = time.time()
    run_dir = cfg["run_dir"]
    setup_run_dir(run_dir)
    dll = load_dll(run_dir)
    p_d = ctypes.POINTER(ctypes.c_double)
    c_i = ctypes.c_int

    dll.SetNumThreads(int(cfg.get("threads", 1)))
    dll.SetAllModuleSwitches(1, 0, 1, 0, 0, 0)
    dll.SetTaihuCouplingSwitches(1, 1, 1)
    dll.SetRiverAgeSwitches(1, 0)
    dll.SetTemperatureSwitch(0)

    ws_base = float(cfg["wind_spd_init"])
    wd_base = float(cfg["wind_dir_init"])
    wt_base = float(cfg["wtemp_init"])
    dll.SetWindForcingOverride(1, ws_base, wd_base)
    dll.Initialize()
    dll.ResetTemperature(wt_base)

    # Save initial restart, inject spatially correlated initial perturbation, reload!
    rst_path = os.path.join(run_dir, "ens_mem.rst")
    err = c_i(0)
    dll.SaveRestart(rst_path.encode("ascii"), ctypes.byref(err))
    assert err.value == 0
    node_xy_km = np.array(cfg["node_xy_km"], dtype=np.float64)
    chla_init = np.array(cfg["chla_init"], dtype=np.float64) if cfg.get("chla_init") is not None else None
    apply_smooth_perturbation(rst_path, int(cfg["seed"]), node_xy_km, chla_init_mean=chla_init)
    dll.LoadRestart(rst_path.encode("ascii"), ctypes.byref(err))
    assert err.value == 0

    # Apply physical parameter & forcing perturbations unique to this ensemble member
    rng = np.random.default_rng(int(cfg["seed"]) + 1000)
    t_opt = float(np.clip(28.0 + rng.normal(0.0, 1.8), 23.0, 33.0))
    beta_t = float(np.clip(0.004 + rng.normal(0.0, 0.0008), 0.002, 0.0065))
    dll.SetBioThermalParams(t_opt, beta_t)
    q_mult = float(np.clip(1.0 + rng.normal(0.0, 0.28), 0.4, 1.8))
    for rid in range(1, 6):
        dll.SetRiverDischarge(rid, 21.0 * q_mult)

    # Run spinup blocks (e.g., 1.5 days = 12 blocks of 3h) with perturbed 2D spatial wind
    ws_sched = cfg["wind_spd_3h"]
    wd_sched = cfg["wind_dir_3h"]
    wt_sched = cfg["wtemp_3h"]
    spd_fac = float(np.clip(1.0 + rng.normal(0.0, 0.22), 0.55, 1.55))
    dir_off = float(rng.normal(0.0, 20.0))
    u_grad = rng.normal(0.0, 0.5, size=NUMNE)
    v_grad = rng.normal(0.0, 0.5, size=NUMNE)

    for b in range(len(ws_sched)):
        ws = max(0.5, float(ws_sched[b]) * spd_fac)
        wd = (float(wd_sched[b]) + dir_off) % 360.0
        rad = np.deg2rad(270.0 - wd)
        ue = np.ascontiguousarray(ws * np.cos(rad) + u_grad, dtype=np.float64)
        ve = np.ascontiguousarray(ws * np.sin(rad) + v_grad, dtype=np.float64)
        dll.SetSpatialWindField(1, ue.ctypes.data_as(p_d), ve.ctypes.data_as(p_d))
        dll.ResetTemperature(float(wt_sched[b]) + float(rng.normal(0.0, 0.6)))
        dll.RunSteps(180)  # 3h

    dll.SaveRestart(rst_path.encode("ascii"), ctypes.byref(err))
    assert err.value == 0
    codec = TaihuRestartCodec(rst_path)
    wqm = codec.get_wqm()[1:]      # (2588, 5, 8)
    sed = codec.get_sed()[1:]      # (2588, 5, 2)
    t1 = codec.get_t1()[1:]        # (2588, 5)
    dll.Uninitialize()

    np.savez_compressed(
        cfg["out_npz"],
        log_chla=np.log1p(np.clip(wqm[:, :, 2] * 20.0, 0.5, 400.0)).astype(np.float32),
        log_tss=np.log1p(np.clip((sed[:, :, 0] + sed[:, :, 1]) * 1000.0, 1.0, 500.0)).astype(np.float32),
        t_water=t1.astype(np.float32),
        ip=wqm[:, :, 6].astype(np.float32),
        nh4=wqm[:, :, 3].astype(np.float32),
        no3=wqm[:, :, 4].astype(np.float32),
        do=wqm[:, :, 0].astype(np.float32),
    )
    print(f"[EnsMem seed={cfg['seed']}] Done in {time.time()-t0:.1f}s -> {os.path.basename(cfg['out_npz'])}", flush=True)


def run_closed_loop_da(cfg):
    t0 = time.time()
    run_dir = cfg["run_dir"]
    setup_run_dir(run_dir)
    dll = load_dll(run_dir)
    c_i = ctypes.c_int

    dll.SetNumThreads(int(cfg.get("threads", 1)))
    dll.SetAllModuleSwitches(1, 0, 1, 0, 0, 0)
    dll.SetTaihuCouplingSwitches(1, 1, 1)
    dll.SetRiverAgeSwitches(1, 0)
    dll.SetTemperatureSwitch(0)

    dates = cfg["dates"]           # List of YYYY-MM-DD (length N_days + 1, day 0 .. N_days)
    ws_3h = cfg["wind_spd_3h"]     # length N_days * 8
    wd_3h = cfg["wind_dir_3h"]
    wt_3h = cfg["wtemp_3h"]

    dll.SetWindForcingOverride(1, float(ws_3h[0]), float(wd_3h[0]))
    dll.Initialize()
    dll.ResetTemperature(float(wt_3h[0]))

    # Load precomputed 3D physical background covariance & observation archives
    cov_z = np.load(cfg["cov_npz"])
    cov_info = {k: cov_z[k] for k in cov_z.files}
    s2_z = np.load(cfg["s2_npz"])
    mod_z = np.load(cfg["mod_npz"])
    map_z = np.load(cfg["map_npz"])
    active_nodes = map_z["node_active"].astype(bool)

    mode = cfg["da_mode"]          # 'OL', 'DA_MOD', 'DA_S2', 'DA_S2MOD'
    cmp_id = cfg["campaign_id"]
    sig_s2_c = float(cfg.get("sigma_s2_chla", 0.22))
    sig_s2_t = float(cfg.get("sigma_s2_tss", 0.25))
    sig_mod_c = float(cfg.get("sigma_mod_chla", 0.38))
    sig_mod_t = float(cfg.get("sigma_mod_tss", 0.40))
    sig_mod_w = float(cfg.get("sigma_mod_lswt", 1.50))

    rst_path = os.path.join(run_dir, f"{cfg['exp_id']}.rst")
    err = c_i(0)

    # Set clean realistic summer open-loop baseline initial field on Day 0 (prior to Day 0 assimilation!)
    dll.SaveRestart(rst_path.encode("ascii"), ctypes.byref(err))
    assert err.value == 0
    codec = TaihuRestartCodec(rst_path)
    wqm = codec.get_wqm()
    init_chla = np.array(cfg["init_chla_baseline"], dtype=np.float64)
    for k in range(KB):
        wqm[1:, k, 2] = np.clip(init_chla, 2.0, 260.0) / 20.0
    codec.set_wqm(wqm)
    codec.save(rst_path)
    dll.LoadRestart(rst_path.encode("ascii"), ctypes.byref(err))
    assert err.value == 0

    # Storage: daily forecast (BEFORE assimilation) & analysis (AFTER assimilation) fields for all 2,588 nodes
    n_days = len(dates) - 1
    fc_chla = np.zeros((n_days + 1, NUMND), dtype=np.float32)
    an_chla = np.zeros((n_days + 1, NUMND), dtype=np.float32)
    fc_tss = np.zeros((n_days + 1, NUMND), dtype=np.float32)
    an_tss = np.zeros((n_days + 1, NUMND), dtype=np.float32)
    an_ip = np.zeros((n_days + 1, NUMND), dtype=np.float32)
    an_nh4 = np.zeros((n_days + 1, NUMND), dtype=np.float32)
    an_no3 = np.zeros((n_days + 1, NUMND), dtype=np.float32)
    an_do = np.zeros((n_days + 1, NUMND), dtype=np.float32)
    an_kd = np.zeros((n_days + 1, NUMND), dtype=np.float32)
    an_taub = np.zeros((n_days + 1, NUMND), dtype=np.float32)
    an_fip = np.zeros((n_days + 1, NUMND), dtype=np.float32)
    an_ua = np.zeros((n_days + 1, NUMNE), dtype=np.float32)
    an_va = np.zeros((n_days + 1, NUMNE), dtype=np.float32)
    da_logs = []

    def do_assimilation_if_applicable(day_idx, dstr):
        snap_fc = read_snapshot(dll)
        fc_chla[day_idx] = snap_fc["chla"]
        fc_tss[day_idx] = snap_fc["tss"]

        key = f"{cmp_id}_{dstr}"
        has_s2 = f"chla_{key}" in s2_z.files
        has_mod = f"chla_{key}" in mod_z.files
        has_lswt = f"lswt_{key}" in mod_z.files

        assimilated = "NONE"
        diag = {}
        if mode != "OL":
            use_s2 = has_s2 and mode in ("DA_S2", "DA_S2MOD")
            use_mod = has_mod and (mode == "DA_MOD" or (mode == "DA_S2MOD" and not use_s2))
            use_lswt = has_lswt and mode in ("DA_MOD", "DA_S2MOD")
            if use_s2 or use_mod or use_lswt:
                dll.SaveRestart(rst_path.encode("ascii"), ctypes.byref(err))
                assert err.value == 0
                cod = TaihuRestartCodec(rst_path)
                if use_s2:
                    obs_c = s2_z[f"chla_{key}"].astype(np.float64)
                    obs_t = s2_z[f"tss_{key}"].astype(np.float64)
                    obs_w = mod_z[f"lswt_{key}"].astype(np.float64) if use_lswt else None
                    diag = assimilate_3d_state_enkf(
                        cod, cov_info, obs_chla=obs_c, obs_tss=obs_t, obs_lswt=obs_w,
                        sigma_chla=sig_s2_c, sigma_tss=sig_s2_t, sigma_lswt=sig_mod_w,
                        active_mask_nodes=active_nodes,
                    )
                    assimilated = "S2+LSWT" if use_lswt else "S2"
                elif use_mod:
                    obs_c = mod_z[f"chla_{key}"].astype(np.float64)
                    obs_t = mod_z[f"tss_{key}"].astype(np.float64)
                    obs_w = mod_z[f"lswt_{key}"].astype(np.float64) if use_lswt else None
                    diag = assimilate_3d_state_enkf(
                        cod, cov_info, obs_chla=obs_c, obs_tss=obs_t, obs_lswt=obs_w,
                        sigma_chla=sig_mod_c, sigma_tss=sig_mod_t, sigma_lswt=sig_mod_w,
                        active_mask_nodes=active_nodes,
                    )
                    assimilated = "MOD+LSWT" if use_lswt else "MOD"
                else:
                    obs_w = mod_z[f"lswt_{key}"].astype(np.float64)
                    diag = assimilate_3d_state_enkf(
                        cod, cov_info, obs_chla=None, obs_tss=None, obs_lswt=obs_w,
                        sigma_lswt=sig_mod_w, active_mask_nodes=active_nodes,
                    )
                    assimilated = "LSWT"
                cod.save(rst_path)
                dll.LoadRestart(rst_path.encode("ascii"), ctypes.byref(err))
                assert err.value == 0

        snap_an = read_snapshot(dll)
        an_chla[day_idx] = snap_an["chla"]
        an_tss[day_idx] = snap_an["tss"]
        an_ip[day_idx] = snap_an["ip"]
        an_nh4[day_idx] = snap_an["nh4"]
        an_no3[day_idx] = snap_an["no3"]
        an_do[day_idx] = snap_an["do"]
        an_kd[day_idx] = snap_an["kd"]
        an_taub[day_idx] = snap_an["taub"]
        an_fip[day_idx] = snap_an["fip"]
        an_ua[day_idx] = snap_an["ua"]
        an_va[day_idx] = snap_an["va"]
        da_logs.append({"day": day_idx, "date": dstr, "sensor": assimilated, "diag": diag})

    # Day 0 initialization / assimilation
    do_assimilation_if_applicable(0, dates[0])

    # Advance day by day (8 x 3h blocks = 1440 steps/day)
    for d_idx in range(1, n_days + 1):
        for sub in range(8):
            bi = (d_idx - 1) * 8 + sub
            dll.SetWindForcingOverride(1, float(ws_3h[bi]), float(wd_3h[bi]))
            dll.ResetTemperature(float(wt_3h[bi]))
            dll.RunSteps(180)
        do_assimilation_if_applicable(d_idx, dates[d_idx])
        print(f"  [{cfg['exp_id']}] Day {d_idx:2d}/{n_days} ({dates[d_idx]}) | "
              f"Sensor={da_logs[-1]['sensor']:8s} | FC_Chl={fc_chla[d_idx, active_nodes].mean():.1f} -> "
              f"AN_Chl={an_chla[d_idx, active_nodes].mean():.1f} ug/L ({time.time()-t0:.0f}s)", flush=True)

    dll.Uninitialize()
    np.savez_compressed(
        cfg["out_npz"],
        dates=np.array(dates),
        fc_chla=fc_chla, an_chla=an_chla,
        fc_tss=fc_tss, an_tss=an_tss,
        an_ip=an_ip, an_nh4=an_nh4, an_no3=an_no3, an_do=an_do,
        an_kd=an_kd, an_taub=an_taub, an_fip=an_fip,
        an_ua=an_ua, an_va=an_va,
    )
    with open(cfg["out_npz"].replace(".npz", "_log.json"), "w", encoding="utf-8") as f:
        json.dump(da_logs, f, indent=2)
    print(f"[{cfg['exp_id']}] FINISHED in {time.time()-t0:.1f}s -> {cfg['out_npz']}", flush=True)


if __name__ == "__main__":
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg["mode"] == "ensemble_spinup":
        run_ensemble_spinup(cfg)
    else:
        run_closed_loop_da(cfg)

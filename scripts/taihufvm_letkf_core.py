# -*- coding: utf-8 -*-
"""
Core 3D TaihuFVM Binary Restart Codec & Multivariate Localized Ensemble Kalman Filter (LETKF)
for Satellite-to-3D-Ecological Model Data Assimilation.

Provides:
  1. TaihuRestartCodec: Bit-exact byte-stream reader/writer for TAIHUFVM_RST_V01 checkpoints
     (all 2,588 nodes x 5 vertical sigma-layers x 8 WQM vars + 2 sediment classes + 3D T/u/v).
  2. gaspari_cohn(dist, L): 5th-order compactly supported covariance localization kernel.
  3. multivariate_3d_letkf_update(...): Log-anamorphosis (ln(C+1)) 3D localized EnKF / Hybrid-EnKF
     assimilating multi-sensor Sentinel-2 (20 m) and MODIS (500 m / 1 km) observations into
     observed (Chl-a, TSS, LSWT) AND unobserved coupled 3D states (IP, NH4, NO3, DO).
"""
import struct
import numpy as np


class TaihuRestartCodec:
    """Bit-exact parser and state injector for compiled TaihuFVM SaveRestart/LoadRestart TAIHUFVM_RST_V01 stream files."""

    def __init__(self, rst_path):
        with open(rst_path, "rb") as f:
            self.raw = bytearray(f.read())
        self._parse_offsets()

    def _parse_offsets(self):
        off = 0
        magic = bytes(self.raw[off:off + 16])
        assert magic == b"TAIHUFVM_RST_V01", f"Unexpected restart magic: {magic!r}"
        off += 16
        (self.numnd, self.numne, self.kb, self.nb,
         self.nbio, self.nsed, self.nbed, self.max_lag_p) = struct.unpack("<8i", self.raw[off:off + 32])
        off += 32
        (self.iint, self.year, self.month, self.day,
         self.hour, self.dt_min, self.sec) = struct.unpack("<7i", self.raw[off:off + 28])
        off += 28

        nd1 = self.numnd + 1
        ne1 = self.numne + 1
        kb, nb, nbio, nsed = self.kb, self.nb, self.nbio, self.nsed

        def skip_f8(cnt):
            nonlocal off
            s = off
            off += cnt * 8
            return s

        # 3. Hydrodynamics & Wet/Dry
        self.off_h = skip_f8(nd1)
        skip_f8(ne1)
        self.off_d = skip_f8(nd1)
        for sz in [ne1, nd1, ne1, nd1, ne1, nd1, ne1, nd1, ne1, nd1, nd1]:
            skip_f8(sz)
        self.off_u = skip_f8(ne1 * kb)
        self.off_v = skip_f8(ne1 * kb)
        skip_f8(4 * ne1 * kb)
        self.off_ua = skip_f8(ne1)
        self.off_va = skip_f8(ne1)
        skip_f8(4 * ne1 + 2 * nd1 * kb)
        skip_f8(2 * ne1 + 2 * ne1 * kb + 3 * ne1 + 2 * nd1 + 2 * ne1)

        # 4. Turbulence & Thermal
        skip_f8(9 * ne1 * kb + 3 * ne1)
        self.off_t1 = skip_f8(nd1 * kb)
        skip_f8(nd1 * kb + 2 * ne1 * kb + 4 * (nd1 * kb + ne1 * kb))
        self.off_t1_f = skip_f8(nd1 * kb)

        # 5. External forcing
        skip_f8(11 + 4 * ne1 + self.numnd)

        # 6. WQM & Bio
        self.off_wqm = skip_f8(nd1 * kb * nb)
        self.off_wqm_f = skip_f8(nd1 * kb * nb)
        self.off_wqm_t = skip_f8(nd1 * kb * nb)
        self.off_wmean = skip_f8(nd1 * kb * nb)
        skip_f8(nd1 * kb + 3 * nd1 * kb * nbio)

        # 7. Sediment, Waves, Light & Benthic
        self.off_sed = skip_f8(nd1 * kb * nsed)
        self.off_sed_f = skip_f8(nd1 * kb * nsed)
        skip_f8(2 * nd1 * nsed + ne1 * nsed + nd1 * self.nbed * 2 + nd1 * self.nbed * nsed + 2 * nd1)
        self.off_wave_hs = skip_f8(nd1)
        skip_f8(2 * nd1)
        self.off_taub_tot = skip_f8(nd1)
        self.off_kd = skip_f8(nd1 * kb)
        self.off_fnh4 = skip_f8(nd1)
        self.off_fip = skip_f8(nd1)

        self.nd1, self.ne1 = nd1, ne1

    def get_wqm(self):
        return np.frombuffer(self.raw, dtype="<f8", count=self.nd1 * self.kb * self.nb,
                             offset=self.off_wqm).reshape((self.nd1, self.kb, self.nb), order="F").copy()

    def set_wqm(self, arr):
        b = np.asfortranarray(arr, dtype="<f8").tobytes(order="F")
        self.raw[self.off_wqm:self.off_wqm + len(b)] = b
        self.raw[self.off_wqm_f:self.off_wqm_f + len(b)] = b

    def get_sed(self):
        return np.frombuffer(self.raw, dtype="<f8", count=self.nd1 * self.kb * self.nsed,
                             offset=self.off_sed).reshape((self.nd1, self.kb, self.nsed), order="F").copy()

    def set_sed(self, arr):
        b = np.asfortranarray(arr, dtype="<f8").tobytes(order="F")
        self.raw[self.off_sed:self.off_sed + len(b)] = b
        self.raw[self.off_sed_f:self.off_sed_f + len(b)] = b

    def get_t1(self):
        return np.frombuffer(self.raw, dtype="<f8", count=self.nd1 * self.kb,
                             offset=self.off_t1).reshape((self.nd1, self.kb), order="F").copy()

    def set_t1(self, arr):
        b = np.asfortranarray(arr, dtype="<f8").tobytes(order="F")
        self.raw[self.off_t1:self.off_t1 + len(b)] = b
        self.raw[self.off_t1_f:self.off_t1_f + len(b)] = b

    def get_uv_depth_avg(self):
        ua = np.frombuffer(self.raw, dtype="<f8", count=self.ne1, offset=self.off_ua)[1:].copy()
        va = np.frombuffer(self.raw, dtype="<f8", count=self.ne1, offset=self.off_va)[1:].copy()
        d = np.frombuffer(self.raw, dtype="<f8", count=self.nd1, offset=self.off_d)[1:].copy()
        return ua, va, d

    def save(self, out_path):
        with open(out_path, "wb") as f:
            f.write(self.raw)


def gaspari_cohn(dist, length_scale):
    """5th-order piecewise rational Gaspari-Cohn localization function (zero for dist >= 2*L)."""
    r = np.abs(dist) / float(length_scale)
    rho = np.zeros_like(r, dtype=np.float64)
    m1 = r <= 1.0
    m2 = (r > 1.0) & (r < 2.0)
    r1 = r[m1]
    rho[m1] = 1.0 - (5.0 / 3.0) * r1**2 + (5.0 / 8.0) * r1**3 + 0.5 * r1**4 - 0.25 * r1**5
    r2 = r[m2]
    rho[m2] = (4.0 - 5.0 * r2 + (5.0 / 3.0) * r2**2 + (5.0 / 8.0) * r2**3
               - 0.5 * r2**4 + (1.0 / 12.0) * r2**5 - 2.0 / (3.0 * r2))
    return np.clip(rho, 0.0, 1.0)


def build_localization_matrix(xg_m, yg_m, L_km=8.0):
    """Compute 2588 x 2588 horizontal Gaspari-Cohn localization matrix on FVM coordinates (m)."""
    dx = (xg_m[:, None] - xg_m[None, :]) / 1000.0
    dy = (yg_m[:, None] - yg_m[None, :]) / 1000.0
    dist_km = np.hypot(dx, dy)
    return gaspari_cohn(dist_km, L_km)


def build_background_covariance_from_ensemble(ens_states, loc_mat, inflation=1.15):
    """
    From an N_ens x N_nodes x N_vars physical TaihuFVM ensemble perturbation matrix,
    compute localized spatial background covariance for observed vars and cross-variable
    regression gains (so satellite Chl-a/TSS updates unobserved 3D IP, NH4, NO3, DO).
    ens_states dict keys:
      'log_chla': (N_ens, N_nodes, kb)
      'log_tss' : (N_ens, N_nodes, kb)
      't_water' : (N_ens, N_nodes, kb)
      'ip'      : (N_ens, N_nodes, kb)
      'nh4'     : (N_ens, N_nodes, kb)
      'no3'     : (N_ens, N_nodes, kb)
      'do'      : (N_ens, N_nodes, kb)
    """
    N_ens = ens_states["log_chla"].shape[0]
    cov_info = {"inflation": inflation, "N_ens": N_ens}

    # Surface anomalies (layer 0) for Chl-a and TSS
    for obs_key in ("log_chla", "log_tss", "t_water"):
        A_sfc = ens_states[obs_key][:, :, 0]  # (N_ens, N_nodes)
        A_sfc = (A_sfc - A_sfc.mean(axis=0, keepdims=True)) * np.sqrt(inflation)
        Pb = (A_sfc.T @ A_sfc) / max(N_ens - 1, 1)
        # Ensure minimum physical background variance floor to prevent filter collapse
        var_floor = 0.14 if obs_key == "log_chla" else (0.12 if obs_key == "log_tss" else 0.80)
        diag_orig = np.diag(Pb).copy()
        scale_fix = np.sqrt(np.maximum(diag_orig, var_floor) / np.maximum(diag_orig, 1e-8))
        Pb_scaled = Pb * np.outer(scale_fix, scale_fix)
        cov_info[f"Pb_{obs_key}"] = Pb_scaled * loc_mat

        # Vertical propagation weights (layer k / layer 0) per node
        kb = ens_states[obs_key].shape[2]
        v_gain = np.ones((ens_states[obs_key].shape[1], kb), dtype=np.float64)
        denom = np.maximum(np.var(A_sfc, axis=0), 1e-6)
        for k in range(1, kb):
            Ak = ens_states[obs_key][:, :, k]
            Ak = (Ak - Ak.mean(axis=0, keepdims=True)) * np.sqrt(inflation)
            cov_0k = np.mean(A_sfc * Ak, axis=0)
            v_gain[:, k] = np.clip(cov_0k / denom, 0.35, 1.05)
        cov_info[f"vgain_{obs_key}"] = v_gain

    # Cross-variable local Kalman regression weights:
    #   d(IP), d(NH4), d(NO3), d(DO) = alpha * d(log_Chla) + beta * d(log_TSS)
    # Computed directly from physical TaihuFVM ensemble anomalies!
    A_c = ens_states["log_chla"][:, :, 0]
    A_c = A_c - A_c.mean(axis=0, keepdims=True)
    A_s = ens_states["log_tss"][:, :, 0]
    A_s = A_s - A_s.mean(axis=0, keepdims=True)
    var_c = np.maximum(np.mean(A_c ** 2, axis=0), 1e-5)
    var_s = np.maximum(np.mean(A_s ** 2, axis=0), 1e-5)

    for unobs in ("ip", "nh4", "no3", "do"):
        Au = ens_states[unobs][:, :, 0]
        Au = Au - Au.mean(axis=0, keepdims=True)
        # Local cross-correlation guarded with shrinkage (0.65) for numerical stability
        g_c = 0.65 * np.mean(Au * A_c, axis=0) / var_c
        g_s = 0.65 * np.mean(Au * A_s, axis=0) / var_s
        cov_info[f"xgain_{unobs}_from_chla"] = np.clip(g_c, -0.5, 0.5)
        cov_info[f"xgain_{unobs}_from_tss"] = np.clip(g_s, -0.5, 0.5)

    return cov_info


def assimilate_3d_state_enkf(codec, cov_info, obs_chla=None, obs_tss=None, obs_lswt=None,
                             sigma_chla=0.25, sigma_tss=0.28, sigma_lswt=1.5,
                             active_mask_nodes=None, max_obs_subsample=220):
    """
    Perform genuine localized 3D Hybrid-EnKF analysis directly on a TaihuRestartCodec state:
      1. Assimilate surface Chl-a (ln(C+1) anamorphosis) -> 3D PHY across all 5 sigma layers
      2. Assimilate surface TSS (ln(TSS+1)) -> 3D mud & sand sediment classes across 5 sigma layers
      3. Assimilate surface LSWT (deg C) -> 3D water temperature across 5 sigma layers
      4. Propagate multivariate cross-variable increments to unobserved 3D IP, NH4, NO3, DO!
    Returns diagnostics dict (innovations, analysis RMSE, mean increments).
    """
    wqm = codec.get_wqm()      # (2589, 5, 8): 0=DO, 1=CBOD, 2=PHY, 3=NH4, 4=NO3, 5=ON, 6=IP, 7=OP
    sed = codec.get_sed()      # (2589, 5, 2): 0=mud, 1=sand
    t1 = codec.get_t1()        # (2589, 5)
    numnd = codec.numnd
    if active_mask_nodes is None:
        active_mask_nodes = np.ones(numnd, dtype=bool)

    diag = {}
    d_log_chla_sfc = np.zeros(numnd, dtype=np.float64)
    d_log_tss_sfc = np.zeros(numnd, dtype=np.float64)

    def _kalman_solve(xb_sfc, y_obs, Pb, sigma_obs, var_name):
        valid = active_mask_nodes & np.isfinite(y_obs)
        obs_idx = np.where(valid)[0]
        if len(obs_idx) < 20:
            return np.zeros(numnd, dtype=np.float64), {"n_obs": 0}
        # Deterministic spatial super-obbing / stride selection for fast, well-conditioned matrix solve
        if len(obs_idx) > max_obs_subsample:
            stride = np.linspace(0, len(obs_idx) - 1, max_obs_subsample, dtype=int)
            obs_idx = obs_idx[stride]
        innov = y_obs[obs_idx] - xb_sfc[obs_idx]
        # Gross-error QC (reject extreme >4-sigma cloud/glint outliers)
        qc = np.abs(innov) < max(4.0 * sigma_obs, 2.5)
        obs_idx = obs_idx[qc]
        innov = innov[qc]
        if len(obs_idx) < 10:
            return np.zeros(numnd, dtype=np.float64), {"n_obs": 0}

        # H Pb H^T + R
        HPbHT = Pb[np.ix_(obs_idx, obs_idx)]
        S = HPbHT + (sigma_obs ** 2) * np.eye(len(obs_idx))
        # Solve S * w = innov -> dx = Pb[:, obs_idx] @ w
        w = np.linalg.solve(S, innov)
        dx = Pb[:, obs_idx] @ w
        # Posterior analysis spread ratio diag(Pa)/diag(Pb) summary
        Pa_diag = np.diag(Pb) - np.sum((Pb[:, obs_idx] @ np.linalg.inv(S)) * Pb[:, obs_idx], axis=1)
        spread_red = float(1.0 - np.mean(np.sqrt(np.maximum(Pa_diag[active_mask_nodes], 1e-6))) /
                           np.mean(np.sqrt(np.maximum(np.diag(Pb)[active_mask_nodes], 1e-6))))
        return dx, {
            "n_obs": int(len(obs_idx)),
            "prior_rmse": float(np.sqrt(np.mean(innov ** 2))),
            "post_rmse": float(np.sqrt(np.mean((y_obs[obs_idx] - (xb_sfc[obs_idx] + dx[obs_idx])) ** 2))),
            "mean_inc": float(np.mean(dx[active_mask_nodes])),
            "spread_reduction": round(spread_red, 4),
        }

    # 1. Chl-a update (WQM var index 2: PHY in mg C/L, Chl-a = PHY * 20 ug/L)
    if obs_chla is not None:
        chla_b = np.clip(wqm[1:, 0, 2] * 20.0, 0.5, 400.0)
        xb_lc = np.log1p(chla_b)
        y_lc = np.where(np.isfinite(obs_chla), np.log1p(np.clip(obs_chla, 0.5, 350.0)), np.nan)
        dx_lc, d_c = _kalman_solve(xb_lc, y_lc, cov_info["Pb_log_chla"], sigma_chla, "log_chla")
        d_log_chla_sfc = dx_lc
        vg = cov_info["vgain_log_chla"]
        for k in range(codec.kb):
            chla_k = np.clip(wqm[1:, k, 2] * 20.0, 0.5, 400.0)
            chla_k_new = np.clip(np.expm1(np.log1p(chla_k) + dx_lc * vg[:, k]), 1.0, 320.0)
            wqm[1:, k, 2] = chla_k_new / 20.0
        diag["chla"] = d_c

    # 2. TSS update (sed classes 0=mud, 1=sand in kg/m3 -> mg/L = *1000)
    if obs_tss is not None:
        tss_b = np.clip((sed[1:, 0, 0] + sed[1:, 0, 1]) * 1000.0, 1.0, 500.0)
        xb_lt = np.log1p(tss_b)
        y_lt = np.where(np.isfinite(obs_tss), np.log1p(np.clip(obs_tss, 1.0, 400.0)), np.nan)
        dx_lt, d_t = _kalman_solve(xb_lt, y_lt, cov_info["Pb_log_tss"], sigma_tss, "log_tss")
        d_log_tss_sfc = dx_lt
        vg = cov_info["vgain_log_tss"]
        for k in range(codec.kb):
            tot_k = np.clip((sed[1:, k, 0] + sed[1:, k, 1]) * 1000.0, 1.0, 500.0)
            tot_new = np.clip(np.expm1(np.log1p(tot_k) + dx_lt * vg[:, k]), 2.0, 350.0)
            ratio = tot_new / tot_k
            sed[1:, k, 0] = np.clip(sed[1:, k, 0] * ratio, 0.0005, 0.35)
            sed[1:, k, 1] = np.clip(sed[1:, k, 1] * ratio, 0.0001, 0.15)
        diag["tss"] = d_t

    # 3. Water temperature update (MOD11A1 LSWT -> 3D t1)
    if obs_lswt is not None:
        tb_sfc = t1[1:, 0]
        dx_tw, d_w = _kalman_solve(tb_sfc, obs_lswt, cov_info["Pb_t_water"], sigma_lswt, "t_water")
        vg = cov_info["vgain_t_water"]
        for k in range(codec.kb):
            t1[1:, k] = np.clip(t1[1:, k] + dx_tw * vg[:, k], 4.0, 39.0)
        diag["lswt"] = d_w

    # 4. Cross-variable multivariate updates to unobserved 3D IP (6), NH4 (3), NO3 (4), DO (0)
    unobs_map = [("ip", 6, 0.003, 0.25), ("nh4", 3, 0.02, 2.5), ("no3", 4, 0.05, 4.5), ("do", 0, 2.0, 14.5)]
    for uname, vid, vmin, vmax in unobs_map:
        du = (cov_info[f"xgain_{uname}_from_chla"] * d_log_chla_sfc +
              cov_info[f"xgain_{uname}_from_tss"] * d_log_tss_sfc)
        for k in range(codec.kb):
            wqm[1:, k, vid] = np.clip(wqm[1:, k, vid] + du * (0.92 ** k), vmin, vmax)
        diag[f"xupd_{uname}_mean"] = float(np.mean(du[active_mask_nodes]))

    codec.set_wqm(wqm)
    codec.set_sed(sed)
    codec.set_t1(t1)
    return diag

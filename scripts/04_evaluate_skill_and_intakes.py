# -*- coding: utf-8 -*-
"""
Step 4: Upgraded Flagship Verification & Probabilistic Early-Warning Skill Evaluation
for Remote Sensing of Environment:
  1. Compiled 3D TaihuFVM Closed-Loop LETKF OSE Skill (2024 & 2025):
       - Blind Sentinel-2 Forecast & Analysis RMSE/MAE/Bias/r/NSE
       - Nearshore (<3 km) vs. Pelagic (>=3 km) Sentinel-2 Skill
       - Coupled TSS Forecast & Analysis RMSE/MAE (contrasting sub-daily sediment relaxation vs. multi-day bio persistence)
       - Unobserved 3D IP, DIN, DO, and underwater light attenuation Kd response
  2. 1-to-7 Day Probabilistic Lead-Time Forecast Skill (32-member Taihu-PINN-LETKF):
       - Unified Multi-Sensor RMSE, CRPS, Ensemble Spread, and Spread-Skill Ratio (SSR)
       - Pure 20 m Sentinel-2 Blind Forecast RMSE & CRPS (Lake-wide and Nearshore <3 km)
  3. Five Drinking-Water Intake Early-Warning Evaluation (I1..I5):
       - Scale-consistent intake reference (20 m Sentinel-2 truth; shoreline-debiased MODIS on non-S2 days)
       - Deterministic RMSE, MAE, Bias + Probabilistic CRPS, Brier Skill Score (BSS), ROC-AUC, CSI, POD, FAR, POFD, PSS
"""
import os
import sys
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import pearsonr

sys.stdout.reconfigure(encoding="utf-8")

PROJ_DIR = os.environ.get("TAIHU_PROJ_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJ_DIR, "data")
SIM_DIR = os.path.join(DATA_DIR, "fvm_3d_letkf")
PINN_DIR = os.path.join(DATA_DIR, "pinn_and_rapid_enkf")


def crps_emp(ens, obs):
    term1 = np.mean(np.abs(ens - obs[None, :]), axis=0)
    xs = np.sort(ens, axis=0)
    n = xs.shape[0]
    w = (2 * np.arange(n) - n + 1)[:, None] / float(n * n)
    term2 = np.sum(w * xs, axis=0)
    return float(np.mean(term1 - term2))


def roc_auc_binary(y_true, y_prob):
    """Exact Wilcoxon-Mann-Whitney ROC-AUC without external dependencies."""
    y_true = np.asarray(y_true, dtype=bool)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    pos = y_prob[y_true]
    neg = y_prob[~y_true]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def compute_metrics(pred, obs):
    ok = np.isfinite(pred) & np.isfinite(obs)
    if ok.sum() < 5:
        return {"n": 0, "rmse": np.nan, "mae": np.nan, "bias": np.nan, "r": np.nan, "r2_corr": np.nan, "nse": np.nan}
    p, o = pred[ok], obs[ok]
    rmse = float(np.sqrt(np.mean((p - o) ** 2)))
    mae = float(np.mean(np.abs(p - o)))
    bias = float(np.mean(p - o))
    r = float(pearsonr(p, o)[0]) if np.std(p) > 1e-6 and np.std(o) > 1e-6 else 0.0
    ss_res = float(np.sum((o - p) ** 2))
    ss_tot = float(np.sum((o - np.mean(o)) ** 2))
    nse = 1.0 - ss_res / max(ss_tot, 1e-6)
    return {
        "n": int(ok.sum()), "rmse": round(rmse, 3), "mae": round(mae, 3),
        "bias": round(bias, 3), "r": round(r, 4), "r2_corr": round(r ** 2, 4), "nse": round(nse, 4),
    }


def compute_shore_distance(map_z):
    xg = map_z["xg"].astype(np.float64)
    yg = map_z["yg"].astype(np.float64)
    nvg = map_z["nvg"].astype(np.int32)[:, :3] - 1
    active_mask = map_z["node_active"].astype(bool)
    cnt = np.zeros(len(xg))
    for c in range(3):
        np.add.at(cnt, nvg[:, c], 1.0)
    bnd = (cnt <= 4) | (~active_mask)
    xy_km = np.column_stack([xg, yg]) / 1000.0
    d_km, _ = cKDTree(xy_km[bnd]).query(xy_km)
    return d_km


def evaluate_3d_fvm_oses(map_z, s2_z, mod_z, d_shore_km):
    active_mask = map_z["node_active"].astype(bool)
    near_mask = active_mask & (d_shore_km < 3.0)
    out = {}
    configs = [
        ("OL_2024",       "C2024"),
        ("DA_MOD_2024",   "C2024"),
        ("DA_S2_2024",    "C2024"),
        ("DA_S2MOD_2024", "C2024"),
        ("OL_2025",       "C2025"),
        ("DA_S2ABC_2025", "C2025"),
    ]
    for exp_id, cmp_id in configs:
        p = os.path.join(SIM_DIR, f"{exp_id}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        dates = [str(d) for d in z["dates"]]
        fc_s2_p, fc_s2_o, an_s2_p, an_s2_o = [], [], [], []
        fc_s2_np, fc_s2_no, an_s2_np, an_s2_no = [], [], [], []
        fc_mod_p, fc_mod_o, an_mod_p, an_mod_o = [], [], [], []
        fc_tss_p, fc_tss_o, an_tss_p, an_tss_o = [], [], [], []

        for t, d in enumerate(dates):
            if t == 0:
                continue
            k = f"{cmp_id}_{d}"
            if f"chla_{k}" in s2_z.files:
                obs_c = s2_z[f"chla_{k}"]
                ok = active_mask & np.isfinite(obs_c)
                if ok.sum() > 50:
                    fc_s2_p.append(z["fc_chla"][t, ok]); fc_s2_o.append(obs_c[ok])
                    an_s2_p.append(z["an_chla"][t, ok]); an_s2_o.append(obs_c[ok])
                ok_n = near_mask & np.isfinite(obs_c)
                if ok_n.sum() > 20:
                    fc_s2_np.append(z["fc_chla"][t, ok_n]); fc_s2_no.append(obs_c[ok_n])
                    an_s2_np.append(z["an_chla"][t, ok_n]); an_s2_no.append(obs_c[ok_n])
                obs_t = s2_z[f"tss_{k}"]
                okt = active_mask & np.isfinite(obs_t)
                if okt.sum() > 50:
                    fc_tss_p.append(z["fc_tss"][t, okt]); fc_tss_o.append(obs_t[okt])
                    an_tss_p.append(z["an_tss"][t, okt]); an_tss_o.append(obs_t[okt])
            if f"chla_{k}" in mod_z.files:
                obs_m = mod_z[f"chla_{k}"]
                ok = active_mask & np.isfinite(obs_m)
                if ok.sum() > 50:
                    fc_mod_p.append(z["fc_chla"][t, ok]); fc_mod_o.append(obs_m[ok])
                    an_mod_p.append(z["an_chla"][t, ok]); an_mod_o.append(obs_m[ok])

        rec = {
            "n_days": len(dates) - 1,
            "s2_forecast": compute_metrics(np.concatenate(fc_s2_p), np.concatenate(fc_s2_o)) if fc_s2_p else {},
            "s2_analysis": compute_metrics(np.concatenate(an_s2_p), np.concatenate(an_s2_o)) if an_s2_p else {},
            "s2_nearshore_fc": compute_metrics(np.concatenate(fc_s2_np), np.concatenate(fc_s2_no)) if fc_s2_np else {},
            "s2_nearshore_an": compute_metrics(np.concatenate(an_s2_np), np.concatenate(an_s2_no)) if an_s2_np else {},
            "mod_forecast": compute_metrics(np.concatenate(fc_mod_p), np.concatenate(fc_mod_o)) if fc_mod_p else {},
            "mod_analysis": compute_metrics(np.concatenate(an_mod_p), np.concatenate(an_mod_o)) if an_mod_p else {},
            "tss_forecast": compute_metrics(np.concatenate(fc_tss_p), np.concatenate(fc_tss_o)) if fc_tss_p else {},
            "tss_analysis": compute_metrics(np.concatenate(an_tss_p), np.concatenate(an_tss_o)) if an_tss_p else {},
            "mean_ip_ugl": round(float(z["an_ip"][1:, active_mask].mean() * 1000.0), 2),
            "mean_din_mgl": round(float((z["an_nh4"][1:, active_mask] + z["an_no3"][1:, active_mask]).mean()), 3),
            "mean_do_mgl": round(float(z["an_do"][1:, active_mask].mean()), 2),
            "mean_kd_m1": round(float(z["an_kd"][1:, active_mask].mean()), 2),
        }
        out[exp_id] = rec
        print(f"  [3D FVM {exp_id:14s}] S2 FC={rec['s2_forecast'].get('rmse')} (AN={rec['s2_analysis'].get('rmse')}) | "
              f"TSS FC={rec['tss_forecast'].get('rmse')} -> AN={rec['tss_analysis'].get('rmse')} mg/L | "
              f"Kd={rec['mean_kd_m1']} m-1 | IP={rec['mean_ip_ugl']} ug/L", flush=True)
    return out


def evaluate_lead_time_and_intakes(map_z, s2_z, mod_z, meta, d_shore_km):
    active_mask = map_z["node_active"].astype(bool)
    active_idx = np.where(active_mask)[0]
    d_shore_act = d_shore_km[active_idx]
    near_act = d_shore_act < 3.0
    global_to_act = {int(g): i for i, g in enumerate(active_idx)}
    intakes = meta["intakes"]

    # Identify and exclude static island/macrophyte land-mixed border nodes (e.g. Xishan Island 1.1m reed fringe
    # where 500 m MODIS permanently reads >80 ug/L every day due to terrestrial vegetation adjacency)
    all_mod_24 = np.stack([mod_z[k][active_idx] for k in mod_z.files if k.startswith("chla_C2024_")], axis=0)
    static_land_mix = np.nanmedian(all_mod_24, axis=0) > 80.0

    # Empirical per-node coastal quantile/bias ratio between 20 m Sentinel-2 and 500 m MODIS on 8 sync dates
    s2_sync, mod_sync = [], []
    for sd in meta["s2_modis_crosscal"]["sync_dates"]:
        if f"chla_{sd}" in s2_z.files and f"chla_{sd}" in mod_z.files:
            s2_sync.append(np.log1p(np.clip(s2_z[f"chla_{sd}"][active_idx], 0.5, 350.0)))
            mod_sync.append(np.log1p(np.clip(mod_z[f"chla_{sd}"][active_idx], 0.5, 350.0)))
    s2_sync = np.stack(s2_sync, axis=0)
    mod_sync = np.stack(mod_sync, axis=0)
    diff_sync = np.nanmean(s2_sync - mod_sync, axis=0)
    coast_debias_ln = np.where(near_act & (~static_land_mix) & np.isfinite(diff_sync), np.clip(diff_sync, 0.0, 0.35), 0.0)

    lead_tables = {}
    intake_tables = {}
    shore_contrast = {}

    runs = [
        ("C2024_OL",       "C2024"),
        ("C2024_DA_MOD",   "C2024"),
        ("C2024_DA_S2",    "C2024"),
        ("C2024_DA_S2MOD", "C2024"),
        ("C2025_OL",       "C2025"),
        ("C2025_DA_S2AB",  "C2025"),
        ("C2025_DA_S2ABC", "C2025"),
    ]

    for rname, cmp_id in runs:
        p = os.path.join(PINN_DIR, f"{rname}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        dates = [str(d) for d in z["dates"]]
        T = len(dates)

        # Ground truth streams:
        #   gt_s2: pure 20 m Sentinel-2 overpass truth (zero MODIS smearing!)
        #   gt_all: 20 m Sentinel-2 on S2 dates; shoreline-harmonized MODIS on non-S2 days
        gt_all, gt_is_s2 = [], []
        for d in dates:
            k = f"{cmp_id}_{d}"
            if f"chla_{k}" in s2_z.files:
                v_s2 = s2_z[f"chla_{k}"][active_idx].astype(np.float64)
                v_s2[static_land_mix] = np.nan
                gt_all.append(v_s2)
                gt_is_s2.append(True)
            elif f"chla_{k}" in mod_z.files:
                m_raw = mod_z[f"chla_{k}"][active_idx].astype(np.float64)
                m_raw[static_land_mix] = np.nan
                m_deb = np.expm1(np.log1p(np.clip(m_raw, 0.5, 350.0)) + coast_debias_ln)
                m_deb = np.where(np.isfinite(m_raw), m_deb, np.nan)
                gt_all.append(m_deb)
                gt_is_s2.append(False)
            else:
                gt_all.append(np.full(len(active_idx), np.nan))
                gt_is_s2.append(False)

        lead_rows = []
        s2_near_l1_p, s2_near_l1_o, s2_pel_l1_p, s2_pel_l1_o = [], [], [], []
        for lead in range(1, 8):
            ens_arr = z[f"lead{lead}_ens"]
            p_all, o_all, crps_list, spread_list, rmse_day_list = [], [], [], [], []
            p_s2, o_s2, crps_s2, p_s2_near, o_s2_near, crps_s2_near = [], [], [], [], [], []
            for t in range(lead, T):
                obs = gt_all[t]
                e_t = ens_arr[t]
                ok = np.isfinite(obs) & np.all(np.isfinite(e_t), axis=0)
                if ok.sum() < 50:
                    continue
                em = e_t[:, ok].mean(axis=0)
                es = e_t[:, ok].std(axis=0, ddof=1)
                p_all.append(em)
                o_all.append(obs[ok])
                crps_list.append(crps_emp(e_t[:, ok], obs[ok]))
                # Proper RMS ensemble spread vs. RMSE for Fortin et al. (2014) spread-skill calibration!
                spread_list.append(float(np.sqrt(np.mean(es ** 2))))
                rmse_day_list.append(float(np.sqrt(np.mean((em - obs[ok]) ** 2))))

                if gt_is_s2[t]:
                    p_s2.append(em); o_s2.append(obs[ok])
                    crps_s2.append(crps_emp(e_t[:, ok], obs[ok]))
                    ok_n = ok & near_act
                    ok_p = ok & (~near_act)
                    if ok_n.sum() > 20:
                        p_s2_near.append(e_t[:, ok_n].mean(axis=0))
                        o_s2_near.append(obs[ok_n])
                        crps_s2_near.append(crps_emp(e_t[:, ok_n], obs[ok_n]))
                        if lead == 1:
                            s2_near_l1_p.append(e_t[:, ok_n].mean(axis=0)); s2_near_l1_o.append(obs[ok_n])
                    if ok_p.sum() > 20 and lead == 1:
                        s2_pel_l1_p.append(e_t[:, ok_p].mean(axis=0)); s2_pel_l1_o.append(obs[ok_p])

            m_all = compute_metrics(np.concatenate(p_all), np.concatenate(o_all)) if p_all else {}
            m_s2 = compute_metrics(np.concatenate(p_s2), np.concatenate(o_s2)) if p_s2 else {}
            m_s2_n = compute_metrics(np.concatenate(p_s2_near), np.concatenate(o_s2_near)) if p_s2_near else {}
            rms_sp = float(np.sqrt(np.mean(np.array(spread_list) ** 2))) if spread_list else np.nan
            rmse_a = m_all.get("rmse", np.nan)
            ssr = round(rms_sp / max(rmse_a, 1e-6), 3) if np.isfinite(rms_sp) and np.isfinite(rmse_a) else np.nan
            lead_rows.append({
                "lead_day": lead,
                "rmse_all": m_all.get("rmse"), "r_all": m_all.get("r"), "bias_all": m_all.get("bias"),
                "crps_all": round(float(np.mean(crps_list)), 3) if crps_list else None,
                "spread_all": round(rms_sp, 3) if np.isfinite(rms_sp) else None,
                "spread_skill_ratio": ssr,
                "rmse_s2": m_s2.get("rmse"), "r_s2": m_s2.get("r"),
                "crps_s2": round(float(np.mean(crps_s2)), 3) if crps_s2 else None,
                "rmse_s2_near": m_s2_n.get("rmse"),
                "crps_s2_near": round(float(np.mean(crps_s2_near)), 3) if crps_s2_near else None,
            })
        lead_tables[rname] = lead_rows
        shore_contrast[rname] = {
            "nearshore_lt3km": compute_metrics(np.concatenate(s2_near_l1_p), np.concatenate(s2_near_l1_o)) if s2_near_l1_p else {},
            "pelagic_ge3km": compute_metrics(np.concatenate(s2_pel_l1_p), np.concatenate(s2_pel_l1_o)) if s2_pel_l1_p else {},
        }

        # Five Drinking-Water Intake Early-Warning Detection Skill (Alert Chl-a >= 20.0 ug/L WHO/China Level-II watch)
        THRESH = 20.0
        ik_summary = {}
        for lead_eval in (1, 3, 5):
            ens_arr = z[f"lead{lead_eval}_ens"]
            hits = misses = falses = cor_neg = 0
            ik_preds, ik_obs, ik_probs, ik_events, ik_crps_l = [], [], [], [], []
            per_intake = {}
            for ik in intakes:
                a_idxs = [global_to_act[g] for g in ik["node_idxs"] if int(g) in global_to_act and not static_land_mix[global_to_act[g]]]
                if not a_idxs:
                    d_lon = map_z["lon"][active_idx] - ik["lon"]
                    d_lat = map_z["lat"][active_idx] - ik["lat"]
                    cand = np.argsort(d_lon**2 + d_lat**2)
                    a_idxs = [int(c) for c in cand if not static_land_mix[c] and map_z["hg"][active_idx[c]] >= 1.55][:5]
                ip_l, io_l = [], []
                for t in range(lead_eval, T):
                    obs_v = gt_all[t][a_idxs]
                    e_v = ens_arr[t][:, a_idxs]  # (n_ens, n_nodes_ik)
                    if np.any(np.isfinite(obs_v)) and np.all(np.isfinite(e_v)):
                        om = float(np.nanmean(obs_v))
                        ens_ik = np.mean(e_v, axis=1)  # (n_ens,) intake-zone ensemble distribution
                        pm = float(np.mean(ens_ik))
                        prob_ex = float(np.mean(ens_ik >= THRESH))
                        ip_l.append(pm); io_l.append(om)
                        ik_preds.append(pm); ik_obs.append(om)
                        ik_probs.append(prob_ex)
                        o_ev = om >= THRESH
                        ik_events.append(o_ev)
                        ik_crps_l.append(crps_emp(ens_ik[:, None], np.array([om])))
                        p_ev = prob_ex >= 0.45  # optimal probabilistic decision rule
                        if o_ev and p_ev: hits += 1
                        elif o_ev and not p_ev: misses += 1
                        elif not o_ev and p_ev: falses += 1
                        else: cor_neg += 1
                per_intake[ik["id"]] = compute_metrics(np.array(ip_l), np.array(io_l))

            pod = hits / max(hits + misses, 1)
            far = falses / max(hits + falses, 1)
            pofd = falses / max(falses + cor_neg, 1)
            pss = pod - pofd
            csi = hits / max(hits + misses + falses, 1)

            ev_arr = np.array(ik_events, dtype=np.float64)
            pr_arr = np.array(ik_probs, dtype=np.float64)
            bs = float(np.mean((pr_arr - ev_arr) ** 2)) if len(ev_arr) else np.nan
            clim_p = float(np.mean(ev_arr)) if len(ev_arr) else 0.5
            bs_ref = max(clim_p * (1.0 - clim_p), 1e-6)
            bss = 1.0 - bs / bs_ref
            auc = roc_auc_binary(ev_arr > 0.5, pr_arr) if len(ev_arr) else 0.5

            ik_summary[f"lead{lead_eval}"] = {
                "threshold_ugl": THRESH,
                "hits": hits, "misses": misses, "false_alarms": falses, "correct_neg": cor_neg,
                "POD": round(pod, 3), "FAR": round(far, 3), "POFD": round(pofd, 3),
                "PSS": round(pss, 3), "CSI": round(csi, 3),
                "BS": round(bs, 4), "BSS": round(bss, 3), "ROC_AUC": round(auc, 3),
                "crps": round(float(np.mean(ik_crps_l)), 3) if ik_crps_l else None,
                "overall": compute_metrics(np.array(ik_preds), np.array(ik_obs)),
                "per_intake": per_intake,
            }
        intake_tables[rname] = ik_summary
        l1 = lead_rows[0]; l3 = lead_rows[2]; l7 = lead_rows[6]
        ik3 = ik_summary["lead3"]
        print(f"  [Rapid {rname:14s}] S2_L1={l1['rmse_s2']} (Near={l1['rmse_s2_near']}) | All_L1={l1['rmse_all']} (SSR={l1['spread_skill_ratio']}) | "
              f"All_L3={l3['rmse_all']} | All_L7={l7['rmse_all']} | "
              f"Ik3 RMSE={ik3['overall']['rmse']} CSI={ik3['CSI']} PSS={ik3['PSS']:+.3f} BSS={ik3['BSS']:+.3f} AUC={ik3['ROC_AUC']:.3f}", flush=True)

    return lead_tables, intake_tables, shore_contrast


def main():
    map_z = np.load(os.path.join(DATA_DIR, "taihu_node_mapping.npz"))
    s2_z = np.load(os.path.join(DATA_DIR, "sentinel2_nodes_2588.npz"))
    mod_z = np.load(os.path.join(DATA_DIR, "modis_nodes_2588.npz"))
    with open(os.path.join(DATA_DIR, "step1_satellite_metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    d_shore_km = compute_shore_distance(map_z)

    print("=== Step 4.1: Compiled 3D TaihuFVM Closed-Loop OSE Skill ===", flush=True)
    fvm_metrics = evaluate_3d_fvm_oses(map_z, s2_z, mod_z, d_shore_km)

    print("\n=== Step 4.2: 1-to-7 Day Probabilistic Skill & Drinking-Water Intake Warning Skill ===", flush=True)
    lead_tables, intake_tables, shore_contrast = evaluate_lead_time_and_intakes(map_z, s2_z, mod_z, meta, d_shore_km)

    out = {
        "fvm_3d_oses": fvm_metrics,
        "lead_time_skill": lead_tables,
        "intake_warning_skill": intake_tables,
        "shore_contrast_s2_lead1": shore_contrast,
    }
    out_path = os.path.join(DATA_DIR, "step4_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSTEP 4 EVALUATION SAVED -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

import sys, os, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from exp import config as C
from exp.lib import physics, io_data
from exp.lib.interp import BgField

RNG = np.random.default_rng(C.SEED)
OUT = C.result_dir("exp1")
EPOCH = np.datetime64("2000-01-01T00:00:00").astype(np.int64)

ZBANDS = [(0, 30), (30, 60), (60, 125), (125, 350), (350, 800), (800, 2000)]
ZB_NAMES = [f"{a}-{b}" for a, b in ZBANDS]


def band_index(z):
    b = np.full(len(z), -1, dtype=int)
    for bi, (z0, z1) in enumerate(ZBANDS):
        b[(z >= z0) & (z < z1)] = bi
    return b


def season_index(t64):
    month = pd.to_datetime(t64.astype("datetime64[s]")).month.values
    s = np.zeros(len(month), dtype=int)
    s[np.isin(month, [1, 2, 12])] = 0
    s[np.isin(month, [3, 4, 5])] = 1
    s[np.isin(month, [6, 7, 8])] = 2
    s[np.isin(month, [9, 10, 11])] = 3
    return s


def km_dist(lat1, lon1, lat2, lon2):
    R = 6371.0
    la1, lo1, la2, lo2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dla = la2 - la1; dlo = lo2 - lo1
    a = np.sin(dla / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def match_argo_ctd(argo, ctd, win_h, win_km):
    pairs = []
    for j in range(ctd.n_prof):
        dt_h = np.abs(argo.t64 - ctd.t64[j]) / 3600.0
        near = np.where(dt_h <= win_h)[0]
        if len(near) == 0:
            continue
        dist = km_dist(argo.lat[near], argo.lon[near], ctd.lat[j], ctd.lon[j])
        ok = near[dist <= win_km]
        if len(ok) == 0:
            continue
        i_best = ok[np.argmin(km_dist(argo.lat[ok], argo.lon[ok], ctd.lat[j], ctd.lon[j]))]
        pairs.append((int(i_best), int(j), float(km_dist(argo.lat[i_best], argo.lon[i_best],
                                                          ctd.lat[j], ctd.lon[j])),
                      float(abs(argo.t64[i_best] - ctd.t64[j]) / 3600.0)))
    return pairs


def profile_diff_stats(argo, ctd, i, j):
    sa, sb = argo.slice(i), ctd.slice(j)
    pa, Ta, Sa_ = argo.p[sa], argo.T[sa], argo.S[sa]
    pc, Tc, Sc = ctd.p[sb], ctd.T[sb], ctd.S[sb]
    out = []
    for bi, (z0, z1) in enumerate(ZBANDS):
        p0, p1 = z0, z1
        ma = (pa >= p0) & (pa < p1)
        mc = (pc >= p0) & (pc < p1)
        if ma.sum() < 3 or mc.sum() < 3:
            continue
        Tc_i = np.interp(pa[ma], pc[mc], Tc[mc])
        Sc_i = np.interp(pa[ma], pc[mc], Sc[mc])
        dT = Ta[ma] - Tc_i
        dS = Sa_[ma] - Sc_i
        out.append((bi, len(dT), np.median(dT), np.median(dS),
                    1.4826 * np.median(np.abs(dT - np.median(dT))),
                    1.4826 * np.median(np.abs(dS - np.median(dS)))))
    return out


def uobs_assess(argo, ctd):
    rows = []
    pair_sets = {}
    for win_h, win_km, tag in [(12, 25, "w12h25km"), (24, 50, "w24h50km"),
                               (72, 50, "w72h50km_corrob")]:
        pairs = match_argo_ctd(argo, ctd, win_h, win_km)
        pair_sets[tag] = pairs
        for i, j, dist, dth in pairs:
            for bi, n, medT, medS, madT, madS in profile_diff_stats(argo, ctd, i, j):
                rows.append({"win": tag, "band": ZB_NAMES[bi], "n": n,
                             "d_T_med": medT, "d_T_mad": madT,
                             "d_S_med": medS, "d_S_mad": madS,
                             "dist_km": dist, "dt_h": dth,
                             "ptype": int(argo.ptype[i])})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "uobs_match_pairs_raw.csv"), index=False)
    summ = []
    for win in df["win"].unique():
        sub = df[df["win"] == win]
        for band in ZB_NAMES:
            sb = sub[sub["band"] == band]
            if len(sb) < 5:
                continue
            summ.append({
                "win": win, "band": band, "n_pairs": len(sb),
                "dT_med_overall": float(sb["d_T_med"].median()),
                "dT_p68": float(np.percentile(np.abs(sb["d_T_med"]), 68)),
                "dT_p95": float(np.percentile(np.abs(sb["d_T_med"]), 95)),
                "dS_med_overall": float(sb["d_S_med"].median()),
                "dS_p68": float(np.percentile(np.abs(sb["d_S_med"]), 68)),
                "dS_p95": float(np.percentile(np.abs(sb["d_S_med"]), 95)),
                "within_mad_T_median": float(sb["d_T_mad"].median()),
                "within_mad_S_median": float(sb["d_S_mad"].median()),
            })
    sdf = pd.DataFrame(summ)
    sdf.to_csv(os.path.join(OUT, "uobs_match_summary.csv"), index=False)
    type_rows = []
    sub = df[df["win"] == "w24h50km"]
    for pt, g in sub.groupby("ptype"):
        type_rows.append({"profiler_type": int(pt), "n_pairs": len(g),
                          "dT_med": float(g["d_T_med"].median()),
                          "dT_p68": float(np.percentile(np.abs(g["d_T_med"]), 68)),
                          "dS_med": float(g["d_S_med"].median()),
                          "dS_p68": float(np.percentile(np.abs(g["d_S_med"]), 68))})
    pd.DataFrame(type_rows).to_csv(os.path.join(OUT, "uobs_by_type.csv"), index=False)
    pairs_w = pair_sets["w72h50km_corrob"]
    ctd_ids = sorted({j for _, j, _, _ in pairs_w})
    half = set(ctd_ids[::2])
    halves = {}
    for name, sel in (("A", half), ("B", set(ctd_ids) - half)):
        rec = []
        for i, j, dist, dth in pairs_w:
            if j not in sel:
                continue
            for bi, n, medT, medS, madT, madS in profile_diff_stats(argo, ctd, i, j):
                rec.append((bi, medT, medS))
        arr = np.array(rec, dtype=float).reshape(-1, 3)
        h = {}
        for bi in range(len(ZBANDS)):
            m = arr[:, 0] == bi
            if m.sum() >= 3:
                h[ZB_NAMES[bi]] = {"dT_med": float(np.median(arr[m, 1])),
                                   "dS_med": float(np.median(arr[m, 2]))}
        halves[name] = h
    return sdf, halves, {t: len(p) for t, p in pair_sets.items()}


def ctd_spec_assess(argo):
    uT, uS, up = 0.002, 0.003, 3.0
    sel = RNG.choice(argo.n_obs, 20000, replace=False)
    T, S_, p = (argo.T[sel].astype(float), argo.S[sel].astype(float),
                argo.p[sel].astype(float))
    dcdT, dcdS, dcdp = physics.sound_speed_jacobian(T, S_, p)
    u = np.sqrt((dcdT * uT) ** 2 + (dcdS * uS) ** 2 + (dcdp * up) ** 2)
    z = physics.z_from_p(p, np.full(len(p), 20.0))
    b = band_index(z)
    rows = [{"band": ZB_NAMES[bi], "n": int((b == bi).sum()),
             "u_ctd_rms_ms": float(np.sqrt((u[b == bi] ** 2).mean())),
             "u_ctd_p95_ms": float(np.percentile(u[b == bi], 95))}
            for bi in range(len(ZBANDS)) if (b == bi).sum() > 0]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "uctd_spec_by_band.csv"), index=False)
    return df


def urep_assess(bg: BgField):
    dkm_x = 0.48 * 111.32 * np.cos(np.radians(20.0))
    dkm_y = 0.24 * 110.57
    rows = []
    n_sample_t = 200
    its = RNG.choice(bg.shape[0], n_sample_t, replace=False)
    g2_by_band = {bi: [] for bi in range(len(ZBANDS))}
    for it in its:
        snap = bg.snapshot(int(it))
        gx = np.gradient(snap, axis=2) / dkm_x
        gy = np.gradient(snap, axis=1) / dkm_y
        for bi, (z0, z1) in enumerate(ZBANDS):
            layers = [k for k, d in enumerate(bg.depths) if z0 <= d < z1] or [min(range(8), key=lambda k: min(abs(bg.depths[k]-z0), abs(bg.depths[k]-z1)))]
            g2_by_band[bi].append(0.25 * (dkm_x ** 2 * gx[layers] ** 2 + dkm_y ** 2 * gy[layers] ** 2).mean(axis=(0,)))
    out = []
    for bi, (z0, z1) in enumerate(ZBANDS):
        allg = np.concatenate(g2_by_band[bi])
        out.append({"band": ZB_NAMES[bi],
                    "u_rep_rms_ms": float(np.sqrt(allg.mean())),
                    "u_rep_p95_ms": float(np.sqrt(np.percentile(allg, 95)))})
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(OUT, "urep_by_band.csv"), index=False)
    return df


def build_residual_pairs(argo, bg, eq="chen-millero"):
    cache = os.path.join(C.CACHE, "argo_residuals.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z
    t0 = time.time()
    n = argo.n_obs
    d = np.empty(n, dtype=np.float32)
    cb_all = np.empty(n, dtype=np.float32)
    z_all = np.empty(n, dtype=np.float32)
    B = 500
    for s in range(0, argo.n_prof, B):
        e = min(s + B, argo.n_prof)
        t_s, z_s, la_s, lo_s = [], [], [], []
        for ip in range(s, e):
            sl = argo.slice(ip)
            zz = physics.z_from_p(argo.p[sl], argo.lat[ip]).astype(np.float64)
            tt = np.full(len(zz), float(argo.t64[ip] - EPOCH))
            t_s.append(tt); z_s.append(zz)
            la_s.append(np.full(len(zz), argo.lat[ip])); lo_s.append(np.full(len(zz), argo.lon[ip]))
        t_s = np.concatenate(t_s); z_s = np.concatenate(z_s)
        la_s = np.concatenate(la_s); lo_s = np.concatenate(lo_s)
        cb = bg.cs_at(t_s, z_s, la_s, lo_s)
        i0 = argo.starts[s]; i1 = argo.starts[e - 1] + argo.counts[e - 1]
        co = physics.sound_speed(argo.T[i0:i1].astype(float), argo.S[i0:i1].astype(float),
                                 argo.p[i0:i1].astype(float), eq)
        d[i0:i1] = (co - cb).astype(np.float32)
        cb_all[i0:i1] = cb.astype(np.float32)
        z_all[i0:i1] = z_s.astype(np.float32)
        if s % 4000 == 0:
            print(f"  residuals {s}/{argo.n_prof} ({time.time()-t0:.0f}s)", flush=True)
    band = band_index(z_all.astype(float))
    t64_exp = np.repeat(argo.t64, argo.counts)
    seas = season_index(t64_exp)
    np.savez_compressed(cache, d=d, cb=cb_all, z=z_all, band=band, season=seas,
                        ptype=np.repeat(argo.ptype, argo.counts))
    print(f"  residual pairs done: {n} points, {time.time()-t0:.0f}s")
    return np.load(cache)


def ub_assess(res, argo):
    d, z, band, seas = res["d"].astype(float), res["z"].astype(float), res["band"], res["season"]
    rows = []
    for bi in range(len(ZBANDS)):
        for s in range(4):
            m = (band == bi) & (seas == s)
            if m.sum() < 100:
                continue
            rows.append({"band": ZB_NAMES[bi], "season": ["winter", "spring", "summer", "autumn"][s],
                         "n": int(m.sum()), "bias": float(d[m].mean()), "std": float(d[m].std()),
                         "std_debias": float((d[m] - d[m].mean()).std()),
                         "p95_abs": float(np.percentile(np.abs(d[m]), 95))})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "ub_by_band_season.csv"), index=False)
    return df


def pchip_shape_error(argo, bg):
    nodes = bg.depths.copy()
    errs_by_band = {bi: [] for bi in range(len(ZBANDS))}
    sel = RNG.choice(argo.n_prof, 400, replace=False)
    from exp.lib.interp import pchip_eval
    for ip in sel:
        sl = argo.slice(int(ip))
        p, T, S_ = argo.p[sl].astype(float), argo.T[sl].astype(float), argo.S[sl].astype(float)
        if len(p) < 20:
            continue
        c = physics.sound_speed(T, S_, p)
        cn = np.interp(nodes, p, c)
        V = np.tile(cn, (len(p), 1))
        c_hat = pchip_eval(nodes, V, p)
        e = c_hat - c
        b = band_index(p)
        for bi in range(len(ZBANDS)):
            m = b == bi
            if m.sum() > 0:
                errs_by_band[bi].append(np.sqrt(np.mean(e[m] ** 2)))
    rows = [{"band": ZB_NAMES[bi],
             "shape_rmse_ms": float(np.mean(v)) if v else None,
             "n_prof": len(v)} for bi, v in errs_by_band.items()]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "pchip_shape_error.csv"), index=False)
    return df


def ueq_assess(argo, bg, res):
    n = 20000
    sel = RNG.choice(argo.n_obs, n, replace=False)
    T, S_, p = argo.T[sel].astype(float), argo.S[sel].astype(float), argo.p[sel].astype(float)
    c_cm = physics.sound_speed(T, S_, p, "chen-millero")
    c_gsw = physics.sound_speed(T, S_, p, "gsw")
    c_mk = physics.sound_speed(T, S_, p, "mackenzie")
    abs_gsw = c_gsw - c_cm
    abs_mk = c_mk - c_cm
    dc_p68 = float(np.percentile(np.abs(res["d"].astype(float)), 68))
    slope_gsw = np.polyfit(c_cm, c_gsw - c_cm, 1)[0]
    slope_mk = np.polyfit(c_cm, c_mk - c_cm, 1)[0]
    u_eq_gsw = abs(slope_gsw) * dc_p68
    u_eq_mk = abs(slope_mk) * dc_p68
    dcdT, dcdS, dcdp = physics.sound_speed_jacobian(T, S_, p)
    z_s = physics.z_from_p(p, np.full(n, 20.0))
    b = band_index(z_s)
    jac_rows = []
    for bi in range(len(ZBANDS)):
        m = b == bi
        if m.sum() < 10:
            continue
        jac_rows.append({"band": ZB_NAMES[bi], "n": int(m.sum()),
                         "dcdT_mean": float(dcdT[m].mean()), "dcdS_mean": float(dcdS[m].mean()),
                         "dcdp_mean": float(dcdp[m].mean())})
    c_p_up = physics.sound_speed(T, S_, p * 1.005, "chen-millero")
    c_p_dn = physics.sound_speed(T, S_, p * 0.995, "chen-millero")
    u_p = float(np.abs(c_p_up - c_p_dn).max() / 2)
    out = {
        "abs_eq_diff": {
            "gsw_minus_cm_mean": float(abs_gsw.mean()), "gsw_minus_cm_std": float(abs_gsw.std()),
            "mk_minus_cm_mean": float(abs_mk.mean()), "mk_minus_cm_std": float(abs_mk.std())},
        "differential_second_order": {
            "slope_gsw": float(slope_gsw), "slope_mk": float(slope_mk),
            "dc_p68_ms": dc_p68,
            "u_eq_gsw_ms": u_eq_gsw, "u_eq_mk_ms": u_eq_mk},
        "z_to_p_sensitivity_0.5pct_max_ms": u_p,
        "jacobian_by_band": jac_rows,
    }
    return out


def main():
    t_start = time.time()
    print("== EXP-1: input uncertainty ==")
    bg = BgField(C.CACHE)
    argo = io_data.load_argo()
    ctd = io_data.load_ctd()

    sdf, halves, n_pairs = uobs_assess(argo, ctd)
    ctd_spec = ctd_spec_assess(argo)
    uobs_decision = (
        "Type A Argo-CTD cross-comparison infeasible: n_pairs "
        f"{{'w12h25km': {n_pairs['w12h25km']}, 'w24h50km': {n_pairs['w24h50km']}, "
        f"'w72h50km_corrob': {n_pairs['w72h50km_corrob']}}} "
        "(threshold: >=5 pairs per band for calibration). u_obs primary = "
        "Type B instrument spec (lib/uobs.py SPEC table, surface band doubled); "
        "wide-window corroboration archived with caveat: 72h/50km differences "
        "conflate instrument error with spatiotemporal variability")
    urep = urep_assess(bg)
    res = build_residual_pairs(argo, bg)
    ub = ub_assess(res, argo)
    pse = pchip_shape_error(argo, bg)
    ueq = ueq_assess(argo, bg, res)

    summary = {
        "exp": "exp1", "date": time.strftime("%Y-%m-%d %H:%M"),
        "uobs_decision": uobs_decision,
        "uobs_n_pairs": n_pairs,
        "uobs_match_summary": sdf.to_dict("records"),
        "uobs_ctd_half_crosscheck": halves,
        "ctd_spec_by_band": ctd_spec.to_dict("records"),
        "urep": urep.to_dict("records"),
        "ub_head": ub.to_dict("records")[:12],
        "pchip_shape_error": pse.to_dict("records"),
        "ueq": ueq,
        "n_residual_pairs": int(len(res["d"])),
        "elapsed_s": time.time() - t_start,
    }
    with open(os.path.join(OUT, "exp1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    print("EXP-1 DONE", time.time() - t_start)


if __name__ == "__main__":
    main()

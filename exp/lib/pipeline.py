import os
import numpy as np
import pandas as pd

from .. import config as C
from . import anchors, uobs, meanet, scenes as scenelib
from . import gp as gplib

EPOCH = np.datetime64("2000-01-01T00:00:00").astype(np.int64)


def load_stack():
    argo = None
    from . import io_data
    argo = io_data.load_argo()
    with np.load(os.path.join(C.CACHE, "argo_residuals.npz")) as _z:
        res = {k: _z[k] for k in _z.files}
    from .interp import BgField
    from . import features
    bg = BgField(C.CACHE)
    Xfeat = features.build_obs_features(argo, bg)["X"]
    model, stdr, fcols, mcfg = meanet.load_model(
        os.path.join(C.WEIGHTS, "exp3", "meanet_final"))
    scenes, meta = scenelib.load_scenes()
    hp = None
    hp_path = os.path.join(C.RESULTS, os.environ.get("HP_DIR", "exp4b"),
                           "hp_table.json")
    if os.path.exists(hp_path):
        import json
        try:
            with open(hp_path, encoding="utf-8") as f:
                hp = json.load(f)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"hp_table.json 无效（{hp_path}）：{e}。"
                f"若为 EXP-4 中途崩溃残留（流式写入未收尾），"
                f"请删除该文件后重跑 EXP-4。") from e
    return {"argo": argo, "res": res, "bg": bg, "Xfeat": Xfeat,
            "model": model, "stdr": stdr, "fcols": fcols, "mcfg": mcfg,
            "scenes": scenes, "smeta": meta, "hp": hp}


def km_dist(lat1, lon1, lat2, lon2):
    R = 6371.0
    la1, lo1, la2, lo2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dla, dlo = la2 - la1, lo2 - lo1
    a = np.sin(dla / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def season_from_t64(t64):
    month = pd.Series(pd.to_datetime(np.asarray(t64).astype("datetime64[s]"))).dt.month.values
    s = np.zeros(len(month), dtype=int)
    s[np.isin(month, [12, 1, 2])] = 0
    s[np.isin(month, [3, 4, 5])] = 1
    s[np.isin(month, [6, 7, 8])] = 2
    s[np.isin(month, [9, 10, 11])] = 3
    return s


class SceneData:

    def __init__(self, stack):
        self.argo = stack["argo"]
        self.res = stack["res"]
        self.Xfeat = stack["Xfeat"]
        self.model, self.stdr, self.fcols = (stack["model"], stack["stdr"],
                                             stack["fcols"])
        self.bg = stack["bg"]
        self.mcfg = stack["mcfg"]
        self.sbi = scenelib.scene_by_id(stack["scenes"])
        self._prof_of_obs = np.repeat(np.arange(self.argo.n_prof),
                                      self.argo.counts)
        self.hp = stack["hp"]

    def kern_for(self, season, best_key=None):
        if best_key is None:
            best_key = self.hp["_meta"]["best_key"]
        form, gran = best_key.split("_")
        g = self.hp[best_key]["groups"]
        kd = g[str(season)] if gran == "season" else g["all"]
        return gplib.kernel_from_dict(kd)

    def build(self, sid, prof_subset=None, full=False):
        s = self.sbi[int(sid)]
        prof = np.array(s["member_idx"]) if prof_subset is None \
            else np.asarray(prof_subset)
        if full or len(prof) == 0:
            if len(prof):
                parts = []
                for p in prof:
                    sl = self.argo.slice(int(p))
                    parts.append(np.arange(sl.start, sl.stop))
                idx = np.concatenate(parts)
            else:
                idx = np.array([], dtype=int)
        else:
            idx = anchors.anchor_indices(self.argo, prof)
        z = self.res["z"][idx].astype(float)
        t = (self.argo.t64[self._prof_of_obs[idx]] - EPOCH).astype(float)
        lon = self.argo.lon[self._prof_of_obs[idx]].astype(float)
        lat = self.argo.lat[self._prof_of_obs[idx]].astype(float)
        X4 = np.column_stack([lon, lat, z, t])
        mean = meanet.predict(self.model, self.stdr, self.Xfeat[idx], self.fcols)
        d = self.res["d"][idx].astype(float)
        T = self.argo.T[idx].astype(float)
        S = self.argo.S[idx].astype(float)
        p = self.argo.p[idx].astype(float)
        u = uobs.u_obs_c(T, S, p, z)
        return {"sid": int(sid), "X4": X4, "d": d, "u": u, "mean": mean, "z": z,
                "band": uobs.band_index(z), "season": s["season"],
                "prof": self._prof_of_obs[idx], "feat": self.Xfeat[idx]}

    def ab(self, sid, seed=0):
        mem = np.array(self.sbi[int(sid)]["member_idx"])
        r = np.random.default_rng(1000 + seed)
        perm = r.permutation(len(mem))
        n_in = max(8, int(round(len(mem) * 2 / 3)))
        return mem[perm[:n_in]], mem[perm[n_in:]]

    def build_from_profiles(self, prof_idx):
        prof = np.asarray(prof_idx, dtype=int)
        idx = anchors.anchor_indices(self.argo, prof)
        z = self.res["z"][idx].astype(float)
        t = (self.argo.t64[self._prof_of_obs[idx]] - EPOCH).astype(float)
        lon = self.argo.lon[self._prof_of_obs[idx]].astype(float)
        lat = self.argo.lat[self._prof_of_obs[idx]].astype(float)
        X4 = np.column_stack([lon, lat, z, t])
        mean = meanet.predict(self.model, self.stdr, self.Xfeat[idx], self.fcols)
        T = self.argo.T[idx].astype(float)
        S = self.argo.S[idx].astype(float)
        p = self.argo.p[idx].astype(float)
        u = uobs.u_obs_c(T, S, p, z)
        seasons = season_from_t64(self.argo.t64[prof])
        season = int(np.bincount(seasons).argmax())
        return {"sid": -1, "X4": X4, "d": self.res["d"][idx].astype(float), "u": u,
                "mean": mean, "z": z, "band": uobs.band_index(z), "season": season,
                "prof": self._prof_of_obs[idx], "feat": self.Xfeat[idx]}

    def query_features(self, X4):
        from . import features
        Xf, _ = features.make_features(self.bg, X4[:, 3].astype(np.int64),
                                       X4[:, 2], X4[:, 1], X4[:, 0])
        return meanet.predict(self.model, self.stdr, Xf, self.fcols)

    def fit_gp(self, dsA, kern=None):
        if kern is None:
            kern = self.kern_for(dsA["season"])
        return gplib.GPFit(dsA["X4"], dsA["d"], dsA["u"], dsA["mean"], kern)

    @staticmethod
    def dist_to_inputs(Xq, X4_in, batch=2000):
        kmx = 111.32 * np.cos(np.radians(np.mean(Xq[:, 1])))
        dh = np.empty(len(Xq))
        for s0 in range(0, len(Xq), batch):
            blk = Xq[s0:s0 + batch]
            dd = np.sqrt(((blk[:, None, 0] - X4_in[None, :, 0]) * kmx) ** 2
                         + ((blk[:, None, 1] - X4_in[None, :, 1]) * 110.57) ** 2)
            dh[s0:s0 + batch] = dd.min(axis=1)
        dt = np.abs(Xq[:, 3][:, None] - X4_in[:, 3][None, :]).min(axis=1) / 86400.0
        return dh, dt


def eval_on_B(pred, var, dsB, u_extra=None, k=1.96, tag=""):
    err = pred - dsB["d"]
    if u_extra is None:
        sig = np.sqrt(var + dsB["u"] ** 2)
    else:
        sig = np.sqrt(var + u_extra ** 2)
    cov = float(np.mean(np.abs(err) <= k * sig))
    nll = float(np.mean(0.5 * (err ** 2 / sig ** 2 + np.log(2 * np.pi * sig ** 2))))
    alpha = 0.05
    half = k * sig
    wink = np.where(err < -half, 2 * half + 2 / alpha * (-half - err),
                    np.where(err > half, 2 * half + 2 / alpha * (err - half),
                             2 * half))
    return {"tag": tag, "n": len(err), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err))), "nll": nll,
            "cover95": cov, "mean_interval_width": float(np.mean(2 * k * sig)),
            "winkler": float(np.mean(wink)), "mean_sig": float(np.mean(sig))}


def coverage_tolerance(n, alpha=0.05, p=0.95):
    from scipy.stats import binom
    lo = binom.ppf(alpha / 2, n, p) / n
    hi = binom.ppf(1 - alpha / 2, n, p) / n
    return float(lo), float(hi)

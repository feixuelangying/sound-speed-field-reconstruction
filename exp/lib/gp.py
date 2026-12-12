import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.float64
KM_LON = 111.32
KM_LAT = 110.57
SEC_DAY = 86400.0

FORM_PARAMS = {
    "prod": ["log_s2", "log_lh", "log_lz", "log_lt"],
    "add": ["log_s2h", "log_s2z", "log_s2t", "log_s2c", "log_lh", "log_lz", "log_lt"],
    "se": ["log_s2", "log_lh", "log_lz", "log_lt"],
}


def _m52(r):
    s = np.sqrt(5.0)
    return (1 + s * r + 5 * r * r / 3) * torch.exp(-s * r)


def _m32(r):
    s = np.sqrt(3.0)
    return (1 + s * r) * torch.exp(-s * r)


def _se(r2):
    return torch.exp(-r2 / 2)


class Kernel4D:

    def __init__(self, form, params, lat_ref=20.0):
        assert form in FORM_PARAMS
        self.form = form
        self.lat_ref = float(lat_ref)
        self.raw = {k: (v if torch.is_tensor(v) else float(v)) for k, v in params.items()}

    def _theta(self):
        out = {}
        for k in FORM_PARAMS[self.form]:
            v = self.raw[k]
            out[k] = v.to(device=DEV, dtype=DT) if torch.is_tensor(v) \
                else torch.tensor(v, dtype=DT, device=DEV)
        return out

    def _prep(self, A, B):
        A = torch.as_tensor(A, dtype=DT, device=DEV).reshape(-1, 4)
        B = torch.as_tensor(B, dtype=DT, device=DEV).reshape(-1, 4)
        cx = KM_LON * np.cos(np.radians(self.lat_ref))
        dlon = (A[:, 0, None] - B[None, :, 0]) * cx
        dlat = (A[:, 1, None] - B[None, :, 1]) * KM_LAT
        dh = torch.sqrt(dlon ** 2 + dlat ** 2 + 1e-12)
        dz = (A[:, 2, None] - B[None, :, 2]).abs()
        dt = ((A[:, 3, None] - B[None, :, 3]) / SEC_DAY).abs()
        return dh, dz, dt

    def __call__(self, A, B):
        return self.k_from_dh(*self._prep(A, B))

    def k_from_dh(self, dh, dz, dt):
        p = self._theta()
        if self.form == "prod":
            return torch.exp(p["log_s2"]) * _m52(dh / torch.exp(p["log_lh"])) \
                * _m32(dz / torch.exp(p["log_lz"])) * _se((dt / torch.exp(p["log_lt"])) ** 2)
        if self.form == "se":
            return torch.exp(p["log_s2"]) * _se((dh / torch.exp(p["log_lh"])) ** 2) \
                * _se((dz / torch.exp(p["log_lz"])) ** 2) \
                * _se((dt / torch.exp(p["log_lt"])) ** 2)
        return (torch.exp(p["log_s2h"]) * _m52(dh / torch.exp(p["log_lh"]))
                + torch.exp(p["log_s2z"]) * _m32(dz / torch.exp(p["log_lz"]))
                + torch.exp(p["log_s2t"]) * _se((dt / torch.exp(p["log_lt"])) ** 2)
                + torch.exp(p["log_s2c"]))

    def diag_var(self):
        p = self._theta()
        if self.form == "prod":
            return float(torch.exp(p["log_s2"]))
        if self.form == "se":
            return float(torch.exp(p["log_s2"]))
        return float(torch.exp(p["log_s2h"]) + torch.exp(p["log_s2z"])
                     + torch.exp(p["log_s2t"]) + torch.exp(p["log_s2c"]))

    def to_dict(self):
        return {"form": self.form, "lat_ref": self.lat_ref, **self.raw}


def kernel_from_dict(d):
    return Kernel4D(d["form"], {k: v for k, v in d.items()
                                if k not in ("form", "lat_ref")}, d.get("lat_ref", 20.0))


class GPFit:

    def __init__(self, X, d, u, mean, kern: Kernel4D, jitter=1e-8):
        self.X = torch.as_tensor(X, dtype=DT, device=DEV).reshape(-1, 4)
        self.kern = kern
        y = torch.as_tensor(np.asarray(d) - np.asarray(mean), dtype=DT, device=DEV)
        K = kern(self.X, self.X)
        u2 = torch.as_tensor(np.asarray(u) ** 2, dtype=DT, device=DEV)
        K = K + torch.diag(u2) + jitter * torch.eye(len(y), dtype=DT, device=DEV)
        self.L = torch.linalg.cholesky(K)
        self.alpha = torch.cholesky_solve(y[:, None], self.L).squeeze(-1)
        n = len(y)
        self.log_ml = float(-0.5 * (y @ self.alpha + 2 * torch.log(torch.diag(self.L)).sum()
                                    + n * np.log(2 * np.pi)))

    @torch.no_grad()
    def predict(self, Xq, mean_q, batch=20000):
        Xq = torch.as_tensor(np.asarray(Xq), dtype=DT, device=DEV).reshape(-1, 4)
        mq = torch.as_tensor(np.asarray(mean_q), dtype=DT, device=DEV)
        s2 = self.kern.diag_var()
        out_m = np.empty(len(Xq))
        out_v = np.empty(len(Xq))
        for s in range(0, len(Xq), batch):
            k = self.kern(Xq[s:s + batch], self.X)
            out_m[s:s + batch] = (mq[s:s + batch] + k @ self.alpha).cpu().numpy()
            v = torch.linalg.solve_triangular(self.L, k.T, upper=False)
            out_v[s:s + batch] = s2 - (v ** 2).sum(dim=0).cpu().numpy()
        return out_m, np.maximum(out_v, 0.0)


def fit_hyperparams(datasets, form="prod", n_iter=120, lr=0.08, init=None,
                    use_nugget=False, seed=0, verbose=False, patience=12,
                    s2_mode="ml"):
    torch.manual_seed(seed)
    d_all = np.concatenate([np.asarray(ds[1]) - np.asarray(ds[3]) for ds in datasets])
    d_var = float(np.var(d_all)) + 1e-6
    s2_fixed = d_var if (s2_mode == "moment" and form in ("prod", "se")) else None
    if form == "add":
        base = {"log_s2h": np.log(d_var * 0.5), "log_s2z": np.log(d_var * 0.3),
                "log_s2t": np.log(d_var * 0.15), "log_s2c": np.log(d_var * 0.05),
                "log_lh": np.log(75.0), "log_lz": np.log(80.0), "log_lt": np.log(20.0)}
    else:
        base = {"log_s2": np.log(d_var), "log_lh": np.log(75.0),
                "log_lz": np.log(80.0), "log_lt": np.log(20.0)}
    if init:
        base.update(init)
    if use_nugget:
        u2_med = float(np.median(np.concatenate(
            [np.asarray(ds[2]) ** 2 for ds in datasets])))
        base["log_nug"] = np.log(max(u2_med, 1e-6))
    lat_ref = float(np.mean([np.asarray(ds[0])[:, 1].mean() for ds in datasets]))
    keys = list(FORM_PARAMS[form]) + (["log_nug"] if use_nugget else [])
    if s2_fixed is not None:
        keys = [k for k in keys if k != "log_s2"]
    raw = torch.tensor([base[k] for k in keys], dtype=DT, device=DEV, requires_grad=True)
    data = []
    with torch.no_grad():
        for X, d, u, m in datasets:
            Xt = torch.as_tensor(np.asarray(X), dtype=DT, device=DEV).reshape(-1, 4)
            y = torch.as_tensor(np.asarray(d) - np.asarray(m), dtype=DT, device=DEV)
            u2 = torch.as_tensor(np.asarray(u) ** 2, dtype=DT, device=DEV)
            cx = KM_LON * np.cos(np.radians(lat_ref))
            dlon = (Xt[:, 0, None] - Xt[None, :, 0]) * cx
            dlat = (Xt[:, 1, None] - Xt[None, :, 1]) * KM_LAT
            dh = torch.sqrt(dlon ** 2 + dlat ** 2 + 1e-12)
            dz = (Xt[:, 2, None] - Xt[None, :, 2]).abs()
            dt = ((Xt[:, 3, None] - Xt[None, :, 3]) / SEC_DAY).abs()
            eye = torch.eye(len(y), dtype=DT, device=DEV)
            data.append((dh, dz, dt, y, u2, eye))
    opt = torch.optim.Adam([raw], lr=lr)
    fixed = ({"log_s2": torch.tensor(float(np.log(s2_fixed)), dtype=DT, device=DEV)}
             if s2_fixed is not None else {})
    kern = Kernel4D(form, {**fixed, **{kk: raw[i] for i, kk in enumerate(keys)
                                       if kk != "log_nug"}}, lat_ref)
    nug_i = keys.index("log_nug") if use_nugget else None

    def loss():
        tot = 0.0
        for dh, dz, dt, y, u2, eye in data:
            K = kern.k_from_dh(dh, dz, dt) + torch.diag(u2)
            if use_nugget:
                K = K + torch.exp(raw[nug_i]) * eye
            K = K + 1e-8 * eye
            L = torch.linalg.cholesky(K)
            alpha = torch.cholesky_solve(y[:, None], L).squeeze(-1)
            tot = tot + 0.5 * (y @ alpha + 2 * torch.log(torch.diag(L)).sum()
                               + len(y) * np.log(2 * np.pi))
        return tot

    trace = []
    best, bad = np.inf, 0
    for it in range(n_iter):
        opt.zero_grad()
        l = loss()
        l.backward()
        opt.step()
        lv = float(l)
        trace.append(lv)
        if lv < best * (1 - 1e-4):
            best, bad = lv, 0
        else:
            bad += 1
            if bad >= patience:
                break
        if verbose and it % 40 == 0:
            print(f"    hp iter {it}: -ΣlogML={lv:.1f}", flush=True)
    final_vals = raw.detach().cpu().numpy()
    fin = {kk: float(v) for kk, v in zip(keys, final_vals) if kk != "log_nug"}
    if s2_fixed is not None:
        fin["log_s2"] = float(np.log(s2_fixed))
    kern = Kernel4D(form, fin, lat_ref)
    lmls = []
    with torch.no_grad():
        for dh, dz, dt, y, u2, eye in data:
            K = kern.k_from_dh(dh, dz, dt) + torch.diag(u2)
            if use_nugget:
                K = K + torch.exp(raw[nug_i]) * eye
            K = K + 1e-8 * eye
            L = torch.linalg.cholesky(K)
            alpha = torch.cholesky_solve(y[:, None], L).squeeze(-1)
            lmls.append(float(-0.5 * (y @ alpha + 2 * torch.log(torch.diag(L)).sum()
                                      + len(y) * np.log(2 * np.pi))))
    extra = {}
    if use_nugget:
        extra["log_nug"] = float(raw[nug_i].detach())
    return kern, lmls, {"trace": trace, "n_iter": len(trace), **extra}

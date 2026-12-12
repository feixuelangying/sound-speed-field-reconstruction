import numpy as np

ANCHOR_Z = np.array([
    0, 5, 10, 15, 20, 30, 40, 50, 60, 75, 90, 110, 130, 160, 200,
    250, 300, 350, 420, 500, 600, 750, 900, 1100, 1300, 1600, 2000], dtype=float)


def anchor_pick(z_prof):
    z_prof = np.asarray(z_prof, dtype=float)
    if len(z_prof) == 0:
        return np.array([], dtype=int)
    idx = np.abs(z_prof[:, None] - ANCHOR_Z[None, :]).argmin(axis=0)
    return np.unique(idx)


def anchor_indices(ps, prof_ids):
    out = []
    for ip in prof_ids:
        sl = ps.slice(int(ip))
        z = ps.obs_z()[sl]
        out.append(sl.start + anchor_pick(z))
    return np.concatenate(out) if out else np.array([], dtype=int)

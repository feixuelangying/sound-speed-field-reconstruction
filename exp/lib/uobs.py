import os
import numpy as np
import pandas as pd

from .. import config as C
from . import physics

ZBANDS = [(0, 30), (30, 60), (60, 125), (125, 350), (350, 800), (800, 2000)]
ZB_NAMES = [f"{a}-{b}" for a, b in ZBANDS]
BAND_CENTERS = np.array([(a + b) / 2 for a, b in ZBANDS])

SPEC_U_T = np.array([0.010, 0.007, 0.005, 0.005, 0.005, 0.005])
SPEC_U_S = np.array([0.010, 0.007, 0.005, 0.005, 0.005, 0.005])


def load_uobs():
    uT = SPEC_U_T.copy()
    uS = SPEC_U_S.copy()
    src = "typeB_spec_primary"
    path = os.path.join(C.RESULTS, "exp1", "uobs_match_summary.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        sub = df[df["win"] == "w24h50km"]
        if len(sub):
            wt, ws = [], []
            for bi, name in enumerate(ZB_NAMES):
                r = sub[sub["band"] == name]
                if len(r):
                    wt.append(float(r["within_mad_T_median"].iloc[0]))
                    ws.append(float(r["within_mad_S_median"].iloc[0]))
                else:
                    wt.append(SPEC_U_T[bi])
                    ws.append(SPEC_U_S[bi])
            uT = np.maximum(np.array(wt), SPEC_U_T)
            uS = np.maximum(np.array(ws), SPEC_U_S)
            src = "exp1_within_mad_with_spec_floor"
    return uT, uS, src


def band_index(z):
    b = np.full(len(z), -1, dtype=int)
    for bi, (z0, z1) in enumerate(ZBANDS):
        b[(z >= z0) & (z < z1)] = bi
    return b


def u_obs_c(T, S, p, z, lat=None):
    uT_by_band, uS_by_band, _ = load_uobs()
    z = np.asarray(z, dtype=float)
    T = np.asarray(T, dtype=float)
    S = np.asarray(S, dtype=float)
    p = np.asarray(p, dtype=float)
    bi = np.clip(band_index(z), 0, 5)
    uT = uT_by_band[bi]
    uS = uS_by_band[bi]
    dcdT, dcdS, _ = physics.sound_speed_jacobian(T, S, p)
    return np.sqrt((dcdT * uT) ** 2 + (dcdS * uS) ** 2)

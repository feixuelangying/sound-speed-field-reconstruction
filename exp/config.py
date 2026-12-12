import os
from pathlib import Path
import numpy as np

ROOT = str(Path(__file__).resolve().parents[1])
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(RESULTS, "cache")
LOGS = os.path.join(ROOT, "logs")
WEIGHTS = os.path.join(ROOT, "weights")

MAIN_K_JSON = os.path.join(RESULTS, "frozen", "k_main.json")

HYCOM_NC = os.path.join(DATA, "hycom_TS.nc")
ARGO_CSV = os.path.join(DATA, "Argo", "argo_hits_in_box.csv")
ARGO_DIR = os.path.join(DATA, "Argo", "profiles")
CTD_NC = os.path.join(DATA, "CTD", "master_ctd_box.nc")

SEED = 42
SOUND_SPEED_EQ = "chen-millero"
HYCOM_EPOCH = np.datetime64("2000-01-01T00:00:00")
Z_MAX = 2000.0

QC_GOOD = ("1", "2", "5", "8")
T_RANGE = (-2.5, 33.0)
S_RANGE = (24.0, 42.0)
SPIKE_FACTOR = 6.0
SPIKE_ABS_T = 0.30
SPIKE_ABS_S = 0.15

OUT_Z_GRID = np.array([
    0, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 175, 200,
    225, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 1100,
    1200, 1400, 1600, 1800, 2000], dtype=float)

CTD_U_T = 0.002
CTD_U_S = 0.003

ARGO_U_T = 0.005
ARGO_U_S = 0.005

def result_dir(exp_id):
    d = os.path.join(RESULTS, exp_id)
    os.makedirs(d, exist_ok=True)
    return d

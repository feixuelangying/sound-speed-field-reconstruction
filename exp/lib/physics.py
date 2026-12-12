import numpy as np
import seawater as sw
import gsw


def sound_speed(T, S, p, eq="chen-millero"):
    T = np.asarray(T, dtype=float)
    S = np.asarray(S, dtype=float)
    p = np.asarray(p, dtype=float)
    if eq == "chen-millero":
        return sw.svel(S, T, p)
    if eq == "gsw":
        return gsw.sound_speed(S, T, p)
    if eq == "mackenzie":
        D = z_from_p(p, lat=20.0)
        c = (1448.96 + 4.591 * T - 5.304e-2 * T**2 + 2.374e-4 * T**3
             + 1.340 * (S - 35.0) + 1.630e-2 * D + 1.675e-7 * D**2
             - 1.025e-2 * T * (S - 35.0) - 7.139e-13 * T * D**3)
        return c
    raise ValueError(eq)


def z_from_p(p, lat):
    return -gsw.z_from_p(np.asarray(p, dtype=float), np.asarray(lat, dtype=float))


def p_from_z(z, lat):
    return gsw.p_from_z(-np.asarray(z, dtype=float), np.asarray(lat, dtype=float))


def sound_speed_jacobian(T, S, p, eq="chen-millero", hT=0.05, hS=0.05, hP=5.0):
    T = np.asarray(T, dtype=float); S = np.asarray(S, dtype=float); p = np.asarray(p, dtype=float)
    dc_dT = (sound_speed(T + hT, S, p, eq) - sound_speed(T - hT, S, p, eq)) / (2 * hT)
    dc_dS = (sound_speed(T, S + hS, p, eq) - sound_speed(T, S - hS, p, eq)) / (2 * hS)
    dc_dp = (sound_speed(T, S, p + hP, eq) - sound_speed(T, S, p - hP, eq)) / (2 * hP)
    return dc_dT, dc_dS, dc_dp

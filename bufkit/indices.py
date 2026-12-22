"""Sounding indices BUFKIT expects in the STNPRM block (CAPE, LI, K, SWEAT, ...)."""
from __future__ import annotations

import threading

import numpy as np

# MetPy's parcel ascent uses a scipy routine that is not thread-safe.
_METPY_LOCK = threading.Lock()

_STNPRM = ["SHOW", "LIFT", "SWET", "KINX", "LCLP", "PWAT", "TOTL", "CAPE",
           "LCLT", "CINS", "EQLV", "LFCT", "BRCH"]


def _sat_vapor_pa(Tc):
    """Saturation vapor pressure (Pa) over water, Bolton (1980)."""
    return 611.2 * np.exp(17.67 * Tc / (Tc + 243.5))


def _dewpoint_c(P_pa, SH):
    """Dewpoint (degC) from specific humidity (kg/kg) and pressure (Pa)."""
    SH = np.clip(SH, 1e-9, None)
    e = SH * P_pa / (0.622 + 0.378 * SH)          # vapor pressure, Pa
    e = np.clip(e, 1e-3, None)
    ln = np.log(e / 611.2)
    return 243.5 * ln / (17.67 - ln)


def _relhum(P_pa, Tk, SH):
    """Relative humidity (%) from SH and pressure, clipped to (1, 100]."""
    SH = np.clip(SH, 1e-9, None)
    e = SH * P_pa / (0.622 + 0.378 * SH)
    es = _sat_vapor_pa(Tk - 273.15)
    return np.clip(100.0 * e / es, 1.0, 100.0)


def _wetbulb_psychro(P_pa, Tc, Tdc):
    """Isobaric (psychrometric) wet-bulb temperature (degC), vectorized.

    Solves  e(Td) = es(Tw) - gamma*P*(T - Tw)  by a few Newton iterations.
    Valid across the whole atmosphere (unlike Stull 2011, which yields Tw > T in
    cold/dry upper levels — that bug crashed BUFKIT with run-time error 5).
    Result is physically clamped to [Td, T].
    """
    P_hpa = P_pa / 100.0
    e = _sat_vapor_pa(Tdc) / 100.0                # actual vapor pressure, hPa
    Tw = 0.5 * (Tc + Tdc)                          # initial guess
    for _ in range(8):
        es = _sat_vapor_pa(Tw) / 100.0
        des = es * 17.67 * 243.5 / (Tw + 243.5) ** 2          # d(es)/dTw
        gamma = 6.60e-4 * (1.0 + 0.00115 * Tw)               # psychrometer "constant"
        f = es - gamma * P_hpa * (Tc - Tw) - e
        fp = des + gamma * P_hpa                              # ~d f/dTw
        Tw = Tw - f / fp
    return np.clip(Tw, Tdc, Tc)


def _cloud_frac_rh(rh, rh_crit=80.0):
    """Diagnostic cloud fraction (%) from relative humidity.

    RRFS BUFR carries the cloud-cover descriptor (020198) but leaves it empty, so
    every level would be missing. BUFKIT requires a populated CFRL column — an
    all-missing one crashes it on load (run-time error 5). Real model .buf files
    always populate CFRL, so we diagnose it from RH (clouds where RH is high), the
    standard fallback when a model doesn't export cloud fraction.
    """
    return np.clip((rh - rh_crit) / (100.0 - rh_crit), 0.0, 1.0) * 100.0


def _thetae_bolton(P_pa, Tk, Tdc, SH):
    """Equivalent potential temperature (K), Bolton (1980) eq. 38/43."""
    SH = np.clip(SH, 1e-9, None)
    r = SH / (1.0 - SH)                            # mixing ratio kg/kg
    r_gkg = r * 1000.0
    Tdk = Tdc + 273.15
    # temperature at the LCL (Bolton eq. 15)
    TL = 56.0 + 1.0 / (1.0 / (Tdk - 56.0) + np.log(Tk / Tdk) / 800.0)
    p_hpa = P_pa / 100.0
    theta_dl = Tk * (1000.0 / p_hpa) ** (0.2854 * (1.0 - 0.28e-3 * r_gkg))
    return theta_dl * np.exp((3.376 / TL - 0.00254) * r_gkg * (1.0 + 0.81e-3 * r_gkg))


def _sweat_index(P_hPa, Tdc, U_ms, V_ms, totl):
    """SWEAT index (Miller 1972). Winds in knots; directional term gated by the
    standard veering/speed conditions. Returns nan if 850/500 unavailable."""
    if totl != totl:
        return np.nan
    Pa = P_hPa[::-1]                       # ascending for np.interp
    def at(pl, X): return float(np.interp(pl, Pa, X[::-1]))
    if P_hPa.min() > 500 or P_hPa.max() < 850:
        return np.nan
    td850 = at(850, Tdc)
    u850, v850 = at(850, U_ms), at(850, V_ms)
    u500, v500 = at(500, U_ms), at(500, V_ms)
    KT = 1.943844
    spd850 = np.hypot(u850, v850) * KT
    spd500 = np.hypot(u500, v500) * KT
    dir850 = (270.0 - np.degrees(np.arctan2(v850, u850))) % 360.0
    dir500 = (270.0 - np.degrees(np.arctan2(v500, u500))) % 360.0
    term_td = 12.0 * max(td850, 0.0)
    term_tt = 20.0 * max(totl - 49.0, 0.0)
    shear = 0.0
    if (130 <= dir850 <= 250 and 210 <= dir500 <= 310
            and (dir500 - dir850) > 0 and spd850 >= 15 and spd500 >= 15):
        shear = 125.0 * (np.sin(np.radians(dir500 - dir850)) + 0.2)
    return float(term_td + term_tt + 2.0 * spd850 + spd500 + shear)


def _bulk_richardson(cape, U_ms, V_ms, hght_m):
    """Bulk Richardson Number = CAPE / (0.5 * shear^2), shear = |meanwind(0-6km)
    - meanwind(0-500m)| (m/s). Returns nan for tiny shear (avoids blow-up)."""
    if cape is None or cape != cape or cape <= 0:
        return np.nan
    agl = hght_m - hght_m[0]
    def mean(lo, hi):
        m = (agl >= lo) & (agl <= hi)
        return (U_ms[m].mean(), V_ms[m].mean()) if m.any() else (np.nan, np.nan)
    u6, v6 = mean(0, 6000); u0, v0 = mean(0, 500)
    shear = np.hypot(u6 - u0, v6 - v0)
    if not np.isfinite(shear) or shear < 1.0:
        return np.nan
    return float(cape / (0.5 * shear * shear))


def _convective_indices(P_hPa, Tc, Tdc):
    """Compute BUFKIT STNPRM indices from a profile (surface-first, P descending).

    One surface-based parcel ascent, reused for CAPE/CIN/LI/LFC/EL. Wrapped so
    any failure (bad profile, MetPy edge case) yields NaN for that field rather
    than aborting the whole file. SWET/BRCH are left NaN (need layer winds).
    """
    out = {k: np.nan for k in _STNPRM}
    try:
        from metpy.calc import (parcel_profile, cape_cin, lifted_index, lcl, lfc, el,
                                 precipitable_water, k_index, total_totals_index,
                                 showalter_index)
        from metpy.units import units
        # need monotonically decreasing pressure and finite T/Td
        good = np.isfinite(P_hPa) & np.isfinite(Tc) & np.isfinite(Tdc)
        P_hPa, Tc, Tdc = P_hPa[good], Tc[good], Tdc[good]
        if len(P_hPa) < 5 or P_hPa[0] <= P_hPa[-1]:
            return out
        Tdc = np.minimum(Tdc, Tc)                  # dewpoint can't exceed temp
        p = P_hPa * units.hPa
        T = Tc * units.degC
        Td = Tdc * units.degC
        with _METPY_LOCK:
            prof = parcel_profile(p, T[0], Td[0]).to("degC")
            cape, cin = cape_cin(p, T, Td, prof)
            li = lifted_index(p, T, prof)
            lclp, lclt = lcl(p[0], T[0], Td[0])
            try:    lfcp, _ = lfc(p, T, Td, parcel_temperature_profile=prof)
            except Exception: lfcp = None
            try:    elp, _ = el(p, T, Td, parcel_temperature_profile=prof)
            except Exception: elp = None
            pwat = precipitable_water(p, Td)
            kidx = k_index(p, T, Td)
            tt = total_totals_index(p, T, Td)
            try:    shx = showalter_index(p, T, Td)
            except Exception: shx = None
        out["CAPE"] = max(float(cape.m_as("joule/kilogram")), 0.0)
        out["CINS"] = float(cin.m_as("joule/kilogram"))
        out["LIFT"] = float(np.ravel(li.m)[0])
        out["LCLP"] = float(lclp.m_as("hPa"))
        out["LCLT"] = float(lclt.m_as("kelvin"))     # BUFKIT expects LCL temp in KELVIN, not degC
        out["PWAT"] = float(pwat.m_as("millimeter"))
        out["KINX"] = float(kidx.m_as("degC"))      # K-index is absolute degC (~20-40)
        out["TOTL"] = float(tt.m_as("delta_degC"))
        if lfcp is not None and np.isfinite(lfcp.m): out["LFCT"] = float(lfcp.m_as("hPa"))
        if elp  is not None and np.isfinite(elp.m):  out["EQLV"] = float(elp.m_as("hPa"))
        if shx  is not None: out["SHOW"] = float(np.ravel(shx.m)[0])
        # LFC and EL must be all-or-nothing: BUFKIT crashes (run-time error 5) on an
        # EL with no LFC. MetPy's el() can return a spurious EL for marginal/capped
        # parcels where lfc() gives up — drop both if either is missing.
        if not (np.isfinite(out["LFCT"]) and np.isfinite(out["EQLV"])):
            out["LFCT"] = out["EQLV"] = np.nan
    except Exception:
        pass
    return out

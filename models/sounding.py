"""Turn one station's column of model values into a BUFKIT sounding."""
from __future__ import annotations

import numpy as np
import pandas as pd
from metpy.calc import (equivalent_potential_temperature,
                        relative_humidity_from_dewpoint, wet_bulb_temperature,
                        wind_direction, wind_speed)
from metpy.units import units

from bufkit.indices import (_bulk_richardson, _cloud_frac_rh, _convective_indices,
                            _sweat_index)
from bufkit.parser import Sounding

SNPARM = ["PRES", "TMPC", "TMWC", "DWPC", "THTE", "DRCT", "SKNT", "OMEG", "CFRL", "HGHT"]
STNPRM = ["SHOW", "LIFT", "SWET", "KINX", "LCLP", "PWAT", "TOTL", "CAPE",
          "LCLT", "CINS", "EQLV", "LFCT", "BRCH"]
SFC_PARAMS = ["PMSL", "PRES", "SKTC", "STC1", "SNFL", "WTNS", "P01M", "C01M", "STC2",
              "LCLD", "MCLD", "HCLD", "SNRA", "UWND", "VWND", "R01M", "BFGR", "T2MS",
              "Q2MS", "WXTS", "WXTP", "WXTZ", "WXTR", "USTM", "VSTM", "HLCY", "SLLH",
              "WSYM", "CDBP", "VSBK", "TD2M"]


def build_sounding(pts, fff, cycle_dt, stid, stnm, lat0, lon0, sfc, keep_levels):
    """pts: dict role->{lvl: value}; sfc: surface scalars; keep_levels: a FIXED
    isobaric level set (hPa), above the lowest surface pressure across all fhrs,
    so every sounding has an IDENTICAL level count — BUFKIT requires uniform
    levels (varying counts -> run-time error 9, subscript out of range). Anchored
    at the surface (first level = surface PRES=psfc, HGHT=SELV) like real files."""
    kl = keep_levels
    Piso = np.array(kl, dtype=float)
    Tk = np.array([pts["T"][l] for l in kl])
    dpd = np.array([pts["DPD"][l] for l in kl])
    U = np.array([pts["U"][l] for l in kl])
    V = np.array([pts["V"][l] for l in kl])
    GH = np.array([pts["GH"][l] for l in kl])
    W = np.array([pts["W"][l] for l in kl])
    Tdk = Tk - dpd                      # dewpoint depression -> dewpoint (K)

    psfc = sfc["psfc"]                   # hPa
    selv = sfc["hgt"]                    # model surface geopotential height (m) = SELV
    have_sfc = all(np.isfinite(x) for x in (psfc, sfc["t2k"], sfc["td2k"], selv))
    if have_sfc:                         # all kl are above ground by construction
        P_a = np.concatenate([[psfc], Piso])
        Tk_a = np.concatenate([[sfc["t2k"]], Tk])
        Tdk_a = np.concatenate([[sfc["td2k"]], Tdk])
        U_a = np.concatenate([[sfc["u10"]], U])
        V_a = np.concatenate([[sfc["v10"]], V])
        GH_a = np.concatenate([[selv], GH])
        W_a = np.concatenate([[0.0], W])
    else:                               # fallback: isobaric only, no surface anchor
        P_a, Tk_a, Tdk_a = Piso, Tk, Tdk
        U_a, V_a, GH_a, W_a = U, V, GH, W
        selv = selv if np.isfinite(selv) else 0.0

    Tdk_a = np.minimum(Tdk_a, Tk_a)     # enforce Td <= T invariant
    Pq = P_a * units.hPa
    Tkq = Tk_a * units.kelvin
    Tdkq = Tdk_a * units.kelvin
    uq = U_a * units("m/s")
    vq = V_a * units("m/s")

    Tc = Tkq.to("degC").m
    Tdc = Tdkq.to("degC").m
    drct = wind_direction(uq, vq).m
    sknt = wind_speed(uq, vq).to("knots").m
    thte = equivalent_potential_temperature(Pq, Tkq, Tdkq).m
    tmwc = wet_bulb_temperature(Pq, Tkq, Tdkq).to("degC").m
    rh = relative_humidity_from_dewpoint(Tkq, Tdkq).to("dimensionless").m * 100.0

    # RDPS/HRDPS publish vertical velocity at only a few mandatory levels (RGEM
    # 850/700/500/250 hPa; HRDPS adds 1000). Zero-filling every other level flatlines
    # the boundary layer and leaves isolated spikes at the published levels — the
    # "wonky" near-surface omega. Instead reconstruct a smooth profile: linear in
    # pressure between the published levels, anchored to 0 at the surface (kinematic
    # w -> 0 at the ground) and 0 at the top of the column (negligible stratospheric
    # omega). The surface anchor (W_a[0] = 0) and an added top anchor bracket the
    # whole column so every level is interpolated, never extrapolated; BUFKIT still
    # gets a fully-populated OMEG column (its no-crash requirement).
    finite = np.isfinite(W_a)
    xp, fp = P_a[finite], W_a[finite]
    if not finite[-1]:                  # nothing published at the top: assume 0
        xp, fp = np.append(xp, P_a[-1]), np.append(fp, 0.0)
    if len(xp) >= 2:
        order = np.argsort(xp)
        omeg = np.interp(P_a, xp[order], fp[order])
    else:
        omeg = np.zeros_like(P_a)

    levels = pd.DataFrame({
        "PRES": Pq.m, "TMPC": Tc, "TMWC": tmwc, "DWPC": Tdc, "THTE": thte,
        "DRCT": drct, "SKNT": sknt, "OMEG": omeg,
        "CFRL": _cloud_frac_rh(rh), "HGHT": GH_a,
    })[SNPARM]

    # convective indices — reuse the RRFS decoder's MetPy routines so BUFKIT shows
    # real CAPE/LIFT/SHOW/etc. (paired LFCT/EQLV dropped together when no LFC).
    P_hPa = Pq.m
    um, vm = uq.to("m/s").m, vq.to("m/s").m
    derived = _convective_indices(P_hPa, Tc, Tdc)
    derived["SWET"] = _sweat_index(P_hPa, Tdc, um, vm, derived.get("TOTL", np.nan))
    derived["BRCH"] = _bulk_richardson(derived.get("CAPE"), um, vm, GH_a)

    valid = (cycle_dt + pd.Timedelta(hours=fff)).to_pydatetime()
    return Sounding(stid=stid, stnm=stnm, valid_time=valid, slat=lat0, slon=lon0,
                    selv=int(round(selv)), derived=derived, levels=levels)

"""
Task 12: how much the 50:50 directional coupler's split moves with fabrication errors and
wavelength.

Model. Light launched in one arm ends up in the other with cross = sin^2(phi), where

    phi = alpha * (pi dn / lambda) * (L + 2 beta L_eq)

dn is the supermode splitting at the coupler gap, L the straight length and L_eq the
straight length each S-bend is equivalent to (integral of exp(-(g(x) - g) / g0) along the
S-bend, g0 = local decay length of dn(g)). alpha and beta calibrate the mode-solver model to
the two 3D FDTD runs of task 11 (straight section and S-bends respectively); the nominal
design then reproduces FDTD exactly, and the perturbed cases assume the same calibration.

Fabrication parameters (local mode solves, no credits; ~20 solves, ~10 min):
    width error dw: lithography / etch bias. Arm centres are fixed by the mask, so the width
                    grows by dw and the gap shrinks by dw.
    SiN thickness of each stripe, and the oxide spacing between the two stripes.
Wavelength: taken directly from the FDTD spectrum (dc_fdtd/dc_fdtd_L<length>.csv).

A Monte Carlo then combines the fabrication errors with ASSUMED 1-sigma values
(SIGMA below; replace them with a foundry's figures when known).

Writes simulations/sin/dc_tolerance/ (solves, sweeps, Monte Carlo summary, figure).
Solves already in the CSV are skipped, so an interrupted run continues.

Run from the repository root:
    uv run --group sim python -m simulations.sin.dc_tolerance
    uv run --group sim python -m simulations.sin.dc_tolerance --plot-only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from simulations.sin import sin_common as sc

OUT = Path(__file__).with_name("dc_tolerance")
C = sc.CONSTANTS
W, G, T, SEP = C["wg_width"], C["dc_gap"], C["sin_thickness"], C["sin_gap"]
L_DESIGN = C["dc_length"]
MARGIN = 5.0
DG = 0.2            # um: second gap for the local decay length of dn(g)

# Sweeps: values must keep every interface on the solver grid (20 nm lateral, 5 nm vertical)
SWEEPS = {
    "dw": [-0.08, -0.04, 0.0, 0.04, 0.08],        # um, width error (gap changes by -dw)
    "sin_t": [0.060, 0.065, 0.070],               # um, each stripe
    "sin_gap": [0.225, 0.250, 0.275],             # um, oxide between the stripes
}
LABELS = {"dw": "Width error Δw (nm; gap −Δw)", "sin_t": "SiN stripe thickness (nm)", "sin_gap": "Oxide between stripes (nm)"}
NOMINAL = {"dw": 0.0, "sin_t": T, "sin_gap": SEP}
SIGMA = {"dw": 0.020, "sin_t": 0.0015, "sin_gap": 0.010}   # ASSUMED 1-sigma fabrication spread (um)
N_MC = 20000


# ----------------------------------------------------------------------------------
# Mode solves
# ----------------------------------------------------------------------------------
def solve_dn(gap: float, width: float, sin_t: float, sin_gap: float) -> float:
    ms = sc.mode_solver(sc.coupled_pair(gap, width, sin_t, sin_gap), num_modes=2,
                        span_y=2 * width + gap + 2 * MARGIN, core_width=2 * width + gap,
                        target_neff=C["wg_neff"], sin_t=sin_t, sin_gap=sin_gap)
    d = ms.solve()
    y = np.asarray(d.Ey.y)
    n = {}
    for m in range(2):
        if sc.te_fraction(d, m) < 0.5:
            raise RuntimeError(f"mode {m} is not TE-like (gap {gap}, width {width}, t {sin_t}, sep {sin_gap})")
        ey = np.squeeze(d.Ey.isel(f=0, mode_index=m).values)
        iz = np.argmax(np.abs(ey).max(axis=0))
        right = ey[np.argmin(np.abs(y - (gap + width) / 2)), iz]
        left = ey[np.argmin(np.abs(y + (gap + width) / 2)), iz]
        n["even" if np.real(right * np.conj(left)) > 0 else "odd"] = float(d.n_complex.isel(f=0, mode_index=m).values.real)
    if set(n) != {"even", "odd"}:
        raise RuntimeError("did not find one even and one odd TE supermode")
    return n["even"] - n["odd"]


def cases() -> list[dict]:
    out = []
    for p, vals in SWEEPS.items():
        for v in vals:
            c = dict(NOMINAL, param=p)
            c[p] = v
            if p != "dw" and np.isclose(v, NOMINAL[p]):
                continue                       # nominal is solved once, under "dw"
            out.append(c)
    return out


def run_solves() -> pd.DataFrame:
    csv = OUT / "dc_tolerance_solves.csv"
    df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    for c in cases():
        w, g = W + c["dw"], G - c["dw"]
        for gap in (g, g + DG):
            key = dict(width=round(w, 4), gap=round(gap, 4), sin_t=round(c["sin_t"], 4), sin_gap=round(c["sin_gap"], 4))
            if not df.empty and (df[list(key)].round(4) == pd.Series(key)).all(axis=1).any():
                continue
            print(f"width {w:.3f}  gap {gap:.3f}  t {c['sin_t'] * 1e3:.0f} nm  sep {c['sin_gap'] * 1e3:.0f} nm ...", flush=True)
            row = dict(key, dn=solve_dn(gap, w, c["sin_t"], c["sin_gap"]))
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            df.to_csv(csv, index=False)        # checkpoint
    return df


# ----------------------------------------------------------------------------------
# Coupled-mode model, calibrated to FDTD
# ----------------------------------------------------------------------------------
def s_bend_eq(gap: float, width: float, g0: float) -> float:
    """Straight length one S-bend is equivalent to. Arm centres follow the cell's profile
    from (width + gap) apart to dc_port_separation apart."""
    t = np.linspace(0, 1, 20001)
    prof = t - np.sin(2 * np.pi * t) / (2 * np.pi)
    g = gap + (C["dc_port_separation"] - (width + gap)) * prof
    return float(np.trapezoid(np.exp(-(g - gap) / g0), C["dc_s_bend_length"] * t))


def lookup(solves: pd.DataFrame, width, gap, sin_t, sin_gap) -> tuple[float, float]:
    """dn at the coupler gap and the local decay length g0 for one geometry."""
    def get(gg):
        m = (np.isclose(solves.width, width) & np.isclose(solves.gap, gg)
             & np.isclose(solves.sin_t, sin_t) & np.isclose(solves.sin_gap, sin_gap))
        return float(solves.dn[m].iloc[0])
    d0, d1 = get(gap), get(gap + DG)
    return d0, DG / np.log(d0 / d1)


def fdtd_calibration(dn: float, g0: float) -> tuple[float, float, pd.DataFrame]:
    """alpha, beta from the two FDTD lengths (task 11), and the FDTD spectrum at L_DESIGN."""
    fd = Path(__file__).with_name("dc_fdtd")
    runs = {L: pd.read_csv(fd / f"dc_fdtd_L{L:g}.csv") for L in (166.0, L_DESIGN)}
    wl = C["wavelength"] * 1e3
    phi = {L: np.arcsin(np.sqrt(np.interp(wl, r.wavelength_nm, r.cross_ratio))) for L, r in runs.items()}
    k_f = (phi[166.0] - phi[L_DESIGN]) / (166.0 - L_DESIGN)          # rad per um of straight section
    l_eq_f = (phi[L_DESIGN] / k_f - L_DESIGN) / 2
    alpha = k_f / (np.pi * dn / C["wavelength"])
    beta = l_eq_f / s_bend_eq(G, W, g0)
    return alpha, beta, runs[L_DESIGN]


def cross(dn: float, g0: float, gap: float, width: float, alpha: float, beta: float, length: float = L_DESIGN) -> float:
    phi = alpha * np.pi * dn / C["wavelength"] * (length + 2 * beta * s_bend_eq(gap, width, g0))
    return float(np.sin(phi) ** 2)


def analyse(solves: pd.DataFrame) -> None:
    dn0, g00 = lookup(solves, W, G, T, SEP)
    alpha, beta, spec = fdtd_calibration(dn0, g00)
    print(f"nominal: dn {dn0:.6f}, g0 {g00:.4f} um; FDTD calibration alpha {alpha:.4f}, beta {beta:.4f}")
    print(f"nominal cross (model = FDTD by construction): {cross(dn0, g00, G, W, alpha, beta):.4f}")

    rows = []
    for c in cases() + [dict(NOMINAL, param=p) for p in ("sin_t", "sin_gap")]:
        w, g = W + c["dw"], G - c["dw"]
        dn, g0 = lookup(solves, w, g, c["sin_t"], c["sin_gap"])
        rows.append(dict(param=c["param"], value=c[c["param"]], dn=dn, g0=g0,
                         cross=cross(dn, g0, g, w, alpha, beta)))
    sw = pd.DataFrame(rows).sort_values(["param", "value"]).reset_index(drop=True)
    sw.to_csv(OUT / "dc_tolerance_sweeps.csv", index=False)
    print(sw.round(5).to_string(index=False))

    # Monte Carlo: each parameter shifts ln(dn) and g0 independently (interpolated along its
    # sweep); the effects add, then the model gives the split.
    rng = np.random.default_rng(1)
    ln_dn, g0 = np.full(N_MC, np.log(dn0)), np.full(N_MC, g00)
    samples = {}
    for p, s in SIGMA.items():
        x = NOMINAL[p] + s * rng.standard_normal(N_MC)
        samples[p] = x
        sp = sw[sw.param == p]
        ln_dn += np.interp(x, sp.value, np.log(sp.dn), left=np.nan, right=np.nan) - np.log(dn0)
        g0 += np.interp(x, sp.value, sp.g0, left=np.nan, right=np.nan) - g00
    ok = np.isfinite(ln_dn) & np.isfinite(g0)          # drop the few samples outside the sweeps
    dw = samples["dw"][ok]
    mc = np.array([cross(np.exp(a), b, G - d, W + d, alpha, beta) for a, b, d in zip(ln_dn[ok], g0[ok], dw)])
    # one-at-a-time sensitivities around nominal (split points per unit)
    sens = {}
    for p in SIGMA:
        sp = sw[sw.param == p]
        sens[p] = float(np.gradient(sp.cross.to_numpy(), sp.value.to_numpy())[np.argmin(np.abs(sp.value - NOMINAL[p]))])
    wl = spec.wavelength_nm.to_numpy()
    sens_wl = float(np.gradient(spec.cross_ratio.to_numpy(), wl)[np.argmin(np.abs(wl - C["wavelength"] * 1e3))])
    summ = pd.DataFrame([dict(param=p, sigma_assumed=SIGMA[p], dcross_per_unit=sens[p],
                              cross_sigma_contribution=abs(sens[p]) * SIGMA[p]) for p in SIGMA]
                        + [dict(param="all (Monte Carlo)", sigma_assumed=np.nan, dcross_per_unit=np.nan,
                                cross_sigma_contribution=float(np.std(mc)))]
                        + [dict(param="wavelength (per nm, FDTD)", sigma_assumed=np.nan, dcross_per_unit=sens_wl * 1e3,
                                cross_sigma_contribution=np.nan)])
    summ.to_csv(OUT / "dc_tolerance_summary.csv", index=False)
    print(summ.round(5).to_string(index=False))
    lo, hi = np.percentile(mc, [2.5, 97.5])
    print(f"Monte Carlo ({ok.sum()} samples): cross {np.mean(mc):.4f} ± {np.std(mc):.4f} (1σ); "
          f"95 % within [{lo:.3f}, {hi:.3f}]; {np.mean(np.abs(mc - 0.5) < 0.02) * 100:.0f} % within 50 ± 2 %")
    plot(sw, spec, mc)


def plot(sw: pd.DataFrame, spec: pd.DataFrame, mc: np.ndarray) -> None:
    fig, ax = plt.subplots(1, 5, figsize=(20, 3.8))
    for a, p in zip(ax[:3], SWEEPS):
        sp = sw[sw.param == p]
        a.plot(sp.value * 1e3, sp.cross * 100, "o-")
        a.axvline(NOMINAL[p] * 1e3, color="k", ls=":", lw=0.8)
        a.axvspan((NOMINAL[p] - SIGMA[p]) * 1e3, (NOMINAL[p] + SIGMA[p]) * 1e3, color="C0", alpha=0.1, label="±1σ assumed")
        a.set(xlabel=LABELS[p], ylabel="Cross (%)")
        a.axhline(50, color="gray", ls=":", lw=1)
        a.legend(fontsize=8)
    ax[3].plot(spec.wavelength_nm, spec.cross_ratio * 100, "o-", ms=3)
    ax[3].axhline(50, color="gray", ls=":", lw=1)
    ax[3].axvline(C["wavelength"] * 1e3, color="k", ls=":", lw=0.8)
    ax[3].set(xlabel="Wavelength (nm)", ylabel="Cross (%)", title="Wavelength (3D FDTD)")
    ax[4].hist(mc * 100, bins=60, color="C1")
    ax[4].axvline(50, color="k", ls=":", lw=0.8)
    ax[4].set(xlabel="Cross (%)", ylabel="Samples", title=f"Fabrication Monte Carlo, σ = {np.std(mc) * 100:.1f} %")
    ax[0].set_title("Width / gap (edge bias)")
    ax[1].set_title("SiN thickness")
    ax[2].set_title("Stripe spacing")
    fig.suptitle(f"Directional coupler split at {C['wavelength'] * 1e3:.0f} nm, L = {L_DESIGN:g} µm "
                 "(coupled-mode model calibrated to 3D FDTD)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "dc_tolerance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plot-only", action="store_true", help="re-analyse the saved solves")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    solves = pd.read_csv(OUT / "dc_tolerance_solves.csv") if args.plot_only else run_solves()
    analyse(solves)

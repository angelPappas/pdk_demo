"""
1x2 MMI in Tidy3D: same structure as mmi_fdtd.py (Lumerical), plus the 3-port S-parameter export.

Layout (x = propagation, y = lateral, z = vertical): input lead -> taper (1.0 um -> TAPER_W) -> MMI
(length L, base width W, starting at x = 0) -> two output tapers at y = +-W/4 -> sine S-bends out to a
port separation PORT_SEP -> leads. Widths are ridge BASE widths, 70 deg sidewalls, anisotropic LN
(diag [n_o, n_e, n_o]), 600 nm film / 400 nm ridge / 200 nm slab, 4.7 um BOX, 1.6 um cladding.

    python mmi_tidy3d.py check       # offline: builds the simulations, prints grid size and port modes (free)
    python mmi_tidy3d.py estimate    # uploads, prints the cost of each run, runs nothing
    python mmi_tidy3d.py run         # 2 runs (source at port 1, source at port 2), then writes
                                     #   mmi_tidy3d/mmi_W5.0_L17.5_nominal.dat   (Lumerical S-parameter format,
                                     #   read by mmi_to_cml.py), mmi_tidy3d/results.csv and a plot
    python mmi_tidy3d.py process     # redo the export from the saved simulation data (no cloud cost)

Ports: port 1 = input (left), port 2 = bottom output, port 3 = top output (right), as in the PDK cell.
Mirror symmetry (y -> -y) gives S33 = S22, S13 = S12, S23 = S32; reciprocity gives S21 = S12 etc.,
so two runs give the full 3x3 matrix. The script prints S21/S31 as a check of that symmetry.
Needs: pip install tidy3d shapely   and   tidy3d configure --apikey=YOUR_KEY
"""
import os
import sys

import numpy as np
import pandas as pd
import tidy3d as td
from tidy3d import web

# ---------------- design (um) ----------------
W_MMI, L_MMI = 5.0, 17.5
TAPER_W, TAPER_L = 1.5, 10.0
PORT_SEP, S_LEN, LEAD = 5.0, 20.0, 3.0
WG_BASE = 1.0
ANGLE_DEG = 70.0
FILM_T, RIDGE_H, BOX_T, CLAD_T = 0.6, 0.4, 4.7, 1.6
SLAB_T = FILM_T - RIDGE_H
N_O, N_E, N_SIO2 = 2.2105, 2.1338, 1.444     # LN at 1550 nm (non-dispersive, as in the Lumerical model)
Y_PAD, Z_MIN, Z_MAX = 2.5, -1.0, FILM_T + 0.9
OV = 0.3                                     # part overlap (> sidewall inset 0.146 um) keeps joints closed at the top

# ---------------- simulation ----------------
WL0, WL_MIN, WL_MAX, N_FREQ = 1.55, 1.53, 1.57, 21       # S-parameter band
SRC_MIN, SRC_MAX = 1.52, 1.58                            # source spectrum is a bit wider than the band
DL = (0.03, 0.03, 0.02)                                  # fine grid in the guide region (as in the Lumerical model)
RUN_TIME, SHUTOFF = 2.5e-12, 1e-5
OUT_DIR = "mmi_tidy3d"
NAME = f"mmi_W{W_MMI}_L{L_MMI}_nominal"


def smooth_s(t):
    return t - np.sin(2 * np.pi * t) / (2 * np.pi)


def _poly(pts):
    return np.asarray(pts, float)


def parts():
    """Base outlines (um) of every piece of the device; neighbouring pieces overlap by OV."""
    w0, tw, off = WG_BASE, TAPER_W, W_MMI / 4
    xa = -TAPER_L - LEAD                               # left end of the input lead
    x_o = L_MMI + TAPER_L                              # start of the S-bends
    x_end = x_o + S_LEN + LEAD
    out = []
    out.append(("body", _poly([(0, -W_MMI / 2), (L_MMI, -W_MMI / 2), (L_MMI, W_MMI / 2), (0, W_MMI / 2)])))
    out.append(("lead_in", _poly([(xa - 1.0 - 0, -w0 / 2), (-TAPER_L + OV, -w0 / 2), (-TAPER_L + OV, w0 / 2), (xa - 1.0, w0 / 2)])))
    out.append(("taper_in", _poly([(-TAPER_L, -w0 / 2), (OV, -tw / 2), (OV, tw / 2), (-TAPER_L, w0 / 2)])))
    for sign, tag in ((-1, "bot"), (1, "top")):
        out.append((f"taper_{tag}", _poly([(L_MMI - OV, sign * off - tw / 2), (x_o + OV, sign * off - w0 / 2),
                                           (x_o + OV, sign * off + w0 / 2), (L_MMI - OV, sign * off + tw / 2)])))
        x = np.unique(np.concatenate([np.arange(x_o, x_o + S_LEN, 0.5), [x_o + S_LEN]]))
        y = sign * (off + (PORT_SEP / 2 - off) * smooth_s((x - x_o) / S_LEN))
        # straight stubs at both ends give the overlap with the taper and the lead
        x = np.concatenate([[x_o - OV], x, [x_o + S_LEN + OV]])
        y = np.concatenate([[y[0]], y, [y[-1]]])
        dy = np.gradient(y, x)
        s = np.sqrt(1 + dy ** 2)
        nx, ny = -dy / s, 1 / s
        up = np.column_stack([x + nx * w0 / 2, y + ny * w0 / 2])
        lo = np.column_stack([x - nx * w0 / 2, y - ny * w0 / 2])
        out.append((f"sbend_{tag}", np.vstack([lo, up[::-1]])))
        out.append((f"lead_{tag}", _poly([(x_o + S_LEN - OV, sign * PORT_SEP / 2 - w0 / 2),
                                          (x_end + 1.0, sign * PORT_SEP / 2 - w0 / 2),
                                          (x_end + 1.0, sign * PORT_SEP / 2 + w0 / 2),
                                          (x_o + S_LEN - OV, sign * PORT_SEP / 2 + w0 / 2)])))
    return out, xa, x_end


def build(source_port):
    """source_port = 1 (input, left) or 2 (bottom output, right)."""
    pieces, x0, x1 = parts()
    y_half = PORT_SEP / 2 + WG_BASE / 2 + Y_PAD
    xc, xs = (x0 + x1) / 2, (x1 - x0) / 2
    zc = FILM_T / 2
    xp_l, xp_r = x0 + 0.8, x1 - 0.8                    # port planes (same as the Lumerical model)

    ln = td.AnisotropicMedium(xx=td.Medium(permittivity=N_O ** 2), yy=td.Medium(permittivity=N_E ** 2),
                              zz=td.Medium(permittivity=N_O ** 2))
    sio2 = td.Medium(permittivity=N_SIO2 ** 2)
    big = 1e3
    structs = [
        td.Structure(geometry=td.Box(center=(0, 0, -BOX_T / 2), size=(big, big, BOX_T)), medium=sio2),
        td.Structure(geometry=td.Box(center=(0, 0, FILM_T + CLAD_T / 2), size=(big, big, CLAD_T)), medium=sio2),
        td.Structure(geometry=td.Box(center=(xc, 0, SLAB_T / 2), size=(2 * xs + 4, big, SLAB_T)), medium=ln),
    ]
    for _, verts in pieces:
        structs.append(td.Structure(
            geometry=td.PolySlab(vertices=verts, axis=2, slab_bounds=(SLAB_T, FILM_T), reference_plane="bottom",
                                 sidewall_angle=np.radians(90.0 - ANGLE_DEG)),
            medium=ln))

    freqs = list(np.linspace(td.C_0 / WL_MAX, td.C_0 / WL_MIN, N_FREQ))
    f0 = td.C_0 / WL0
    fwidth = 0.5 * (td.C_0 / SRC_MIN - td.C_0 / SRC_MAX)
    mode_spec = td.ModeSpec(num_modes=2, target_neff=1.86,
                            sort_spec=td.ModeSortSpec(filter_key="TE_fraction", filter_reference=0.5,
                                                      filter_order="over", sort_key="n_eff",
                                                      sort_order="descending"))   # TE0 first
    size = (0, 3.0, 1.8)
    ports = {1: (xp_l, 0.0), 2: (xp_r, -PORT_SEP / 2), 3: (xp_r, PORT_SEP / 2)}
    sx, sy = ports[source_port]
    direction = "+" if source_port == 1 else "-"
    src = td.ModeSource(center=(sx, sy, zc), size=size, direction=direction,
                        source_time=td.GaussianPulse(freq0=f0, fwidth=fwidth),
                        mode_spec=mode_spec, mode_index=0, name="src")
    mons = [td.ModeMonitor(center=(px, py, zc), size=size, freqs=freqs, mode_spec=mode_spec, name=f"p{k}")
            for k, (px, py) in ports.items()]
    mons.append(td.FieldMonitor(center=(xc, 0, zc), size=(2 * xs, 2 * y_half, 0), freqs=[f0], name="field_xy"))
    refine = td.MeshOverrideStructure(
        geometry=td.Box(center=(xc, 0, FILM_T / 2), size=(2 * xs + 2, 2 * y_half - 1.0, FILM_T + 0.2)),
        dl=DL, enforce=True)
    return td.Simulation(
        center=(xc, 0, (Z_MIN + Z_MAX) / 2), size=(2 * xs, 2 * y_half, Z_MAX - Z_MIN),
        grid_spec=td.GridSpec.auto(min_steps_per_wvl=14, wavelength=WL0, override_structures=[refine]),
        structures=structs, sources=[src], monitors=mons,
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
        run_time=RUN_TIME, shutoff=SHUTOFF, medium=sio2)


def sims():
    return {"src_port1": build(1), "src_port2": build(2)}


def check():
    for name, sim in sims().items():
        print(f"{name}: ~{np.prod(sim.grid.num_cells) / 1e6:.0f} M cells, size {tuple(round(s, 1) for s in sim.size)} um")
    # ridge width at the base and at the top of the input lead: should differ by 2*0.4/tan(70) = 0.291 um
    sim = build(1)
    lead = [s for s in sim.structures if isinstance(s.geometry, td.PolySlab)][1].geometry
    for z, tag in ((SLAB_T + 1e-3, "base"), (FILM_T - 1e-3, "top")):
        sh = lead.intersections_plane(z=z)[0]
        b = sh.bounds
        print(f"input lead, ridge width at {tag}: {b[3] - b[1]:.3f} um")


def estimate():
    for name, sim in sims().items():
        tid = web.upload(sim, task_name=f"mmi_{name}", verbose=False)
        print(f"{name}: task {tid}, estimated cost {web.estimate_cost(tid):.2f} FC")


def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    batch = web.Batch(simulations=sims(), verbose=True)
    data = batch.run(path_dir=OUT_DIR)
    process(data)


def process(data=None):
    if data is None:
        data = {n: td.SimulationData.from_file(os.path.join(OUT_DIR, f"{n}.hdf5")) for n in ("src_port1", "src_port2")}

    def amp(sd, mon, d):
        a = sd[mon].amps.sel(direction=d, mode_index=0)
        return np.asarray(a.values, complex), td.C_0 / np.asarray(a.f.values)

    d1, d2 = data["src_port1"], data["src_port2"]
    s11, f = amp(d1, "p1", "-")
    s21, _ = amp(d1, "p2", "+")
    s31, _ = amp(d1, "p3", "+")
    s12, _ = amp(d2, "p1", "-")
    s22, _ = amp(d2, "p2", "+")
    s32, _ = amp(d2, "p3", "+")
    # gauge check: by mirror symmetry S31 must equal S21; a pi flip would mean the port-3 mode has the opposite sign
    flip = np.sign(np.real(np.mean(s31 * np.conj(s21))))
    print(f"S31/S21: |ratio| {np.mean(np.abs(s31) / np.abs(s21)):.3f}, phase diff "
          f"{np.degrees(np.angle(np.mean(s31 * np.conj(s21)))):.1f} deg  (should be ~0); port-3 sign flip applied: {int(flip)}")
    s31, s32 = flip * s31, flip * s32
    print(f"reciprocity: max |S12 - S21| = {np.max(np.abs(s12 - s21)):.3e}")
    S = {(1, 1): s11, (2, 1): s21, (3, 1): s31,
         (1, 2): s21, (2, 2): s22, (3, 2): s32,
         (1, 3): s31, (2, 3): s32, (3, 3): s22}        # reciprocal, mirror symmetric (S33 = S22)
    order = np.argsort(f)
    f = f[order]
    lines = ['["port 1","LEFT"]', '["port 2","RIGHT"]', '["port 3","RIGHT"]']
    for i in (1, 2, 3):
        for j in (1, 2, 3):
            v = S[(i, j)][order]
            ph = np.unwrap(np.angle(v))
            lines.append(f'("port {i}","mode 1",1,"port {j}",1,"transmission")')
            lines.append(f"({len(f)},3)")
            lines += [f"{a:.15e} {b:.15e} {c:.15e}" for a, b, c in zip(f, np.abs(v), ph)]
    dat = os.path.join(OUT_DIR, NAME + ".dat")
    with open(dat, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", dat)

    tb, tt = np.abs(s21[order]) ** 2, np.abs(s31[order]) ** 2
    df = pd.DataFrame(dict(wl_nm=td.C_0 / f * 1e3, T_bot=tb, T_top=tt, split_top=tt / (tt + tb),
                           imbalance_dB=10 * np.log10(tt / tb), excess_loss_dB=-10 * np.log10(tt + tb),
                           return_loss_dB=-10 * np.log10(np.abs(s11[order]) ** 2 + 1e-30))).sort_values("wl_nm")
    df.to_csv(os.path.join(OUT_DIR, "results.csv"), index=False)
    print(df.round(4).to_string(index=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(df.wl_nm, df.T_bot, "o-", ms=3, label="port 2 (bottom)")
    ax[0].plot(df.wl_nm, df.T_top, "o-", ms=3, label="port 3 (top)")
    ax[0].axhline(0.5, color="k", lw=0.6, ls="--")
    ax[0].set_xlabel("wavelength (nm)"); ax[0].set_ylabel("power transmission"); ax[0].legend()
    ax[1].plot(df.wl_nm, df.excess_loss_dB, "o-", ms=3, color="C3")
    ax[1].set_xlabel("wavelength (nm)"); ax[1].set_ylabel("excess loss (dB)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "mmi_spectrum.png"), dpi=200)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"check": check, "estimate": estimate, "run": run, "process": process}[cmd]()
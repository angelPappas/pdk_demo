"""STEP 4 (offline): turn dc_data/*.npz into design numbers, plots and a Touchstone file.
   python 04_analyze.py
Port planes are at the end of the leads (x = +-x_end), so phases refer to the GDS cell edges and the
ring's top straight must be 2*x_end long. Mirror symmetry + reciprocity fill the 4x4 matrix when only the
port-1 launch exists:  [[r,c,th,cr],[c,r,cr,th],[th,cr,r,c],[cr,th,c,r]]  (r=S11, c=S21, th=S31, cr=S41)."""
import glob, re
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import config as cfg

C0 = 299792458.0
files = sorted(glob.glob("dc_data/g*_L*.npz"), key=lambda p: float(re.search(r"_L(\d+\.\d+)", p).group(1)))
if not files:
    raise SystemExit("no dc_data/*.npz found: run 03_run_dc.py first")


def full_matrix(d):
    r, c, th, cr = d["S11"], d["S21"], d["S31"], d["S41"]
    M = np.empty((len(r), 4, 4), complex)
    for i in range(len(r)):
        M[i] = [[r[i], c[i], th[i], cr[i]], [c[i], r[i], cr[i], th[i]],
                [th[i], cr[i], r[i], c[i]], [cr[i], th[i], c[i], r[i]]]
    if "S32" in d:                                    # port-2 launch available: use it for column 2
        M[:, 0, 1] = M[:, 1, 0] = d["S12"]; M[:, 1, 1] = d["S22"]
        M[:, 2, 1] = M[:, 1, 2] = d["S32"]; M[:, 3, 1] = M[:, 1, 3] = d["S42"]
    return M


def loop_amp(L):
    """Amplitude of the loop from port 4 to port 2: 4 bends + the top straight (2*x_end)."""
    xe = L / 2 + cfg.S_LEN + cfg.LEAD
    db = cfg.N_BENDS * cfg.BEND_DB + cfg.STRAIGHT_DB_PER_CM * (2 * xe * 1e-4)
    return 10 ** (-db / 20), db, 2 * xe


def ring_T(M, a, phi):
    """Transmission bus 1->3 of the closed loop (port 4 -> g -> port 2), g = a*exp(i phi)."""
    th, cr, s42, s32 = M[..., 2, 0], M[..., 3, 0], M[..., 3, 1], M[..., 2, 1]
    g = a * np.exp(1j * phi)
    return th + s32 * g * cr / (1 - g * s42)


rows, data = [], {}
for f in files:
    L = float(re.search(r"_L(\d+\.\d+)", f).group(1))
    d = dict(np.load(f)); wl = d["wl_um"]; M = full_matrix(d)
    i0 = int(np.argmin(abs(wl - cfg.LAMBDA0)))
    m = M[i0]
    a, loss_db, l_top = loop_amp(L)
    k2 = abs(m[3, 0]) ** 2                              # |S41|^2 (feeds the ring)
    k2d = abs(m[2, 1]) ** 2                             # |S32|^2 (drains the ring)
    exc = 1 - (abs(m[2, 0]) ** 2 + abs(m[3, 0]) ** 2)
    refl = 10 * np.log10(max(abs(m[0, 0]) ** 2, 1e-12))
    ph = np.degrees(np.angle(m[3, 0] / m[2, 0]))        # cross - through phase
    unit = np.linalg.norm(m.conj().T @ m - np.eye(4))   # 0 for a lossless matrix
    g_crit = abs(m[2, 0]) / abs(m[2, 0] * m[3, 1] - m[2, 1] * m[3, 0])
    R = a / g_crit                                      # 1 = critical, >1 over-, <1 under-coupled
    phis = np.linspace(0, 2 * np.pi, 20001)
    ext = -10 * np.log10(np.min(abs(ring_T(m, a, phis)) ** 2))
    rows.append((L, k2, k2d, exc, refl, ph, unit, R, ext, loss_db))
    data[L] = (wl, M, a)
print("  L(um)  |S41|^2 |S32|^2 excess  S11(dB) cross-thru(deg) unit.err  R=a/a_crit  extinction(dB)  loop loss(dB)")
for r in rows:
    print(f"  {r[0]:5.1f}  {r[1]:.4f}  {r[2]:.4f}  {r[3]:+.4f}  {r[4]:6.1f}   {r[5]:7.1f}        {r[6]:.3f}    {r[7]:6.3f}     {r[8]:6.1f}      {r[9]:.3f}")

Ls = np.array([r[0] for r in rows]); Rs = np.array([r[7] for r in rows])
if len(Ls) >= 2:
    deg = 2 if len(Ls) >= 3 else 1
    fit = np.polyfit(Ls, Rs, deg)
    grid = np.linspace(Ls.min() - 2, Ls.max() + 2, 2001)
    Rg = np.polyval(fit, grid)
    sel = np.where(np.diff(np.sign(Rg - 1.0)) != 0)[0]
    if len(sel):
        L_opt = grid[sel[0]]
        inside = Ls.min() <= L_opt <= Ls.max()
        print(f"\nCritical coupling (R = 1) at L = {L_opt:.2f} um" + ("" if inside else "   (EXTRAPOLATED: add a length)"))
        print("Run 03_run_dc.py --both at this length (set LENGTHS = [L_opt]) for the verification run and the final .s4p.")
    else:
        print("\nR = 1 not reached inside the fitted range: extend LENGTHS.")

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for L, (wl, M, a) in data.items():
    ax[0].plot(wl * 1e3, 100 * abs(M[:, 3, 0]) ** 2, label=f"L = {L:g} um")
    l_loop = loop_amp(L)[2] + 2 * np.pi * cfg.BEND_R                         # um, top straight + 4 bends
    lam = np.linspace(1.5495, 1.5505, 6001)
    Mi = np.array([[np.interp(lam, wl, M[:, i, j].real) + 1j * np.interp(lam, wl, M[:, i, j].imag)
                    for j in range(4)] for i in range(4)]).transpose(2, 0, 1)
    best = min(np.linspace(0, 2 * np.pi, 3601), key=lambda p: abs(ring_T(Mi[len(lam) // 2], a, p)) ** 2)
    T = abs(ring_T(Mi, a, best + 2 * np.pi * cfg.NG * l_loop * (1 / lam - 1 / cfg.LAMBDA0))) ** 2
    ax[2].plot((lam - cfg.LAMBDA0) * 1e6, 10 * np.log10(np.maximum(T, 1e-4)), label=f"L = {L:g} um")
ax[0].axhspan(8, 18, color="#dcefe9", alpha=.6); ax[0].set(xlabel="wavelength (nm)", ylabel="|S41|^2 (%)", title="cross coupling vs wavelength (band = 8-18 %)")
ax[1].plot(Ls, Rs, "o-"); ax[1].axhline(1, color="gray", ls="--")
if len(Ls) >= 2:
    ax[1].plot(grid, Rg, "-", alpha=.4)
ax[1].set(xlabel="coupled straight L (um)", ylabel="R = a / a_crit", title="R = 1 is critical coupling (R>1 over-coupled)")
ax[2].set(xlabel="detuning (pm)", ylabel="transmission (dB)", title="ring spectrum from the S-matrix (resonance pinned at 1550)")
for a_ in ax:
    a_.grid(alpha=.25); a_.legend() if a_ is not ax[1] else None
fig.tight_layout(); fig.savefig("dc_analysis.png", dpi=130)

for L, (wl, M, a) in data.items():                       # Touchstone, 4 ports, RI format, ref 1 ohm-like (unitless)
    with open(f"dc_data/dc_L{L:.1f}.s4p", "w") as fh:
        fh.write("! TFLN racetrack coupler, ports 1 LL, 2 UL, 3 LR, 4 UR; reference planes at the ends of the leads\n")
        fh.write("# HZ S RI R 50\n")
        for i in np.argsort(C0 / (wl * 1e-6)):
            f = C0 / (wl[i] * 1e-6)
            for r in range(4):
                vals = " ".join(f"{M[i, r, c].real:.8e} {M[i, r, c].imag:.8e}" for c in range(4))
                fh.write((f"{f:.6e} " if r == 0 else "    ") + vals + "\n")
print("wrote dc_analysis.png and dc_data/dc_L*.s4p")

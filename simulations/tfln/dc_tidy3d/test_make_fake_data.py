"""TEST ONLY: writes synthetic dc_data/*.npz from coupled-mode theory so 04_analyze.py can be tried without the cloud."""
import numpy as np, os
os.makedirs("dc_data", exist_ok=True)
wl = np.linspace(1.50, 1.60, 21)
dn = 0.0119 * (wl / 1.55) ** 2.0
for L in (3.0, 5.0, 8.0):
    Leq = L + 7.7
    th = np.pi * dn * Leq / wl
    ex = 10 ** (-0.02 / 10)
    ph = np.exp(-1j * 2 * np.pi * 1.86 * (L + 2 * 24) / wl)
    t, k = np.sqrt(ex) * np.cos(th) * ph, -1j * np.sqrt(ex) * np.sin(th) * ph
    np.savez(f"dc_data/g0.40_L{L:.1f}.npz", wl_um=wl, S11=1e-3 + 0 * wl, S21=1e-3 + 0 * wl, S31=t, S41=k)

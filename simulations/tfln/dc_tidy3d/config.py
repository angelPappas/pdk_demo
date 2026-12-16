"""All settings for the racetrack-coupler simulation in one place. Lengths in um."""
# --- coupler cell (symmetric: 4 S-bends) -------------------------------------------
GAP = 0.40                 # edge-to-edge gap at the ridge base, coupled section
LENGTHS = [1.0, 2.0, 3.0, 4.0]  # coupled straight lengths to simulate (first run: 3, 5, 8 -> critical at about 3 um)
PORT_SEP = 4.0             # centre-to-centre separation at the ports
S_LEN = 21.0               # x-length of each sine S-bend (min radius ~55 um)
LEAD = 3.0                 # straight lead after each S-bend; ports sit at the end of the leads
# --- FDTD ---------------------------------------------------------------------------
WL_MIN, WL_MAX, N_FREQ = 1.50, 1.60, 51
RUN_TIME = 4e-12
MIN_STEPS_PER_WL = 18
MESH_DY, MESH_DZ = 0.03, 0.02   # fine mesh around the ridges: needed because TE0/TM0 are nearly degenerate
# --- racetrack loss budget (sets the coupling target) -------------------------------
N_BENDS = 4
BEND_DB = 0.14             # per 90-degree bend, R = 50 um (from the PDK bend; CHECK this value)
BEND_R = 50.0
STRAIGHT_DB_PER_CM = 0.2   # assumed
NG = 2.255                 # group index, for the ring spectrum plots
LAMBDA0 = 1.55

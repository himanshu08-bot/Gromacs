#!/bin/bash
# Pipeline: Extract single residue (name + number) & run analysis
# Usage: ./residue_analysis_pipeline.sh <RESNAME> <RESID>

if [ $# -ne 2 ]; then
  echo "Usage: $0 <RESNAME> <RESID>"
  exit 1
fi

RESNAME=$1
RESID=$2
TOP="topol.tpr"
TRAJ="traj.xtc"
STRUCT="prod.gro"

echo ">>> Extracting residue $RESNAME $RESID from trajectory..."

# 1. Make index for the residue
echo "r $RESID\nq" | gmx make_ndx -f $TOP -o index.ndx

# 2. Extract trajectory for residue
echo "Extracting trajectory..."
echo "RES${RESID}" | gmx trjconv -s $TOP -f $TRAJ -n index.ndx -o ${RESNAME}${RESID}.xtc <<EOF
1
EOF

# 3. Extract one structure (first frame)
echo "Extracting structure..."
echo "RES${RESID}" | gmx trjconv -s $TOP -f $TRAJ -n index.ndx -o ${RESNAME}${RESID}.pdb -dump 0 <<EOF
1
EOF

# 4. Run Python analysis
python3 <<EOF
import MDAnalysis as mda
from MDAnalysis.analysis import rms, hbonds
from MDAnalysis.analysis.dihedrals import Ramachandran
import mdtraj as md
import numpy as np
import matplotlib.pyplot as plt

# ------------------------
# User input (from bash)
# ------------------------
RESNAME = "${RESNAME}"
RESID = int("${RESID}")
TOP = "topol.tpr"
TRAJ = f"{RESNAME}{RESID}.xtc"
STRUCT = f"{RESNAME}{RESID}.pdb"

print(f"Analyzing residue {RESNAME} {RESID}...")

u = mda.Universe(TOP, TRAJ)
sel_str = f"resname {RESNAME} and resid {RESID}"

# Helper: autocorrelation
def autocorr(x):
    x = np.array(x) - np.mean(x)
    result = np.correlate(x, x, mode="full")
    return result[result.size//2:] / result[result.size//2]

# ------------------------
# RMSD
# ------------------------
R = rms.RMSD(u, select=f"{sel_str} and backbone")
R.run()
times, rmsd_vals = R.rmsd[:,1], R.rmsd[:,2]
plt.plot(times, rmsd_vals)
plt.title(f"{RESNAME}{RESID} RMSD"); plt.xlabel("Time (ps)"); plt.ylabel("Å")
plt.savefig("rmsd_residue.png"); plt.clf()

acf_rmsd = autocorr(rmsd_vals)
plt.plot(acf_rmsd); plt.title("RMSD Autocorrelation")
plt.savefig("acf_rmsd.png"); plt.clf()

# ------------------------
# RMSF
# ------------------------
atoms = u.select_atoms(sel_str)
coords = np.array([atoms.positions for ts in u.trajectory])
avg = coords.mean(axis=0)
rmsf_vals = np.sqrt(((coords - avg)**2).sum(axis=2).mean(axis=0))
plt.bar(range(len(rmsf_vals)), rmsf_vals)
plt.title("RMSF per atom"); plt.savefig("rmsf_residue.png"); plt.clf()

# ------------------------
# SASA
# ------------------------
traj_md = md.load(TRAJ, top=STRUCT)
sel = traj_md.topology.select(f"resname {RESNAME} and resid {RESID}")
sasa = md.shrake_rupley(traj_md.atom_slice(sel))
sasa_sum = sasa.sum(axis=1)
plt.plot(sasa_sum); plt.title("SASA"); plt.savefig("sasa_residue.png"); plt.clf()

# ------------------------
# H-bonds
# ------------------------
h = hbonds.HydrogenBondAnalysis(u, selection1=sel_str, selection2="protein", distance=3.5, angle=150.0)
h.run()
hb_counts = [len(frame) for frame in h.hbonds]
plt.plot(hb_counts); plt.title("H-bonds"); plt.savefig("hbonds_residue.png"); plt.clf()

print("✅ Analysis complete: RMSD, RMSF, SASA, H-bonds, Autocorr saved as PNGs.")
EOF

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
compute_s2.py — Per-residue Lipari–Szabo S² (order parameter) from MD trajectories.

Core idea:
  1) Build unit bond vectors (default N–H) per residue per frame
  2) Compute time autocorrelation C(t) = <P2(u(0)·u(t))>, P2(x)=0.5*(3x^2-1)
  3) Estimate S² as the long-time plateau of C(t)

Dependencies:
  - Python 3.9+
  - MDAnalysis >= 2.5 (pip install MDAnalysis)
  - NumPy, Pandas, Matplotlib (optional for --plot)

Quick examples:
  $ python compute_s2.py -t md_0_1.gro -x md_0_1.xtc --out s2.csv
  $ python compute_s2.py -t md_0_1.gro -x md_0_1.xtc --resids 1-58 --vector NH --stride 10 --plateau-nframes 200
  $ python compute_s2.py -t md_0_1.gro -x md_0_1.xtc --vector CA-CB --plot s2.png

Author: (you)
"""

import sys
import os
import argparse
import textwrap
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd

try:
    import MDAnalysis as mda
    from MDAnalysis.core.groups import Atom
except ImportError as e:
    print("ERROR: MDAnalysis is required. Install with: pip install MDAnalysis", file=sys.stderr)
    sys.exit(1)

# ----------------------------- Help/Manual text ------------------------------

MANUAL = r"""
========================  S² ORDER PARAMETER MANUAL  ========================

What is S²?
  S² (0..1) quantifies bond-vector rigidity. 1 = rigid, 0 = highly flexible.
  We compute S² as the long-time limit (plateau) of the 2nd-rank autocorrelation:
     C(t) = < P2( u(0) · u(t) ) >,  P2(x) = (3x^2 - 1)/2
  with u(t) = unit bond vector at time t (e.g., N–H).

Inputs:
  --top   Topology (PDB/PSF/PRMTOP/GRO/etc.)
  --traj  Trajectory (XTC/TRR/DCD/etc.)
  Residue range via --resids (e.g., '5-180' or '5,7,9-12').

Bond vectors:
  - Default: N–H (backbone amide). H name varies by force field; this tool
    searches a list: H, HN, H1, HN1 (override with --h-names).
  - Custom:  --vector CA-CB  (or any AtomName1-AtomName2 pair)
    The two atoms must exist in each residue to compute a vector.

Computation outline:
  1) For each residue, collect the two atoms (A,B) per frame and build unit vector:
         v = (A - B) / ||A - B||
  2) For each lag Δt (frame offset), compute mean P2( v(t) · v(t+Δt) )
     across all valid t.
  3) Estimate S² as mean(C(t)) over the selected plateau region:
     - by last N frames ( --plateau-nframes )
     - or by time cutoff from end ( --plateau-tail-fraction )
     You can also provide a physical time window using --plateau-start-ns
     together with --dt-ns if your frames are uniformly spaced in ns.

Good defaults:
  - --stride 10 (reduce correlation noise & cost)
  - --plateau-nframes 200 (average last 200 lags of C(t))
  - For short trajectories, lower --plateau-nframes (e.g., 50–100).

Outputs:
  - CSV with per-residue S² and metadata (option --out).
  - Optional plot (PNG) with --plot.

Tips:
  - Missing HN? Try adding hydrogens (e.g., pdb2gmx) or switch to CA–CB.
  - Mixed naming? Expand --h-names.
  - For multiple temperatures, produce one CSV/PNG per dataset, then merge.

Flowchart (high-level):
  +---------------------+
  |  Load top & traj    |
  +----------+----------+
             |
             v
  +----------+----------+
  | For each residue:   |
  |  find A,B atoms     |
  +----------+----------+
             |
             v
  +----------+----------+
  | Build unit vectors  |
  | over frames (stride)|
  +----------+----------+
             |
             v
  +----------+----------+
  |  C(Δt) = <P2(u·u)>  |
  |  for all lags       |
  +----------+----------+
             |
             v
  +----------+----------+
  |  Plateau averaging  |
  |     =>  S²          |
  +----------+----------+
             |
             v
  +----------+----------+
  | Save CSV / Plot     |
  +---------------------+

==========================================================================
"""

USAGE_EXAMPLES = r"""
Examples:
  1) Default N–H per-residue S² with safe defaults
     python compute_s2.py -t md_0_1.gro -x md_0_1.xtc --out s2.csv

  2) Use side-chain CA–CB vectors for 1-58, stride by 5 frames, plot PNG
     python compute_s2.py -t md_0_1.gro -x md_0_1.xtc --resids 1-58 --vector CA-CB \
                         --stride 5 --plot s2.png

  3) Custom H names (if your force field uses HN/H1)
     python compute_s2.py -t md_0_1.gro -x md_0_1.xtc --h-names H,HN,H1

  4) Plateau from last 100 correlation lags
     python compute_s2.py -t md_0_1.gro -x md_0_1.xtc --plateau-nframes 100

  5) Plateau from last 20% of lags
     python compute_s2.py -t md_0_1.gro -x md_0_1.xtc --plateau-tail-fraction 0.2

  6) Plateau using a physical time cutoff (requires --dt-ns)
     python compute_s2.py -t md_0_1.gro -x md_0_1.xtc --dt-ns 0.01 --plateau-start-ns 50.0
"""

# ----------------------------- Utilities ------------------------------------

def parse_resids(spec: Optional[str]) -> Optional[List[int]]:
    """Parse residue selection string like '1-10' or '1,3,5-7'"""
    if not spec:
        return None
    s = spec.replace(' ', '')
    out = []
    for chunk in s.split(','):
        if '-' in chunk:
            a, b = chunk.split('-', 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(chunk))
    return sorted(set(out))

def find_atom_in_residue(res, names: List[str]) -> Optional[Atom]:
    """Find atom with given names in residue"""
    for nm in names:
        a = res.atoms.select_atoms(f"name {nm}")
        if len(a) == 1:
            return a[0]
    return None

def p2(x: np.ndarray) -> np.ndarray:
    """Second Legendre polynomial"""
    return 0.5 * (3.0 * x**2 - 1.0)

def compute_vectors_for_residue(u: mda.Universe,
                                res,
                                atomA_names: List[str],
                                atomB_names: List[str],
                                stride: int) -> Optional[np.ndarray]:
    """Return array shape (nframes, 3) of unit vectors for residue, or None on failure."""
    # Identify atoms once
    A = find_atom_in_residue(res, atomA_names)
    B = find_atom_in_residue(res, atomB_names)
    if A is None or B is None:
        return None

    vecs = []
    for i, ts in enumerate(u.trajectory[::stride]):
        va = A.position
        vb = B.position
        v = va - vb
        n = np.linalg.norm(v)
        if n == 0.0 or not np.isfinite(n):
            vecs.append([np.nan, np.nan, np.nan])
        else:
            vecs.append(v / n)
    V = np.asarray(vecs, dtype=float)
    # Drop frames with NaN (rare)
    mask = np.isfinite(V).all(axis=1)
    V = V[mask]
    if V.shape[0] < 5:
        return None
    return V

def correlation_from_vectors(V: np.ndarray) -> np.ndarray:
    """Compute C(dt) = <P2(u(t)·u(t+dt))> over all valid pairs."""
    n = V.shape[0]
    C = np.full(n, np.nan, dtype=float)
    # Pre-normalized, but re-normalize defensively
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    for dt in range(n):
        dots = np.einsum('ij,ij->i', Vn[:n-dt], Vn[dt:])
        C[dt] = np.mean(p2(dots))
    return C

def estimate_plateau(C: np.ndarray,
                     plateau_nframes: Optional[int],
                     plateau_tail_fraction: Optional[float],
                     plateau_start_ns: Optional[float],
                     dt_ns: Optional[float]) -> float:
    """Estimate S² from plateau region of correlation function"""
    n = len(C)
    start = 0
    if plateau_start_ns is not None and dt_ns is not None and dt_ns > 0:
        frames_from_end = int(plateau_start_ns / dt_ns)
        start = max(0, n - frames_from_end)
    elif plateau_tail_fraction is not None:
        tail = int(max(1, plateau_tail_fraction * n))
        start = max(0, n - tail)
    elif plateau_nframes is not None:
        start = max(0, n - plateau_nframes)
    else:
        # default: last 200 or last 20% (whichever is smaller but >=50)
        tail = max(50, min(200, int(0.2 * n)))
        start = max(0, n - tail)
    plateau_vals = C[start:]
    return float(np.nanmean(plateau_vals))

# ----------------------------- Main routine ---------------------------------

def run(args: argparse.Namespace) -> int:
    # Resolve vector definition
    if args.vector.upper() == "NH":
        atomA_names = ["N"]
        hnames = [h.strip() for h in args.h_names.split(',')] if args.h_names else ["H", "HN", "H1", "HN1", "H2", "HT"]
        atomB_names = hnames
        vector_label = "N-H"
    else:
        try:
            a, b = args.vector.split('-', 1)
            atomA_names = [a.strip()]
            atomB_names = [b.strip()]
            vector_label = f"{a.strip()}-{b.strip()}"
        except Exception:
            print("ERROR: --vector must be 'NH' or 'AtomA-AtomB' (e.g., CA-CB)", file=sys.stderr)
            return 2

    resids = parse_resids(args.resids)
    if args.dt_ns is not None and args.dt_ns <= 0:
        print("ERROR: --dt-ns must be positive if provided.", file=sys.stderr)
        return 2

    print(f"[INFO] Loading: top={args.top} traj={args.traj}")
    u = mda.Universe(args.top, args.traj)
    all_res = list(u.select_atoms("protein").residues)
    if resids:
        res_map = {r.resid: r for r in all_res if r.resid in resids}
        residues = [res_map[rid] for rid in resids if rid in res_map]
    else:
        residues = all_res

    print(f"[INFO] Residues to process: {len(residues)} (stride={args.stride})")
    rows = []
    per_res_correlations: Dict[int, np.ndarray] = {}

    for res in residues:
        V = compute_vectors_for_residue(u, res, atomA_names, atomB_names, args.stride)
        if V is None:
            rows.append({
                "resid": res.resid, "resname": res.resname,
                "vector": vector_label, "frames_used": 0,
                "S2": np.nan, "note": "missing atoms or insufficient frames"
            })
            continue

        C = correlation_from_vectors(V)
        S2 = estimate_plateau(
            C,
            plateau_nframes=args.plateau_nframes,
            plateau_tail_fraction=args.plateau_tail_fraction,
            plateau_start_ns=args.plateau_start_ns,
            dt_ns=args.dt_ns * args.stride if args.dt_ns else None
        )
        rows.append({
            "resid": res.resid, "resname": res.resname,
            "vector": vector_label, "frames_used": len(V),
            "S2": S2, "note": ""
        })
        if args.save_correlations:
            per_res_correlations[res.resid] = C

    df = pd.DataFrame(rows).sort_values(["resid"]).reset_index(drop=True)
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"[OK] Saved per-residue S² to: {args.out}")
    else:
        # print compact table to stdout
        print(df.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))

    if args.plot:
        try:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 6))
            plt.plot(df["resid"], df["S2"], marker='o', linewidth=1, markersize=4)
            plt.xlabel("Residue ID")
            plt.ylabel("S² (order parameter)")
            plt.title(f"S² per residue ({vector_label})")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(args.plot, dpi=200, bbox_inches='tight')
            print(f"[OK] Saved plot: {args.plot}")
        except ImportError:
            print("[WARN] Matplotlib not available for plotting", file=sys.stderr)
        except Exception as e:
            print(f"[WARN] Plotting failed: {e}", file=sys.stderr)

    if args.save_correlations:
        # Save one CSV per residue with correlation curve
        base = args.save_correlations
        os.makedirs(base, exist_ok=True)
        for resid, C in per_res_correlations.items():
            outp = os.path.join(base, f"corr_resid_{resid}.csv")
            pd.DataFrame({"lag": np.arange(len(C)), "C": C}).to_csv(outp, index=False)
        print(f"[OK] Saved correlation curves into dir: {base}")

    return 0

# ----------------------------- CLI ------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    epilog = textwrap.dedent(USAGE_EXAMPLES)
    p = argparse.ArgumentParser(
        prog="compute_s2.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Compute per-residue S² (Lipari–Szabo order parameter) from MD trajectories.",
        epilog=epilog
    )
    p.add_argument("-t", "--top", required=True, help="Topology file (PDB/PSF/PRMTOP/GRO...)")
    p.add_argument("-x", "--traj", required=True, help="Trajectory file (XTC/TRR/DCD...)")
    p.add_argument("--resids", default=None, help="Residue selection, e.g. '5-180' or '5,7,9-12'")
    p.add_argument("--vector", default="NH",
                   help="Bond vector: 'NH' (default) or 'AtomA-AtomB' e.g. 'CA-CB'")
    p.add_argument("--h-names", default=None,
                   help="Comma list of H names for NH (default: H,HN,H1,HN1,H2,HT)")
    p.add_argument("--stride", type=int, default=10, help="Use every Nth frame (default: 10)")
    p.add_argument("--plateau-nframes", type=int, default=200,
                   help="Average last N lags of C(t) (default: 200)")
    p.add_argument("--plateau-tail-fraction", type=float, default=None,
                   help="Alternative: average last fraction of lags (e.g., 0.2 for 20%%)")
    p.add_argument("--dt-ns", type=float, default=None,
                   help="Frame spacing in ns (before stride). Needed if using --plateau-start-ns.")
    p.add_argument("--plateau-start-ns", type=float, default=None,
                   help="Average C(t) from T_end - start_ns onward (requires --dt-ns)")
    p.add_argument("--out", default=None, help="CSV output path for per-residue S²")
    p.add_argument("--plot", default=None, help="PNG path to save S² vs residue plot")
    p.add_argument("--save-correlations", default=None,
                   help="Directory to save per-residue C(t) curves as CSVs")
    p.add_argument("--manual", action="store_true", help="Show detailed manual and exit")
    return p

def main():
    parser = build_argparser()
    args = parser.parse_args()
    if args.manual:
        print(MANUAL)
        sys.exit(0)
    try:
        rc = run(args)
        sys.exit(rc)
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] User cancelled.", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()


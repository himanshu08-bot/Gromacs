#!/bin/bash
# Automated GROMACS Workflow Script (with OPLS-AA/L force field)
# Usage: ./gmx_workflow.sh protein.pdb

if [ $# -eq 0 ]; then
    echo "Usage: $0 input.pdb"
    exit 1
fi

INPUT=$1
BASENAME=$(basename $INPUT .pdb)

echo ">>> Cleaning PDB..."
grep -v HETATM $INPUT > clean.pdb

echo ">>> Generating topology with OPLS-AA/L + TIP3P water..."
# Force select OPLS-AA/L (usually option 15, adjust if different)
gmx pdb2gmx -f clean.pdb -o processed.gro -water tip3p <<EOF
15
EOF

echo ">>> Defining box..."
gmx editconf -f processed.gro -o newbox.gro -c -d 1.0 -bt cubic

echo ">>> Adding water..."
gmx solvate -cp newbox.gro -cs spc216.gro -o solv.gro -p topol.top

echo ">>> Adding ions..."
gmx grompp -f ions.mdp -c solv.gro -p topol.top -o ions.tpr -maxwarn 1
echo "SOL" | gmx genion -s ions.tpr -o solv_ions.gro -p topol.top -pname NA -nname CL -neutral

echo ">>> Energy minimization..."
gmx grompp -f em.mdp -c solv_ions.gro -p topol.top -o em.tpr
gmx mdrun -v -deffnm em

echo ">>> NVT equilibration..."
gmx grompp -f nvt.mdp -c em.gro -r em.gro -p topol.top -o nvt.tpr
gmx mdrun -deffnm nvt

echo ">>> NPT equilibration..."
gmx grompp -f npt.mdp -c nvt.gro -r nvt.gro -t nvt.cpt -p topol.top -o npt.tpr
gmx mdrun -deffnm npt

echo ">>> Production MD..."
gmx grompp -f md.mdp -c npt.gro -t npt.cpt -p topol.top -o md.tpr
gmx mdrun -deffnm md

echo ">>> Analysis: RMSD, RMSF, Rg, H-bonds..."
echo "Protein Protein" | gmx rms -s md.tpr -f md.xtc -o rmsd.xvg
echo "Backbone" | gmx rmsf -s md.tpr -f md.xtc -o rmsf.xvg
echo "Protein" | gmx gyrate -s md.tpr -f md.xtc -o gyrate.xvg
echo "Protein Protein" | gmx hbond -s md.tpr -f md.xtc -num hbnum.xvg

echo ">>> All steps completed for $INPUT using OPLS-AA/L"

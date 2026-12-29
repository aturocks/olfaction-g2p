#!/usr/bin/env python3
"""Run the olfaction-g2p analysis and figure pipeline (SEED = 20261224).

Usage:
    python run_all.py --step features   # Load and check the 121 intact features
    python run_all.py --step scaling    # 8-trait ecology benchmark + 5-organ scaling & hurdle models
    python run_all.py --step aquatic    # Chondrichthyes phylogenetic shifts & shark transfer
    python run_all.py --step aob        # Mammalian binary/3-state AOB, Pagel tests & 501-mammal atlas
    python run_all.py --step dugong     # 22-exon in silico Dugong dugon TRPC2 analysis
    python run_all.py --step verify     # Cross-module consistency checks
    python run_all.py --step tables     # Build Supplementary_Tables.xlsx and CSVs
    python run_all.py --step figures    # Render manuscript figures into figures/
    python run_all.py --step all        # Run everything end to end
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

FIG_SCRIPTS = [
    "scripts/fig1.py", "scripts/fig2.py", "scripts/fig3.py", "scripts/fig4.py", "scripts/fig5.py",
    "scripts/ed1.py", "scripts/ed2.py", "scripts/ed3.py", "scripts/ed4.py", "scripts/ed5.py",
]


def run_cmd(cmd: list[str], label: str) -> None:
    print(f"\n==> [{label}] {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl_cache"))
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if proc.returncode != 0:
        raise SystemExit(f"FAILED [{label}] (exit code {proc.returncode})")
    print(f"==> [{label}] OK ({time.time() - t0:.1f}s)", flush=True)


def run_step(step: str) -> None:
    dispatch = {
        "features": ([PY, "src/features.py"], "Intact 121-feature loader"),
        "scaling": ([PY, "src/organ_scaling.py"], "Ecology benchmark and vertebrate organ scaling"),
        "aquatic": ([PY, "src/aquatic_shifts.py"], "Chondrichthyes shifts and shark transfer"),
        "aob": ([PY, "src/mammalian_aob.py"], "Mammalian AOB models, Pagel tests and 501-mammal atlas"),
        "dugong": ([PY, "src/dugong_trpc2.py"], "In silico Dugong dugon TRPC2 analysis"),
        "verify": ([PY, "src/verify.py"], "Cross-module consistency checks"),
        "tables": ([PY, "src/build_tables.py"], "Supplementary Tables workbook and CSVs"),
    }
    if step in dispatch:
        cmd, lbl = dispatch[step]
        run_cmd(cmd, lbl)
    elif step == "figures":
        for sc in FIG_SCRIPTS:
            run_cmd([PY, sc], f"Render {Path(sc).name}")
    else:
        raise ValueError(f"Unknown step: {step}")


def main() -> None:
    ap = argparse.ArgumentParser(description="olfaction-g2p analysis pipeline (SEED = 20261224)")
    ap.add_argument(
        "--step",
        default="all",
        choices=["features", "scaling", "aquatic", "aob", "dugong", "verify", "tables", "figures", "all"],
    )
    args = ap.parse_args()
    order = ["features", "scaling", "aquatic", "aob", "dugong", "verify", "tables", "figures"]
    for s in (order if args.step == "all" else [args.step]):
        run_step(s)


if __name__ == "__main__":
    main()

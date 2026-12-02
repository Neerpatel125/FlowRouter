#!/usr/bin/env bash
set -eu
cd -- "$(dirname "$0")"

export PYTHONHASHSEED=0 TOPOLS_TRIAL_SEED=10
export TOPOLS_MAPPING=greedy TOPOLS_MAPPING_SEED=0

if revision=$(git rev-parse --verify HEAD 2>/dev/null); then
    printf 'FlowRouter commit %s\n' "$revision"
fi

exec python -u - "$@" <<'PY'
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pyzx
from src.nomsc import Compiler as MaxFlow, maxflow_accelerator
from src.euclidean_bfs import Compiler as GreedyBFS


distance = 11
seed = os.environ["TOPOLS_TRIAL_SEED"]
cultivation_aware = { # <routing>_<initial mapping>; msc.py simulates cultivation and records each delay
    "maxflow_spectral": MaxFlow,
    "greedy_spectral": GreedyBFS,
}
free_magic = { # (routing, initial mapping) for nomsc.py --variant free_magic; no delays to simulate
    "greedy_spectral": ("greedy", "spectral"),
    "maxflow_greedy": ("maxflow", "greedy"),
}
benchmarks = tuple(sys.argv[1:]) or (
    "ftcb_qft_4q", "mqt_cdkm_ripple_carry_adder_40", "grover_6",
    "qaoa_16", "vqe_16", "ftcb_hhl_4q",
)

print(f"Python {sys.version.split()[0]}, distance {distance}, cultivation seed {seed}, "
      f"mapping seed {os.environ['TOPOLS_MAPPING_SEED']}, hash seed {os.environ['PYTHONHASHSEED']}")
print(" ".join(f"{package}={version(package)}" for package in ("pyzx", "tqec", "networkx", "numpy", "scipy", "tqdm")))

for benchmark in benchmarks:
    for setting, compiler in cultivation_aware.items():
        print(f"\nRunning {benchmark} / {setting}")
        circuit = pyzx.Circuit.load(Path("benchmark") / f"{benchmark}.qasm")
        compiler(circuit, maxflow_accelerator).run()

        csv_path = Path("result/delays") / f"d{distance}" / f"{benchmark}_{setting}_s{seed}.csv"
        subprocess.run(
            [sys.executable, "src/msc.py", "--distance", str(distance), "--delay-stats", str(csv_path)],
            check=True,
        )

    for setting, (routing, mapping) in free_magic.items():
        print(f"\nRunning {benchmark} / {setting} / free magic")
        csv_path = Path("result/free_magic") / f"{benchmark}_{setting}.csv"
        subprocess.run(
            [sys.executable, "src/nomsc.py", "--variant", "free_magic", "--circuit", benchmark,
             "--routing", routing, "--mapping", mapping, "--volume-stats", str(csv_path)],
            check=True,
        )
PY

# FlowRouter: stochastic topological lattice surgery
FlowRouter's heuristical objective is to populate a 3d space with lots of potential multi-qubit entangling gates and to select the useful ones for the program. It does this via the following, described in the associated [paper](https://arxiv.org/pdf/2609.23756)
## Pipeline
- Converts the circuit into its ZX-diagram.
- Uses ZX rules to partition the circuit into intra-commuting layers.
- Repeatedly uses max-flow and sequentially more specific choices of sources/sinks to build block graph implementations for gates on the "front" layer.
- Simulates cultivation (given in-program MSC), required delays, and runtime-routed T-gates.
Steps 1-3 are completed with `nomsc.py` and step 4 is completed with `msc.py`. To run all the steps, simply run ```src/nomsc.py``` and then ```src/msc.py``` with the appropriate
## Command-line args
nomsc.py:
- Input circuit via ```--circuit CIRCUIT```.
- Choose in- (edge-of) program MSC with ```--variant {basic,free_magic}```, resp.
- Output block graph HTML with ```--html```.
- For a free-magic trial, choose ```--routing {maxflow,greedy}``` and ```--mapping {spectral,greedy}```, and write its bounding spacetime volume with ```--volume-stats CSV```. Free magic has no delays, so the volume is the Part A box widened by the ring of injection squares, `(x + 2) * (y + 2) * height`; `msc.py` refuses free-magic runs.
msc.py:
- Choose distance simulation with ```--distance {11,13,15}```.
- Each run prints a delay breakdown. To save it as CSV, run `python src/msc.py --distance 13 --delay-stats result/delays_d13.csv` after Part A.

| Delay type | One trigger | Added bounding spacetime volume (logical cubes) |
| --- | --- | --- |
| `commutative` | One successful move along a qubit column, including any gates moved together | 0 |
| `fractional` | One circuit-wide wait that ends after `r` ECC rounds, with `0 < r < d` | `nx * ny * r / d` |
| `full_cube` | One inserted layer when a wait reaches `d` ECC rounds | `nx * ny` |

Here `nx * ny` is the allocated patch footprint and `d` is the code distance. A wait shared by several gates counts once, and its rounds are charged to the type it ends in. The CSV includes the distance, trial seed, and footprint. A nonzero `t_gates_remaining` marks a partial simulation. `added_height_cubes` is `added_ecc_rounds / d`, the program height each delay type adds.

Every row also carries the run's bounding spacetime volume, `bbox_x * bbox_y * bbox_t = spacetime_volume_cubes`. The box spans the final block graph's cubes (ports excluded), and `bbox_t` adds the fractional rounds as `rounds / d` on top of its height. `part_a_volume_cubes` is the same box before any delay.

`run_delay_ablation_d11.sh [BENCHMARK ...]` runs maxflow and greedy routing with spectral mapping in the cultivation-aware setting, and greedy routing with spectral mapping and maxflow routing with greedy mapping in the free-magic setting.

## Misc.
The `/augment` folder is used to calculate/explain various rate sampling parameters for MSC, since straight MC simulation is currently unsupported by this program and PureMagic (the main comparison), and slows down the `msc.py` simulation considerably. The code also features an optional Rust accelerator.
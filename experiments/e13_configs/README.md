# E13 configs

Plain JSON files for `experiments/e13_j1j2.py`. `smoke.json` is a seconds-long smoke run that
`tests/test_e13_j1j2.py` uses; real campaign configs go next to it.

```json
{
  "name": "g062_week1",
  "seed": 20261129,
  "updates": "heatbath",
  "tasks": [
    {"g": 0.62, "L": 64, "T": [1.035, 1.04, 1.045], "therm": 20000, "sweeps": 2000000, "every": 4}
  ]
}
```

| key | where | meaning |
|---|---|---|
| `name` | top | run directory `<out>/<name>/` (letters, digits, `._-`) |
| `seed` | top | root seed; chain streams are `(seed, g_index, L, T_index)` |
| `updates` | top or task | schedule of one sweep, default `heatbath` (`metropolis-random`, `heatbath+metropolis-random`, ...) |
| `start` | top or task | `random` (default), `ordered`, `stripe` |
| `J1` | top | default `-1` (ferromagnetic); `J2 = g |J1|` |
| `g`, `L`, `T` | task | coupling ratio, even `L >= 4`, list of temperatures (one chain each) |
| `therm`, `sweeps` | top or task | thermalisation and production sweeps (multiples of `every`) |
| `every` | top or task | sweeps between measurements |
| `comment`, `_...` | anywhere | ignored |

Rules that keep chains reproducible and resumable:

* `g_index` numbers the distinct `g` in order of first appearance and `T_index` is the position in
  the task's `T` list, so **append** new g values, tasks and temperatures; inserting or reordering
  changes the stream keys of existing chains, and `run` then refuses their files (StaleCacheError).
* Every `(g, L)` appears in one task only.
* `sweeps` may be raised later: the chains continue where they stopped. Changing anything else
  of an existing chain (seed, T, every, therm, updates, start) is refused; use a new `name`.

## GPU runs (`--backend cuda`)

```bash
python experiments/e13_j1j2.py run experiments/e13_configs/NAME.json --backend cuda [--out DIR]
```

needs `pip install "critmc[cuda]"` and an NVIDIA GPU. The same configs work, with these rules:

* `updates` must be `heatbath` (the default). On the GPU this is the four-colour checkerboard
  heat bath with Philox4x32-10 random numbers (`critmc.kernels.j1j2_cuda`), a different Markov
  chain from the cpu backend's typewriter heat bath: results agree statistically, not bit by bit.
* All chains with the same `L` and `every` run together as one batch on the GPU, whatever their
  g and T; the batches run one after the other, the longest first. `--workers` is ignored.
  A small lattice only keeps the GPU busy with many chains (temperatures) in the config.
* The chain files, `status.json`, checkpoints (`--chunk-minutes`, default 3) and progress lines
  are those of the cpu backend, so `analyze` and `e13_fieldmix.py` read GPU runs unchanged, and
  a killed run resumes bit-identically from its last checkpoint (spins + sweep counter).
* A chain file records its backend. Continuing cuda chains with the cpu backend, or the reverse,
  is refused: give GPU runs their own config `name` (or `--out`).
* Chain `(g, L, T)` uses the Philox key derived from `(seed, g_index, L, T_index)`, so the
  append-only rules above apply unchanged.

Check a GPU run against a cpu run of the same chains (small `L`), chain by chain, with

```bash
python experiments/e13_compare.py DIR_CPU/NAME DIR_GPU/NAME
```

which prints `<e>`, `C` and the stripe Binder ratio `U_Q` of both with autocorrelation-aware
errors and the z-score of each difference (exit status 1 if any |z| > 4). Throughput and VRAM:
`python experiments/e13_gpu_bench.py --run`.

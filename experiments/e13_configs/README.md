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

## Analysis (`analyze`, `e13_fieldmix.py`)

```bash
python experiments/e13_j1j2.py analyze RUN [--out DIR] [--no-plots]
python experiments/e13_fieldmix.py RUN [--out DIR] [--T T ...] [--no-plots]
```

`RUN` is a config file (its run directory is `<out>/<name>/`) or a run directory containing
`config.json`. The results (`analysis.json`, `summary.md`, `fieldmix.json`, `fieldmix.md`,
figures) are written to the run directory.

### Several runs in one analysis

```bash
python experiments/e13_j1j2.py analyze RUN [RUN ...] [--name NAME] [--out DIR]
python experiments/e13_fieldmix.py RUN [RUN ...] [--name NAME] [--out DIR]
```

combines runs that were made with different configs, e.g. two campaigns with different seeds
and different temperature sets for the same `(g, L)`:

* Every chain file is checked against the config of **its own** run (seed, stream keys, g, L, T,
  J1, updates, every, therm, start), exactly as in a single-run analysis; a file that belongs to
  another chain stops the analysis before anything is computed. The backend is not compared, so
  cpu and cuda runs can be combined. All runs must have the same `J1`.
* All chains with the same `(g, L)`, from all runs, form one MBAR / multi-histogram group; each
  chain is a state of its own with its own beta and statistical inefficiency. Two chains at the
  same `(g, L, T)` from different runs are independent data and are both used. (`every`, `therm`
  and `sweeps` may differ between runs.) `e13_fieldmix.py` analyses each distinct temperature of
  a group once.
* The results go to `<out>/<NAME>/`; `NAME` defaults to the run names joined by `+`
  (`week1+week2`). The run directories are only read. Giving the same run directory twice is
  refused (its chains would count as independent data), and `<out>/<NAME>` must not be a run
  directory.
* In the output, chains are called `<run>/<chain>` (`week1/g0.56_L32_T0.81649`); runs with the
  same config name are labelled `name#1`, `name#2`. `meta.runs` lists the runs with their
  configs (instead of `meta.config`), chain records have `run` and `id`, and every size /
  result record has `runs`: the temperatures and measurements each run contributed.
  `summary.md` and `fieldmix.md` have the sections *Runs* and *Groups* with the same information.
* `--name NAME` with a single run uses this layout for one run. Without `--name`, a single run
  is analysed exactly as before (same paths, same file contents).

### Subsets and memory

```bash
... --only g=0.56,L=128        # one group; repeat --only for several
... --only g=0.56              # all L of one g (keeps the Binder crossings T*(L, 2L))
... --g 0.56 0.62 --L 64 128   # lists; a group must pass --only, --g and --L
```

With a selection the output files carry it in their names (`analysis_g0.56_L128.json`,
`summary_g0.56_L128.md`, `fieldmix_g0.56_L128.json`, `e13_<name>_g0.56_L128_g0.56.png`, ...), so
the groups can be analysed one at a time without overwriting each other. Crossings
`T*(L, 2L)` need both sizes in the same call.

The chains of one `(g, L)` are read only when that group is analysed and are freed afterwards
(`analyze` keeps the previous size until its crossing with `2L` is done). The measurements stay
in their stored integer type until E and m² are formed, and large groups rebuild the jackknife
ensembles one at a time (`--cache-gb`, default 2: memory allowed for cached ensembles; rebuilt
ensembles reuse their MBAR free energies, so they are not solved again). After every group the
log has a line

```
  memory g=0.62 L=16: peak RSS 1310 MB for this group, 681 MB now
```

from `resource.getrusage` (on Linux the mark is reset before each group; elsewhere it is the
peak since the start). Expect a peak of roughly 100-125 bytes per measurement of the group
(plus about 45 bytes per measurement of the previous size while `analyze` keeps it for the
crossing, and 0.25 GB for Python and numpy; during a crossing up to two jackknife ensembles
of one size are alive besides the two full ones). Set `OPENBLAS_NUM_THREADS=1` on a busy
machine; `ulimit -v KILOBYTES` before the call turns a memory overrun into a Python error.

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

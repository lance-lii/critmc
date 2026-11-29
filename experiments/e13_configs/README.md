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

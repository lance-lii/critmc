"""E13 - compare two runs of the J1-J2 study chain by chain (e.g. cpu against cuda).

    python experiments/e13_compare.py RUN_A RUN_B [--blocks 32] [--zmax 4]

``RUN_A``, ``RUN_B``: run directories ``<out>/<name>`` of experiments/e13_j1j2.py (or
their ``chains`` directories, or quoted globs of chain files).  For every chain name
present in both, with all recorded measurements (they are taken after the
thermalisation; nothing more is dropped):

* ``<e>``, ``e = E / N``, ``E = J1 A + J2 B``; error from ``stats.gamma_method``;
* ``C = N beta^2 (<e^2> - <e>^2)``;
* ``U_Q = critmc.reweight.binder_ratio(m2, m4, n_components=2)`` of the stripe order
  parameter, ``m2 = (Mx^2 + My^2) / N^2``, ``m4 = m2^2``;

``C`` and ``U_Q`` with a delete-one-block jackknife (``stats.jackknife``) whose blocks
are at least ``BLOCK_TAUS`` integrated autocorrelation times long (the largest of
``tau_int`` of e, (e - <e>)^2 and m2), at most ``--blocks`` of them.  A chain too short
for ``MIN_BLOCKS`` such blocks is marked ``*``: its errors are too small.  The table
gives ``z = (a - b) / sqrt(da^2 + db^2)``; the exit status is 1 if any ``|z| > --zmax``
(with 3 numbers per chain, expect a |z| > 3 about once per 120 chains), 2 if nothing
could be compared.
"""

from __future__ import annotations

import argparse
import glob
import math
import sys
from pathlib import Path

import numpy as np

from critmc.fss import format_value
from critmc.io import load_npz
from critmc.reweight import binder_ratio
from critmc.stats import gamma_method, jackknife

BLOCK_TAUS = 20.0  # shortest jackknife block in units of tau_int
MIN_BLOCKS = 8
MIN_MEAS = 64  # shorter chains are skipped
OBSERVABLES = ("e", "C", "U_Q")
PHYSICS = ("model", "g", "L", "T", "J1")


def chain_files(spec: str) -> dict[str, Path]:
    """Chain files of a run directory, a ``chains`` directory or a glob, by chain name."""
    path = Path(spec)
    if path.is_dir():
        folder = path / "chains" if (path / "chains").is_dir() else path
        files = sorted(folder.glob("*.npz"))
    else:
        files = sorted(Path(p) for p in glob.glob(spec))
    files = [p for p in files if not p.name.endswith(".part.npz")]
    if not files:
        raise SystemExit(f"error: no chain files found for {spec!r}")
    return {p.stem: p for p in files}


def load(path: Path) -> dict:
    """Parameters and the series ``e``, ``m2`` of a chain file."""
    arrays, meta = load_npz(path)
    ident = meta["chain"]
    n_sites = int(ident["L"]) ** 2
    a, b, mx, my = (arrays[k].astype(np.int64) for k in ("A", "B", "Mx", "My"))
    j1, g = float(ident["J1"]), float(ident["g"])
    return {
        "ident": {k: ident.get(k) for k in PHYSICS},
        "backend": ident.get("backend", "cpu"),
        "N": n_sites,
        "beta": 1.0 / float(ident["T"]),
        "e": (j1 * a + g * abs(j1) * b) / n_sites,
        "m2": (mx * mx + my * my) / float(n_sites) ** 2,
    }


def estimates(rec: dict, max_blocks: int) -> dict:
    """``{observable: (value, error)}`` plus ``tau`` (measurements), ``blocks`` and ``short``."""
    e, m2 = rec["e"], rec["m2"]
    n = len(e)
    scale = rec["N"] * rec["beta"] ** 2
    if np.ptp(e) == 0 and np.ptp(m2) == 0:  # a frozen chain has no error bars
        u = binder_ratio(m2, m2 * m2, 2) if m2[0] > 0 else math.nan
        vals = {"e": (float(e[0]), 0.0), "C": (0.0, 0.0), "U_Q": (u, 0.0)}
        return {**vals, "tau": math.inf, "blocks": 0, "short": True}
    ge = gamma_method(e)
    series = [(e - e.mean()) ** 2, m2]
    taus = [ge.tau_int] + [gamma_method(x).tau_int for x in series if np.ptp(x) > 0]
    tau = max(0.5, max(t for t in taus if np.isfinite(t)))
    n_blocks = int(min(max_blocks, n // (BLOCK_TAUS * tau)))
    short = n_blocks < MIN_BLOCKS
    n_blocks = max(n_blocks, MIN_BLOCKS)
    c = jackknife(lambda x: scale * np.var(x), e, n_blocks=n_blocks)
    u = jackknife(lambda x: binder_ratio(x, x * x, 2), m2, n_blocks=n_blocks)
    return {
        "e": (float(ge.value), float(ge.error)),
        "C": (float(c.value), float(c.error)),
        "U_Q": (float(u.value), float(u.error)),
        "tau": tau,
        "blocks": n_blocks,
        "short": short,
    }


def z_score(a: tuple[float, float], b: tuple[float, float]) -> float:
    diff = a[0] - b[0]
    err = math.hypot(a[1], b[1])
    if not math.isfinite(diff) or not math.isfinite(err):
        return math.nan
    if err == 0.0:
        return 0.0 if diff == 0.0 else math.copysign(math.inf, diff)
    return diff / err


def compare(spec_a: str, spec_b: str, max_blocks: int = 32) -> list[dict]:
    """One row per chain name present in both runs."""
    files_a, files_b = chain_files(spec_a), chain_files(spec_b)
    rows = []
    for name in sorted(set(files_a) & set(files_b)):
        a, b = load(files_a[name]), load(files_b[name])
        if a["ident"] != b["ident"]:
            raise SystemExit(
                f"error: chain {name} differs between the runs: {a['ident']} != {b['ident']}"
            )
        row = {
            "name": name,
            "n": (len(a["e"]), len(b["e"])),
            "backends": (a["backend"], b["backend"]),
        }
        if min(row["n"]) < MIN_MEAS:
            row["skipped"] = f"fewer than {MIN_MEAS} measurements"
        else:
            ea, eb = estimates(a, max_blocks), estimates(b, max_blocks)
            row.update(a=ea, b=eb, short=ea["short"] or eb["short"])
            row["z"] = {k: z_score(ea[k], eb[k]) for k in OBSERVABLES}
        rows.append(row)
    return rows


def _fmt(pair: tuple[float, float]) -> str:
    value, error = pair
    if not (math.isfinite(value) and math.isfinite(error)) or error <= 0:
        return f"{value:.6g}(0)" if error == 0 else f"{value:.6g}(?)"
    return format_value(value, error)


def print_table(rows: list[dict], labels: tuple[str, str]) -> None:
    head = f"{'chain':<26} {'n_a':>8} {'n_b':>8}"
    for k in OBSERVABLES:
        head += f" | {k + ' (a)':>14} {k + ' (b)':>14} {'z':>6}"
    print(f"a = {labels[0]}\nb = {labels[1]}\n{head}\n{'-' * len(head)}")
    for r in rows:
        line = f"{r['name']:<26} {r['n'][0]:>8} {r['n'][1]:>8}"
        if "skipped" in r:
            print(f"{line} | skipped: {r['skipped']}")
            continue
        for k in OBSERVABLES:
            line += f" | {_fmt(r['a'][k]):>14} {_fmt(r['b'][k]):>14} {r['z'][k]:>+6.2f}"
        print(line + ("  *" if r["short"] else ""))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    wants_help = "-h" in argv or "--help" in argv
    if not wants_help and all(a.startswith("-") or a.isdigit() for a in argv):
        # run_all.py calls every script with options such as --quick; this one needs two runs
        print("e13_compare: compares two E13 runs; use 'RUN_A RUN_B' (see --help). Nothing to do.")
        return 0
    p = argparse.ArgumentParser(prog="e13_compare.py", description=__doc__.split("\n\n")[0])
    p.add_argument("run_a", help="run directory, chains directory or glob of chain files")
    p.add_argument("run_b")
    p.add_argument("--blocks", type=int, default=32, help="most jackknife blocks per chain")
    p.add_argument("--zmax", type=float, default=4.0, help="largest acceptable |z|")
    args = p.parse_args(argv)
    if args.blocks < MIN_BLOCKS:
        p.error(f"--blocks must be at least {MIN_BLOCKS}")
    rows = compare(args.run_a, args.run_b, args.blocks)
    if not rows:
        print("error: the two runs have no chain name in common", file=sys.stderr)
        return 2
    print_table(rows, (args.run_a, args.run_b))
    done = [r for r in rows if "z" in r]
    if not done:
        print("error: no chain is long enough to be compared", file=sys.stderr)
        return 2
    zs = np.array([abs(z) for r in done for z in r["z"].values()])
    bad = [r["name"] for r in done if any(not abs(z) <= args.zmax for z in r["z"].values())]
    if any(r["short"] for r in done):
        print(
            f"* fewer than {MIN_BLOCKS} blocks of {BLOCK_TAUS:g} tau_int: errors are underestimated"
        )
    worst = np.nanmax(zs) if np.isfinite(zs).any() else math.nan
    print(f"{len(done)} chain(s) compared, largest |z| = {worst:.2f}", end="")
    if bad:
        print(f"; |z| > {args.zmax:g} (or undefined) in {bad}")
        return 1
    print(f"; all |z| <= {args.zmax:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""E08 - The 3D Ising model: critical point and exponents without an exact solution.

Wolff simulations on L^3 tori (L = 8 ... 48) at three couplings around the
critical region are combined by multi-histogram reweighting.  The critical
coupling follows from Binder-cumulant crossings, the exponents from
finite-size scaling at the estimated beta_c with corrections to scaling
(omega = 0.83).  The results are compared with the best literature values
(conformal bootstrap and high-precision Monte Carlo).
"""

from __future__ import annotations

import time

import numpy as np
from common import banner, figure_path, parse_args, run_dir, save_results

from critmc import plotting as P
from critmc.exact.constants import reference
from critmc.fss import (
    Estimate,
    SizeData,
    _jackknife,
    _root,
    binder_crossing,
    fit,
    fit_power_law,
)
from critmc.runner import Task, run_tasks

NAME = "e08_ising3d_fss"
B0 = 0.2216546  # simulation point near the literature critical coupling
OMEGA = reference("ising3d", "omega").value
INV_NU = 1.587  # literature 1/nu, used only in the exponent of the beta_c extrapolation
EXPONENTS = {"dU": "1/nu", "dlogm2": "1/nu", "chi0": "gamma/nu", "absm": "beta/nu"}


def plan(args):
    sizes = [8, 12, 16] if args.quick else [8, 12, 16, 24, 32, 48]
    meas = {8: 400_000, 12: 400_000, 16: 400_000, 24: 300_000, 32: 200_000, 48: 100_000}
    tasks, layout = [], {}
    for L in sizes:
        delta = B0 / np.sqrt(1.5 * L**3)  # ~ one standard deviation of the energy
        layout[L] = []
        for k, b in enumerate(B0 + delta * np.array([-1.0, 0.0, 1.0])):
            layout[L].append(len(tasks))
            tasks.append(
                Task(
                    {"model": "ising", "lattice": "cubic", "L": L},
                    float(b),
                    "wolff",
                    n_therm=5000,
                    n_meas=meas[L] // (20 if args.quick else 1),
                    seed=args.seed,
                    keys=(NAME, L, k),
                    name=f"L{L}_{k}",
                )
            )
    return sizes, tasks, layout


def critical_point(lc, b, db, u, du) -> tuple[Estimate, Estimate]:
    """``beta_c`` and ``U*`` from the crossings ``b``, ``u`` of the pairs ``(lc, 2 lc)``."""
    if len(lc) < 3:  # too few pairs for an extrapolation (quick mode): use the largest pair
        return Estimate(float(b[-1]), float(db[-1])), Estimate(float(u[-1]), float(du[-1]))
    f_bc = fit(
        lambda x, bc, a: bc + a * x ** (-(INV_NU + OMEGA)), lc, b, db, [B0, 0.0], ("beta_c", "a")
    )
    f_u = fit(lambda x, us, a: us + a * x ** (-OMEGA), lc, u, du, [0.46, 0.0], ("U", "a"))
    return f_bc["beta_c"], f_u["U"]


def exponent_fits(sizes, y, dy) -> dict:
    """Plain (without the smallest size) and corrected power-law fit of every estimator."""
    Ls = np.array(sizes, dtype=float)
    return {
        key: (
            fit_power_law(Ls[1:], y[key][1:], dy[key][1:]),
            fit_power_law(Ls, y[key], dy[key], omega=OMEGA),
        )
        for key in EXPONENTS
    }


def chain_errors(data: dict[int, SizeData], brackets: dict, db, du, dy) -> np.ndarray:
    """Jackknife errors of ``beta_c``, ``U*`` and the (plain, corrected) exponents, in that order.

    ``beta_c`` comes from the same runs as the observables, and one run enters
    several crossings, so no error of an intermediate step is propagated.  A block
    of one size is deleted and everything is redone: crossings, extrapolation,
    observables at the new ``beta_c``, fits.  The sizes are independent and their
    variances add.  The crossing ``brackets`` and the fit weights ``db``, ``du``,
    ``dy`` stay those of the full data.
    """
    sizes = list(data)
    lc = np.array([L1 for L1, _ in brackets], dtype=float)

    def crossing(pair, mh):
        u1, u2 = (lambda x, L=L: data[L].observables(x, mh[L], ("U",))["U"] for L in pair)
        b = _root(lambda x: u1(x) - u2(x), brackets[pair])
        return b, u1(b)

    full = {L: data[L].full for L in sizes}
    full_crossings = {pair: crossing(pair, full) for pair in brackets}

    def chain(changed, replicate):
        mh = {**full, changed: replicate}
        b, u = np.array(
            [crossing(p, mh) if changed in p else full_crossings[p] for p in brackets]
        ).T
        bc_est, u_est = critical_point(lc, b, db, u, du)
        at = {L: data[L].observables(bc_est.value, mh[L], list(EXPONENTS)) for L in sizes}
        y = {key: np.abs([at[L][key] for L in sizes]) for key in EXPONENTS}
        fits = exponent_fits(sizes, y, dy)
        exponents = [f["exponent"].value for key in EXPONENTS for f in fits[key]]
        return np.array([bc_est.value, u_est.value, *exponents])

    var = 0.0
    for L in sizes:
        _, err = _jackknife(chain(L, full[L]), [chain(L, mh) for mh in data[L].replicates])
        var = var + err**2
    return np.sqrt(var)


def analyse(data: dict[int, SizeData]) -> dict:
    """Crossings, ``beta_c``, ``U*``, the observables at ``beta_c`` and the exponent fits.

    The errors of ``beta_c``, ``U*`` and the exponents are those of :func:`chain_errors`.
    """
    sizes = list(data)
    banner("Binder crossings")
    crossings, brackets = [], {}
    for L1, L2 in [(L, 2 * L) for L in sizes if 2 * L in sizes]:
        w1, w2 = data[L1].reliable_window(), data[L2].reliable_window()
        lo = max(w1[0], w2[0], B0 - 0.6 / L1**1.6)
        hi = min(w1[1], w2[1], B0 + 0.6 / L1**1.6)
        brackets[L1, L2] = (lo, hi)
        cr = binder_crossing(data[L1], data[L2], (lo, hi))
        crossings.append({"L": L1, "L2": L2, "beta": list(cr["beta"]), "U": list(cr["U"])})
        print(f"  ({L1:2d},{L2:2d}): beta* = {cr['beta']}  U* = {cr['U']}")
    lc = np.array([c["L"] for c in crossings], dtype=float)
    b, db = np.array([c["beta"] for c in crossings]).T
    u, du = np.array([c["U"] for c in crossings]).T
    bc_est, u_est = critical_point(lc, b, db, u, du)
    at = {L: data[L].at(bc_est.value, [*EXPONENTS, "U"]) for L in sizes}
    y = {key: np.abs([at[L][key].value for L in sizes]) for key in EXPONENTS}
    dy = {key: np.array([at[L][key].error for L in sizes]) for key in EXPONENTS}
    bc_err, u_err, *exponent_errs = chain_errors(data, brackets, db, du, dy)
    bc_est, u_est = Estimate(bc_est.value, float(bc_err)), Estimate(u_est.value, float(u_err))
    print(
        f"  beta_c = {bc_est.value:.7f} +- {bc_est.error:.1e} (ref {reference('ising3d', 'beta_c').value})"
    )
    print(
        f"  U*     = {u_est.value:.4f} +- {u_est.error:.4f} (ref {1 - reference('ising3d', 'binder_ratio').value / 3:.4f})"
    )

    banner("exponents at the estimated beta_c")
    fits = {}
    for i, (key, (plain, corr)) in enumerate(exponent_fits(sizes, y, dy).items()):
        plain_err, corr_err = exponent_errs[2 * i : 2 * i + 2]
        name = EXPONENTS[key]
        fits[key] = {
            "quantity": name,
            "plain": [plain["exponent"].value, plain_err, plain.chi2, plain.dof],
            "corrected": [corr["exponent"].value, corr_err, corr.chi2, corr.dof],
            "params_plain": plain.params,
            "params_corr": corr.params,
        }
        sign = -1 if key == "absm" else 1
        print(
            f"  {key:>7}: {name} = {sign * plain['exponent'].value:.4f}({plain_err:.4f}) plain, "
            f"{sign * corr['exponent'].value:.4f}({corr_err:.4f}) with L^-omega "
            f"(chi2 {corr.chi2:.1f}/{corr.dof})"
        )
    return {"crossings": crossings, "beta_c": bc_est, "U_star": u_est, "at": at, "fits": fits}


def main():
    args = parse_args(__doc__)
    started = time.time()
    sizes, tasks, layout = plan(args)
    banner(f"{NAME}: {len(tasks)} runs")
    runs = run_tasks(tasks, workers=args.workers, out_dir=run_dir(NAME, args))
    data = {L: SizeData.from_runs([runs[i] for i in layout[L]], n_blocks=32) for L in sizes}
    out = analyse(data)
    ref = {k: reference("ising3d", k).value for k in ("beta_c", "nu", "gamma/nu", "beta/nu")}
    res = {
        "sizes": sizes,
        "crossings": out["crossings"],
        "beta_c": list(out["beta_c"]),
        "U_star": list(out["U_star"]),
        "at_beta_c": {L: {k: list(v) for k, v in out["at"][L].items()} for L in sizes},
        "fits": out["fits"],
        "reference": {
            **ref,
            "1/nu": 1 / ref["nu"],
            "U_star": 1 - reference("ising3d", "binder_ratio").value / 3,
        },
    }
    path = save_results(NAME, res, args, started)
    print(f"  results -> {path}")
    if not args.no_plots:
        plot(sizes, data, out["crossings"], out["beta_c"], out["at"], out["fits"])


def plot(sizes, data, crossings, bc_est, at, fits):
    fig, axes = P.figure(3, 1, width=3.3, height=2.8)
    ax = axes[0]
    shown = sizes[-5:]
    cols = dict(zip(shown, P.ordinal_colors(len(shown))))
    for L in shown:
        betas = B0 + np.linspace(-1.0, 1.0, 31) * 0.5 / L**1.59
        v, e, _ = data[L].curve(betas, "U")
        ax.fill_between(betas, v - e, v + e, color=cols[L], alpha=0.25, linewidth=0)
        ax.plot(betas, v, color=cols[L], linewidth=1.5, label=f"L = {L}")
    ax.axvline(reference("ising3d", "beta_c").value, color=P.INK_2, linewidth=0.9)
    ax.set_xlim(B0 - 0.0035, B0 + 0.0035)
    ax.set_xlabel("coupling β")
    ax.set_ylabel("Binder cumulant U₄")
    ax.set_title("a  3D Ising Binder cumulants")
    ax.legend(loc="lower right", fontsize=7.5)

    ax = axes[1]
    lc = np.array([c["L"] for c in crossings], dtype=float)
    bb = np.array([c["beta"] for c in crossings])
    P.errorbar(
        ax,
        lc,
        (bb[:, 0] - reference("ising3d", "beta_c").value) * 1e5,
        bb[:, 1] * 1e5,
        color=P.CATEGORICAL[0],
        line=False,
        label="crossing (L, 2L)",
    )
    ax.axhline(0, color=P.INK_2, linewidth=0.9)
    ax.axhspan(
        (bc_est.value - bc_est.error - reference("ising3d", "beta_c").value) * 1e5,
        (bc_est.value + bc_est.error - reference("ising3d", "beta_c").value) * 1e5,
        color=P.CATEGORICAL[0],
        alpha=0.12,
        linewidth=0,
        label="extrapolated β_c ± 1σ",
    )
    ax.set_xscale("log", base=2)
    P.plain_log_ticks(ax, "x")
    ax.set_xlabel("smaller size L")
    ax.set_ylabel("(β* − β_c,lit) × 10⁵")
    ax.set_title("b  Crossings vs literature β_c")
    ax.legend(loc="upper right", fontsize=7.5)

    ax = axes[2]
    Ls = np.array(sizes, dtype=float)
    for k, (key, lab) in enumerate((("dU", "|dU/dβ|"), ("chi0", "χ"))):
        y = np.abs([at[L][key].value for L in sizes])
        dy = np.array([at[L][key].error for L in sizes])
        norm = y[0]
        P.errorbar(
            ax,
            Ls,
            y / norm,
            dy / norm,
            color=P.CATEGORICAL[k],
            line=False,
            label=f"{lab}: exponent {fits[key]['corrected'][0]:.3f}",
        )
        a, x, c = fits[key]["params_corr"]
        xx = np.geomspace(Ls.min(), Ls.max(), 50)
        ax.plot(
            xx,
            a * xx**x * (1 + c * xx ** (-OMEGA)) / norm,
            color=P.CATEGORICAL[k],
            linewidth=1.1,
            alpha=0.8,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    P.plain_log_ticks(ax, "both")
    ax.set_xlabel("L")
    ax.set_ylabel("value / value at L = 8")
    ax.set_title("c  Scaling at β_c (ω = 0.83)")
    ax.legend(loc="upper left", fontsize=7.5)
    P.save(fig, figure_path(NAME, "overview"))


if __name__ == "__main__":
    main()

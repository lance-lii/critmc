"""Generate docs/results_tables.md from results/*.json.

Every number quoted in the report is produced here from the stored results,
so nothing is transcribed by hand.

    python experiments/make_tables.py [--quick]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from common import RESULTS, ROOT

from critmc.exact import potts
from critmc.fss import format_value as fv


def load(name: str, quick: bool):
    path = RESULTS / f"{name}{'_quick' if quick else ''}.json"
    return json.loads(path.read_text()) if path.exists() else None


def table(header: list[str], rows: list[list[str]]) -> str:
    def cell(c) -> str:
        return str(c).replace("|", "\\|")  # literal bars (as in |m|) would split the column

    out = [
        "| " + " | ".join(cell(h) for h in header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    out += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def pv(pair) -> str:
    return fv(float(pair[0]), float(pair[1]))


def dev(value, error, exact) -> str:
    """Deviation from a reference value in units of the statistical error."""
    value, error = float(value), float(error)  # non-finite values are stored as strings
    if not np.isfinite(error) or error <= 0 or not np.isfinite(value):
        return ""
    return f"{(value - exact) / error:+.1f}σ"


def e01(r) -> str:
    rows = []
    for key, a in r["algorithms"].items():
        rows.append(
            [
                ALGORITHM_NAMES.get(key, key),
                f"{a['pull_mean']:+.2f}",
                f"{a['pull_std']:.2f}",
                f"{a['chi2']:.1f} / {a['dof']}",
                f"{a['ks_p']:.2f}",
            ]
        )
    p = r["pooled"]
    rows.append(
        ["**pooled**", f"{p['mean']:+.2f}", f"{p['std']:.2f}", f"— / {p['n']}", f"{p['ks_p']:.2f}"]
    )
    return table(["algorithm", "mean pull", "sd of pulls", "χ² / dof", "KS p-value"], rows)


def e02(r) -> str:
    s = "**Exact densities of states**\n\n"
    rows = [
        [
            L,
            d["levels"],
            f"10^{d['log10_gmax']:.0f}",
            "cached" if d.get("cached") else f"{d['seconds']:.1f}",
            "✓" if d["check_sum_rule"] else "✗",
        ]
        for L, d in r["dos"].items()
    ]
    s += table(["L", "occupied levels", "largest g(E)", "time (s)", "Σg = 2^N"], rows)
    s += "\n**Leading Fisher zeros** (local exponent from consecutive sizes)\n\n"
    zs = r["leading_zeros"]
    loc = [None] + list(r["local_inv_nu"])
    rows = [
        [
            z["L"],
            f"{z['re']:.10f}",
            f"{z['im']:.10f}",
            f"{z['distance']:.6e}",
            "" if lo is None else f"{lo:.5f}",
        ]
        for z, lo in zip(zs, loc)
    ]
    s += table(["L", "Re u₁", "Im u₁", "|u₁ − u_c|", "local 1/ν"], rows)
    # the same maxima fitted without the 1/L corrections, to show their size
    peaks = [c for c in r["c_max"] if c["L"] >= 16]
    naive = np.polyfit(np.log([c["L"] for c in peaks]), [c["c_max"] for c in peaks], 1)[0]
    s += (
        f"\nSpecific-heat amplitude from exact c_max(L), L = 16–2048, fitted with "
        f"A ln L + B + (C ln L + D)/L: **A = {r['c_amplitude_fit']:.6f}**; exact 8K_c²/π = "
        f"{r['c_amplitude_exact']:.6f}; a plain A ln L + B fit to the same maxima gives "
        f"{naive:.4f}.\n"
    )
    return s


def e03(r) -> str:
    ex = r["exact"]
    rows = []

    def add(q, method, pair, exact, chi2=None, dof=None):
        row = [q, method, pv(pair), f"{exact:.6g}", dev(pair[0], pair[1], exact)]
        if chi2 is None or not dof:
            row += ["—", "", ""]
        else:
            # PDG scale factor: a fit with chi2/dof > 1 has its error inflated by
            # sqrt(chi2/dof); the sizes are independent runs, so chi2 is meaningful.
            scaled = pair[1] * max(1.0, float(np.sqrt(chi2 / dof)))
            row += [f"{chi2:.1f}/{dof}", pv([pair[0], scaled]), dev(pair[0], scaled, exact)]
        rows.append(row)

    def addfit(q, method, fit, exact, sign=1.0):
        add(q, method, [sign * fit["exponent"], fit["error"]], exact, fit["chi2"], fit["dof"])

    def addbg(q, method, bg, exact):
        add(q, method, bg[:2], exact, bg[2], bg[3])

    if "beta_c_from_crossings" in r:
        b = r["beta_c_from_crossings"]
        add("β_c", "Binder crossings, drift ∝ L⁻³", [b["value"], b["error"]], ex["beta_c"])
    add("β_c", "χ′ peak shift", r["peak_fits"]["shift"]["beta_c"], ex["beta_c"])
    add("β_c", "Binder collapse", r["collapse"]["binder"]["beta_c"], ex["beta_c"])
    f = r["fits_at_beta_c"]
    addfit("1/ν", "dU/dβ at β_c", f["dU"], 1.0)
    addfit("1/ν", "d ln⟨m²⟩/dβ at β_c", f["dlogm2"], 1.0)
    if "background" in f["dlogm2"]:
        addbg("1/ν", "d ln⟨m²⟩/dβ, with background", f["dlogm2"]["background"], 1.0)
    add("1/ν", "χ′ peak shift", r["peak_fits"]["shift"]["inv_nu"], 1.0)
    add("1/ν", "Binder collapse", r["collapse"]["binder"]["inv_nu"], 1.0)
    addfit("γ/ν", "χ at β_c", f["chi0"], ex["gamma_over_nu"])
    if "background" in f["chi0"]:
        addbg("γ/ν", "χ at β_c, with background", f["chi0"]["background"], ex["gamma_over_nu"])
    g = r["peak_fits"]["gamma_over_nu"]
    add("γ/ν", "χ′ peak height", [g[0], g[1]], ex["gamma_over_nu"])
    add("γ/ν", "χ collapse", r["collapse"]["chi"]["gamma_over_nu"], ex["gamma_over_nu"])
    addfit("β/ν", "⟨|m|⟩ at β_c", f["absm"], ex["beta_over_nu"], sign=-1.0)
    add("U*", "largest crossing pair", r["U_star_largest"], ex["U_star"])
    c = r["peak_fits"]["c_log_amplitude"]
    add("A (c ~ A ln L)", "specific-heat maxima, + D/L", [c[0], c[1]], ex["c_amplitude"])
    s = table(
        [
            "quantity",
            "estimator",
            "Monte Carlo",
            "exact",
            "deviation",
            "fit χ²/dof",
            "error × √(χ²/dof)",
            "deviation (scaled)",
        ],
        rows,
    )
    s += (
        "\nFor the power-law fits at β_c the last two columns inflate the error by the"
        " scale factor √(χ²/dof) (when > 1), since χ²/dof well above 1 means the"
        " fitted form does not describe the data to their statistical precision.\n"
    )
    s += "\n**Observables at the exact β_c** (c compared with Kaufman's exact finite-L value)\n\n"
    rows = []
    for L, o in r["at_beta_c"].items():
        c_ex = r["c_exact_at_beta_c"][L]
        rows.append(
            [
                L,
                pv(o["U"]),
                pv(o["dU"]),
                pv(o["chi0"]),
                pv(o["absm"]),
                pv(o["c"]),
                f"{c_ex:.5f}",
                dev(o["c"][0], o["c"][1], c_ex),
            ]
        )
    s += table(["L", "U₄", "dU/dβ", "χ", "⟨|m|⟩", "c (MC)", "c (exact)", "dev."], rows)
    if "c_max_pulls" in r["peak_fits"]:
        pulls = ", ".join(f"{v:+.2f}" for v in r["peak_fits"]["c_max_pulls"])
        s += f"\nSpecific-heat maxima against Kaufman's exact c_max(L), pulls by size: {pulls}.\n"
    s += "\n**Binder crossings**\n\n"
    rows = [[f"({c['L']}, {c['L2']})", pv(c["beta"]), pv(c["U"])] for c in r["crossings"]]
    s += table(["pair", "β*", "U*"], rows)
    return s


def e04(r) -> str:
    names = {
        "metropolis": "Metropolis",
        "heatbath": "Heat bath",
        "sw": "Swendsen–Wang",
        "wolff": "Wolff",
    }
    rows = []
    for algo, f in r["fits"].items():
        lit = r["literature"].get(algo)
        rows.append(
            [
                names[algo],
                fv(f["e"]["z"], f["e"]["dz"]),
                fv(f["m2"]["z"], f["m2"]["dz"]),
                f"{int(f['e']['L_min'])}",
                "" if lit is None else pv(lit),
            ]
        )
    s = table(["algorithm", "z_int (energy)", "z_int (m²)", "L_min of fit", "literature z"], rows)
    s += "\n**Integrated autocorrelation times (sweeps)**\n\n"
    sizes = sorted({L for t in r["table"].values() for L in t["L"]})
    rows = []
    for algo, t in r["table"].items():
        d = dict(zip(t["L"], zip(t["tau_e"], t["dtau_e"])))
        rows.append([names[algo]] + [fv(*d[L]) if L in d else "—" for L in sizes])
    s += table(["τ_int(E)"] + [f"L={L}" for L in sizes], rows)
    s += "\n"
    rows = []
    for algo, t in r["table"].items():
        d = dict(zip(t["L"], zip(t["tau_m2"], t["dtau_m2"])))
        rows.append([names[algo]] + [fv(*d[L]) if L in d else "—" for L in sizes])
    s += table(["τ_int(m²)"] + [f"L={L}" for L in sizes], rows)
    slow = r.get("slow_mode")
    if slow:
        s += (
            "\n**Why the energy's exponent is lower (local algorithms).** The slowest mode"
            " relaxes in τ_exp; it carries the share A_E of the energy's fluctuations, and"
            " A_E·c is roughly constant (c: exact specific heat of the L×L torus).\n\n"
        )
        rows = []
        for algo, t in slow["algorithms"].items():
            for i, L in enumerate(t["L"]):
                rows.append(
                    [
                        names[algo],
                        f"{L}",
                        f"{t['c'][i]:.3f}",
                        fv(t["tau_exp_m2"][i], t["dtau_exp_m2"][i]),
                        fv(t["tau_exp_e"][i], t["dtau_exp_e"][i]),
                        fv(t["share_m2"][i], t["dshare_m2"][i]),
                        fv(t["share_e"][i], t["dshare_e"][i]),
                        fv(t["share_e_times_c"][i], t["dshare_e_times_c"][i]),
                    ]
                )
        s += table(
            ["algorithm", "L", "c", "τ_exp from m²", "τ_exp from E", "A_m²", "A_E", "A_E·c"],
            rows,
        )
        s += "\n"
        rows = []
        for algo, t in slow["algorithms"].items():
            f = t["fits"]
            rows.append(
                [
                    names[algo],
                    fv(r["fits"][algo]["e"]["z"], r["fits"][algo]["e"]["dz"]),
                    f"{t['z_expected_from_c']:.2f}",
                    "—" if f["tau_e_times_c"] is None else pv(_z(f["tau_e_times_c"])),
                    "—" if f["tau_exp_m2"] is None else pv(_z(f["tau_exp_m2"])),
                ]
            )
        s += table(
            [
                "algorithm",
                "z from τ_int(E)",
                "expected for L^z/c",
                "z from τ_int(E)·c",
                "z from τ_exp",
            ],
            rows,
        )
    return s


def _z(fit: dict) -> tuple[float, float]:
    return fit["z"], fit["dz"]


def e05(r) -> str:
    rows = []
    for v, label in (("original", "Wang–Landau"), ("1/t", "1/t refinement")):
        d = r[v]
        rows.append(
            [
                label,
                f"{d['final_mean_error']:.2e}",
                f"{d['late_slope']:+.2f} ({d['late_points']} points)",
                f"{d['c_max_abs_dev']:.1e}",
            ]
        )
    return table(
        [
            "algorithm",
            f"mean |Δ ln g| at t = {r['t_max']:.0e}",
            "late slope of error",
            "max |Δc| (T = 1.5–3.5)",
        ],
        rows,
    )


def e06(r) -> str:
    lh = r["latent_heat"]
    per_l = dict(
        zip([int(v) for v in lh["L"]], zip(lh["cmax_per_L"]["value"], lh["cmax_per_L"]["error"]))
    )
    rows = []
    for L, t in r["table"].items():
        lat = [
            t["e_disordered"][0] - t["e_ordered"][0],
            np.hypot(t["e_disordered"][1], t["e_ordered"][1]),
        ]
        rows.append(
            [
                L,
                pv(t["beta_eqw"]),
                pv(t["e_ordered"]),
                pv(t["e_disordered"]),
                pv(lat),
                pv(per_l[int(L)]),
                pv(t["log_ratio"]),
            ]
        )
    s = table(
        [
            "L",
            "β_eqw",
            "⟨e⟩_ordered",
            "⟨e⟩_disordered",
            "Δe (means)",
            "Δe (c_max)",
            "ln(P_max/P_min)",
        ],
        rows,
    )
    bc = r["beta_c"]
    ex = lh["exact"]

    def row(q, method, pair, exact, fmt):
        return [q, method, pv(pair), fmt.format(exact), dev(pair[0], pair[1], exact)]

    s += "\n"
    s += table(
        ["quantity", "estimator", "Monte Carlo", "exact", "deviation"],
        [
            row("latent heat", "c_max/N = (βΔe/2)² + B/N, L ≥ 16", lh["cmax_route"], ex, "{:.6f}"),
            row(
                "latent heat",
                "phase-conditional means, L ≥ 24 plateau",
                lh["plateau_L24"],
                ex,
                "{:.6f}",
            ),
            row("latent heat", "phase-conditional means, Δe + b/L", lh["fit_1overL"], ex, "{:.6f}"),
            row("β_c", "equal weight, β_c + b/L²", bc["equal_weight_fit"], bc["exact"], "{:.7f}"),
            row(
                "β_c", "equal height, + b/L² + c/L⁴", bc["equal_height_fit"], bc["exact"], "{:.7f}"
            ),
            row(
                "2σ_od = 1/ξ_d",
                "ln(P_max/P_min)/L, + b/L",
                r["interface"]["two_sigma_fit"],
                potts.interface_tension(int(r["q"])),
                "{:.5f}",
            ),
        ],
    )
    return s


def e07(r) -> str:
    rows = [[L, pv(c)] for L, c in r["crossings"].items()]
    s = table(["L", "T*(L): Υ = 2T/π"], rows)
    ref = r["reference"]["T_bkt"]
    t2 = r["T_bkt_crossing_fit"]
    rows = [
        [
            "crossings, T* = T_BKT + a/(ln L)²",
            pv(t2),
            f"{t2[2]:.1f} / {t2[3]}",
            dev(t2[0], t2[1], ref),
        ]
    ]
    t3 = r.get("T_bkt_crossing_fit_lnL0")
    if t3:
        rows.append(
            [
                "crossings, T* = T_BKT + a/(ln L + c)²",
                pv(t3),
                f"{t3[2]:.1f} / {t3[3]}",
                dev(t3[0], t3[1], ref),
            ]
        )
    wm = r["weber_minnhagen"]
    if "error" in wm:
        rows.append(
            [
                "Weber–Minnhagen, fine grid + bootstrap",
                fv(wm["T_bkt"], wm["error"]),
                "—",
                dev(wm["T_bkt"], wm["error"], ref),
            ]
        )
    s += "\n" + table(["estimator", "T_BKT", "χ² / dof", f"deviation from {ref}"], rows)
    e = r["eta_eff"]
    s += (
        f"\nEffective η from χ ~ L^(2−η) at T = {e[2]}: {fv(e[0], e[1])} "
        "(1/4 at T_BKT, with logarithmic corrections).\n"
    )
    return s


def e08(r) -> str:
    ref = r["reference"]
    f = r["fits"]
    rows = [
        [
            "β_c",
            "Binder crossings",
            pv(r["beta_c"]),
            f"{ref['beta_c']:.9f}",
            dev(r["beta_c"][0], r["beta_c"][1], ref["beta_c"]),
        ],
        [
            "U*",
            "crossings, + L^−ω",
            pv(r["U_star"]),
            f"{ref['U_star']:.4f}",
            dev(r["U_star"][0], r["U_star"][1], ref["U_star"]),
        ],
    ]
    for key, q, refv, sign in (
        ("dU", "1/ν", ref["1/nu"], 1),
        ("dlogm2", "1/ν", ref["1/nu"], 1),
        ("chi0", "γ/ν", ref["gamma/nu"], 1),
        ("absm", "β/ν", ref["beta/nu"], -1),
    ):
        for kind, label in (("plain", "L ≥ 12"), ("corrected", "all L, + L^−ω")):
            v, e = sign * f[key][kind][0], f[key][kind][1]
            rows.append([q, f"{key}, {label}", fv(v, e), f"{refv:.5f}", dev(v, e, refv)])
    s = table(["quantity", "estimator", "Monte Carlo", "literature", "deviation"], rows)
    s += "\n"
    s += table(
        ["pair", "β*", "U*"],
        [[f"({c['L']}, {c['L2']})", pv(c["beta"]), pv(c["U"])] for c in r["crossings"]],
    )
    return s


def e09(r) -> str:
    rows = [[L, c["samples"], len(c["temperatures"])] for L, c in r["config"].items()]
    s = table(["L", "disorder samples", "temperatures"], rows)
    s += "\n"
    rows = []
    for c in r["crossings"]:
        t, e = float(c["T"]), float(c["error"])
        cell = (
            fv(t, e)
            if np.isfinite(t) and np.isfinite(e)
            else ("not found" if not np.isfinite(t) else f"{t:.3f}")
        )
        rows.append([f"({c['L1']}, {c['L2']})", c["observable"], cell])
    s += table(["pair", "observable", "crossing temperature"], rows)
    if "scaling_fit" in r:
        sf = r["scaling_fit"]
        lo, hi = sf["window"]
        s += "\n" + table(
            ["joint scaling fit of ξ_L/L", "Monte Carlo", "literature", "deviation"],
            [
                [f"T_c (T ∈ [{lo}, {hi}])", pv(sf["T_c"]), "0.951(9)", dev(*sf["T_c"], 0.951)],
                ["ν", pv(sf["nu"]), "2.44(9)", dev(*sf["nu"], 2.44)],
                ["χ² / dof", f"{sf['chi2']:.1f} / {sf['dof']}", "", ""],
            ],
        )
    s += f"\nLiterature: {r['reference']['source']}.\n"
    return s


def e10(r) -> str:
    rows = [
        [b["label"], b["updates"], b["n_sites"], f"{b['site_updates_per_s'] / 1e6:.1f}"]
        for b in r["suite"]
    ]
    return table(["system", "updates", "N", "10⁶ site updates / s"], rows)


ALGORITHM_NAMES = {
    "metropolis": "Metropolis",
    "heatbath": "Heat bath",
    "sw": "Swendsen–Wang",
    "wolff": "Wolff",
}


def e12(r) -> str:
    windows = r["windows"]
    k0 = windows.index(r["default_window"])
    n_seeds = r["n_seeds"]
    observables = {"e": "energy", "c": "specific heat"}

    def pm(value, error, digits=3) -> str:
        return f"{value:.{digits}f} ± {error:.{digits}f}"

    rows = []
    for key, a in r["algorithms"].items():
        for obs, label in observables.items():
            o, p = a[obs], a[obs]["pooled"]
            rows.append(
                [
                    ALGORITHM_NAMES.get(key, key),
                    label,
                    f"{o['bias_chi2']:.1f} / {o['bias_dof']}",
                    f"{o['bias_p']:.2f}",
                    pm(p["error_ratio"][k0], p["error_ratio_error"][k0]),
                    f"{p['pull_mean'][k0]:+.3f} ± {p['pull_mean_error'][k0]:.3f}",
                    pm(p["pull_sd"][k0], p["pull_sd_error"][k0]),
                    f"{100 * p['within_1'][k0]:.1f}%",
                    f"{p['beyond_3'][k0]} ({0.0027 * p['n']:.0f})",
                ]
            )
    out = (
        f"{n_seeds} independent runs per algorithm and temperature, 20 temperatures, "
        f"Γ-method window S = {r['default_window']:g}. "
        "Expected for an unbiased sampler with correct errors: χ² ≈ dof, ratio 1, "
        "mean pull 0, sd 1, 68.3% within 1σ.\n\n"
    )
    out += table(
        [
            "algorithm",
            "observable",
            "bias χ² / dof",
            "p",
            "scatter / quoted error",
            "mean pull",
            "sd of pulls",
            "within 1σ",
            "beyond 3σ (expected)",
        ],
        rows,
    )

    out += "\nWidth of the pulls against the window parameter S, all temperatures:\n\n"
    rows = []
    for key, a in r["algorithms"].items():
        for obs, label in observables.items():
            p = a[obs]["pooled"]
            rows.append(
                [ALGORITHM_NAMES.get(key, key), label]
                + [f"{sd:.3f}" for sd in p["pull_sd"]]
                + [f"{p['pull_sd_error'][k0]:.3f}"]
            )
    out += table(["algorithm", "observable"] + [f"S = {s:g}" for s in windows] + ["± (each)"], rows)

    out += (
        "\nWhere the mean pull comes from. An estimate and its own error bar fluctuate "
        "together, which shifts the mean pull without any bias in the estimate:\n\n"
    )
    rows = []
    for key, a in r["algorithms"].items():
        for obs, label in observables.items():
            p = a[obs]["pooled"]
            rows.append(
                [
                    ALGORITHM_NAMES.get(key, key),
                    label,
                    f"{p['pull_mean'][k0]:+.3f} ± {p['pull_mean_error'][k0]:.3f}",
                    f"{p['pull_mean_from_bias'][k0]:+.3f}",
                    f"{p['pull_mean_from_correlation'][k0]:+.3f}",
                ]
            )
    out += table(
        ["algorithm", "observable", "mean pull", "from an offset", "from the error bar"], rows
    )

    tail = r["tail"]
    temps = r["temperatures"]
    out += (
        f"\nWhy the errors come out short. One chain of {tail['runs']} run lengths per "
        "algorithm and temperature gives the integrated autocorrelation time summed out to "
        f"{tail['window']:g} τ_int; cut into run-length pieces it gives the time the automatic "
        "window finds. The square root of their ratio predicts scatter / quoted error "
        f"(S = {r['default_window']:g}, all temperatures; the last column compares the two "
        "temperature by temperature). τ_int and the decay time of the tail "
        "of the autocorrelation function are quoted at the slowest temperature:\n\n"
    )
    rows = []
    for key, a in tail["algorithms"].items():
        for obs, label in observables.items():
            c, p = a[obs], a[obs]["pooled"]
            slow = max(range(len(temps)), key=lambda i, c=c: c["tau_int"][i])
            rows.append(
                [
                    ALGORITHM_NAMES.get(key, key),
                    label,
                    f"{temps[slow]:.3g}",
                    pm(c["tau_int"][slow], c["tau_int_error"][slow], 2),
                    f"{c['tail_time'][slow]:.1f}",
                    f"{c['tail_time'][slow] / c['tau_int'][slow]:.1f}",
                    pm(p["predicted_ratio"][k0], p["predicted_ratio_error"][k0]),
                    pm(p["measured_ratio"][k0], p["measured_ratio_error"][k0]),
                    f"{c['chi2']:.1f} / {c['dof']}",
                ]
            )
    out += table(
        [
            "algorithm",
            "observable",
            "slowest T",
            "τ_int",
            "tail decay time",
            "tail / τ_int",
            "predicted scatter / error",
            "measured",
            "χ² / dof by temperature",
        ],
        rows,
    )

    out += "\nThe same prediction against the window parameter S, measured value in brackets:\n\n"
    rows = []
    for key, a in tail["algorithms"].items():
        for obs, label in observables.items():
            p = a[obs]["pooled"]
            rows.append(
                [ALGORITHM_NAMES.get(key, key), label]
                + [f"{x:.3f} ({y:.3f})" for x, y in zip(p["predicted_ratio"], p["measured_ratio"])]
                + [f"{p['measured_ratio_error'][k0]:.3f}"]
            )
    out += table(
        ["algorithm", "observable"] + [f"S = {s:g}" for s in windows] + ["± (measured)"], rows
    )

    first = next(iter(r["algorithms"].values()))["single_seed"]
    out += (
        f"\nOne seed gives {first['n_pulls']} pulls per algorithm (the E01 row). "
        f"Across the {n_seeds} seeds:\n\n"
    )
    header = ["algorithm", "sd of the row's mean pull (if independent)", "rows with KS p < 0.05"]
    with_e01 = "e01" in first
    if with_e01:
        header += ["E01 mean pull", "seeds at least as far", "E01 KS p", "seeds as small"]
    rows = []
    for key, a in r["algorithms"].items():
        s = a["single_seed"]
        row = [
            ALGORITHM_NAMES.get(key, key),
            f"{s['mean_sd']:.3f} ({s['mean_sd_expected']:.3f})",
            f"{100 * s['share_ks_below_0.05']:.1f}%",
        ]
        if with_e01:
            e = s["e01"]
            row += [
                f"{e['pull_mean']:+.2f}",
                f"{100 * e['share_mean_as_far']:.1f}%",
                f"{e['ks_p']:.2f}",
                f"{100 * e['share_ks_as_small']:.1f}%",
            ]
        rows.append(row)
    return out + table(header, rows)


SECTIONS = [
    ("e01_validation", "E01 — validation against the exact finite-lattice solution", e01),
    ("e02_exact", "E02 — exact results", e02),
    ("e03_ising2d_fss", "E03 — finite-size scaling of the 2D Ising model", e03),
    ("e04_dynamics", "E04 — dynamic critical exponents", e04),
    ("e05_wang_landau", "E05 — Wang–Landau convergence", e05),
    ("e06_potts_first_order", "E06 — first-order transition of the 10-state Potts model", e06),
    ("e07_xy_bkt", "E07 — BKT transition of the XY model", e07),
    ("e08_ising3d_fss", "E08 — 3D Ising model", e08),
    ("e09_spin_glass", "E09 — 3D Edwards–Anderson spin glass", e09),
    ("e10_benchmarks", "E10 — kernel throughput", e10),
    ("e12_calibration", "E12 — many-seed calibration of samplers and error bars", e12),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    parts = [
        "# Results tables\n",
        "Generated by `experiments/make_tables.py` from `results/*.json`; do not edit by hand.\n",
    ]
    for name, title, fn in SECTIONS:
        r = load(name, args.quick)
        if r is None:
            continue
        meta = r["meta"]
        parts.append(f"\n## {title}\n")
        # no wall time here: re-runs reuse cached raw data, so it says little about the cost
        parts.append(f"_critmc {meta['critmc_version']}, seed {meta['seed']}._\n\n")
        parts.append(fn(r))
    out = ROOT / "docs" / f"results_tables{'_quick' if args.quick else ''}.md"
    out.write_text("".join(parts), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

"""Entry point for a toy illustration on synthetic data.

Inspired by Cai et al., Prediction with Expert Advice: Anytime Regret with
Many Experts Matches the Fixed-Time Constant (arXiv:2609.27206).

The toy asks one question. When a Hedge learner does not know the horizon,
how far above the fixed-time scale sqrt(t ln n / 2) can one simple,
deterministic adversary push its regret? Two learner families are swept.
  1. A fixed learning rate tuned to one horizon H, evaluated at other times.
  2. The decreasing rate c * sqrt(ln n / t), for a grid of constants c.
The adversary and all sweep settings are this toy's own choices. The regret
values are lower bounds on the worst case for these learners only. They say
nothing about other algorithms.

Standard library only. matplotlib draws the figure when it is installed,
otherwise a built-in PNG writer (png_fallback.py) draws it.

Usage, from the repo root: python3 src/run_demo.py
"""
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import png_fallback  # noqa: E402
from toy_hedge import (decreasing_bound_ratio, decreasing_rate,  # noqa: E402
                       fixed_bound_ratio, fixed_rate, phase_a_regret,
                       phase_b_regret, worst_ratio)

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results")

H = 5000                                  # horizon the fixed rate is tuned to
N_LEFT = 10 ** 6                          # number of experts, left panel
NS = [10 ** 2, 10 ** 6, 10 ** 18]         # numbers of experts, right panel
CS = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0]
T_RIGHT = (500, 20000, 10)                # t grid (low, high, points), right
TOL = 1e-9
SEED = 0                                  # used only by the brute force check
TITLE = "Toy Hedge learners vs a tie then reveal adversary (synthetic data)"


def even_grid(lo, hi, num):
    """Even integers spaced geometrically from lo to hi."""
    vals = []
    for i in range(num):
        v = 2 * int(round(lo * (hi / lo) ** (i / (num - 1)) / 2.0))
        if v >= 2 and v not in vals:
            vals.append(v)
    return vals


def brute_force_regret(rate, n, m, k, seed):
    """Play the same adversary on n explicit experts with random labels.

    The two halves and the revealed expert are drawn with a seeded generator.
    By symmetry the regret should equal the grouped simulation.
    """
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    in_a = [False] * n
    for i in order[: n // 2]:
        in_a[i] = True
    revealed = rng.randrange(n)
    cum = [0.0] * n
    learner = 0.0
    for s in range(1, m + k + 1):
        eta = rate(s)
        lo = min(cum)
        w = [math.exp(-eta * (x - lo)) for x in cum]
        total = sum(w)
        if s <= m:
            hit_a = s % 2 == 1
            loss = [1.0 if in_a[i] == hit_a else 0.0 for i in range(n)]
        else:
            loss = [0.0 if i == revealed else 1.0 for i in range(n)]
        learner += sum(a * b for a, b in zip(w, loss)) / total
        cum = [a + b for a, b in zip(cum, loss)]
    return learner - min(cum)


def check_grouped_simulation():
    """Largest gap between the brute force and grouped regret on a few cases."""
    n = 64
    cases = [(fixed_rate(0.3), 40, 30), (fixed_rate(1.5), 10, 12),
             (decreasing_rate(2.0, math.log(n)), 60, 20),
             (decreasing_rate(0.8, math.log(n)), 30, 40)]
    gap = 0.0
    for i, (rate, m, k) in enumerate(cases):
        grouped = phase_a_regret(rate, m)[m] + phase_b_regret(rate, math.log(n - 1), m, k)
        gap = max(gap, abs(grouped - brute_force_regret(rate, n, m, k, SEED + i)))
    return gap


def _s(x, y, label, gray, ls, marker):
    """One plotted series, shared by both drawing backends."""
    return {"x": list(x), "y": list(y), "label": label, "gray": gray,
            "ls": ls, "marker": marker}


def build_panels(t_left, fixed_r, dec2_r, sweep):
    """Panel descriptions (data, labels, limits) for the two subplots."""
    r2 = math.sqrt(2.0)
    ylab = "worst regret / sqrt(t ln n / 2)"
    x = [t / H for t in t_left]
    left = {
        "title": "n = 10^6, fixed rate tuned to H = 5000",
        "xlabel": "t / H (log scale)", "ylabel": ylab,
        "xlim": (0.04, 25.0), "ylim": (0.5, 2.6), "xlog": True,
        "xticks": [0.1, 1, 10], "yticks": [0.5, 1, 1.5, 2, 2.5],
        "legend_loc": "upper center", "legend_x": 0.15, "legend_y": 0.02,
        "series": [
            _s([0.04, 25.0], [1, 1], "levels 1 and sqrt(2)", 150, ":", ""),
            _s([0.04, 25.0], [r2, r2], "", 150, ":", ""),
            _s(x, [fixed_bound_ratio(t, H) for t in t_left],
               "standard bound, fixed rate", 0, "--", ""),
            _s(x, fixed_r, "toy adversary, fixed rate", 0, "-", "o"),
            _s(x, dec2_r, "toy adversary, decreasing c = 2", 110, "-", "s"),
        ],
    }
    right_series = [
        _s([0.6, 4.2], [1, 1], "levels 1 and sqrt(2)", 150, ":", ""),
        _s([0.6, 4.2], [r2, r2], "", 150, ":", ""),
        _s(CS, [decreasing_bound_ratio(c) for c in CS], "standard bound", 0, "--", ""),
    ]
    for n, gray, mk in zip(NS, (0, 90, 160), ("o", "s", "^")):
        label = "toy adversary, n = 10^%d" % round(math.log10(n))
        right_series.append(_s(CS, sweep[n], label, gray, "-", mk))
    right = {
        "title": "Decreasing rate c sqrt(ln n / t)",
        "xlabel": "c (worst over t in [500, 20000])", "ylabel": ylab,
        "xlim": (0.6, 4.2), "ylim": (0.6, 2.4), "xlog": False,
        "xticks": [1, 2, 3, 4], "yticks": [1, 1.5, 2],
        "legend_loc": "lower right", "legend_x": 0.3, "legend_y": 0.6,
        "series": right_series,
    }
    return [left, right]


def draw(path, panels, title):
    """Draw with matplotlib (Agg) if available, else with the built-in writer."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        png_fallback.draw_figure(path, panels, title)
        return "built-in PNG writer (matplotlib not installed)"
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.5), dpi=120)
    for ax, p in zip(axes, panels):
        for s in p["series"]:
            ax.plot(s["x"], s["y"], color=str(s["gray"] / 255.0), ls=s["ls"],
                    marker=s["marker"] or None, ms=3.5, lw=1.1,
                    label=s["label"] or "_nolegend_")
        if p["xlog"]:
            ax.set_xscale("log")
        ax.set_xlim(*p["xlim"])
        ax.set_ylim(*p["ylim"])
        ax.set_xlabel(p["xlabel"], fontsize=9)
        ax.set_ylabel(p["ylabel"], fontsize=9)
        ax.set_title(p["title"], fontsize=9)
        ax.legend(fontsize=7, loc=p["legend_loc"])
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return "matplotlib"


def main():
    start = time.time()
    os.makedirs(OUT, exist_ok=True)
    ok = True

    # Left panel: a fixed rate tuned to H, and the decreasing rate with c = 2.
    log_n = math.log(N_LEFT)
    t_left = even_grid(H // 20, 20 * H, 25)
    fixed = fixed_rate(math.sqrt(8.0 * log_n / H))
    dec2 = decreasing_rate(2.0, log_n)
    pa_fixed = phase_a_regret(fixed, t_left[-1])
    pa_dec2 = phase_a_regret(dec2, t_left[-1])
    fixed_r = [worst_ratio(fixed, N_LEFT, t, pa_fixed) for t in t_left]
    dec2_r = [worst_ratio(dec2, N_LEFT, t, pa_dec2) for t in t_left]
    for t, a, b in zip(t_left, fixed_r, dec2_r):
        ok = ok and a <= fixed_bound_ratio(t, H) + TOL
        ok = ok and b <= decreasing_bound_ratio(2.0) + TOL
    at_h = worst_ratio(fixed, N_LEFT, H, pa_fixed)

    # Right panel: sweep c for the decreasing rate at several n.
    t_right = even_grid(*T_RIGHT)
    sweep = {}
    for n in NS:
        row = []
        for c in CS:
            rate = decreasing_rate(c, math.log(n))
            pa = phase_a_regret(rate, t_right[-1])
            worst = max(worst_ratio(rate, n, t, pa) for t in t_right)
            ok = ok and worst <= decreasing_bound_ratio(c) + TOL
            row.append(worst)
        sweep[n] = row
    best = {n: min(range(len(CS)), key=lambda i: sweep[n][i]) for n in NS}
    gap = check_grouped_simulation()

    results = {
        "fixed_at_H_div_20": round(fixed_r[0], 4),
        "fixed_at_H": round(at_h, 4),
        "fixed_at_20H": round(fixed_r[-1], 4),
        "dec_c2_min_over_t": round(min(dec2_r), 4),
        "dec_c2_max_over_t": round(max(dec2_r), 4),
        "best_c_n1e6": CS[best[10 ** 6]],
        "best_worst_n1e2": round(sweep[10 ** 2][best[10 ** 2]], 4),
        "best_worst_n1e6": round(sweep[10 ** 6][best[10 ** 6]], 4),
        "best_worst_n1e18": round(sweep[10 ** 18][best[10 ** 18]], 4),
        "bound_floor_on_c_grid": round(min(decreasing_bound_ratio(c) for c in CS), 4),
        "below_bounds": "yes" if ok else "no",
        "brute_force_gap": float("%.3g" % gap),
    }
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    backend = draw(os.path.join(OUT, "figure.png"), build_panels(t_left, fixed_r, dec2_r, sweep), TITLE)

    print("Toy illustration on synthetic data (deterministic adversary, Hedge learners).")
    print("Ratio = worst regret found / sqrt(t ln n / 2). Lower bounds for these learners only.")
    print("Fixed rate tuned to H=%d, n=10^6: t=H/20 %.3f, t=H %.3f, t=20H %.3f"
          % (H, fixed_r[0], at_h, fixed_r[-1]))
    print("Decreasing rate c=2, n=10^6: ratio from %.3f to %.3f over t in [%d, %d]"
          % (min(dec2_r), max(dec2_r), t_left[0], t_left[-1]))
    for n in NS:
        print("n=10^%d: best c on grid %.2f, worst ratio over t in [%d, %d] %.3f"
              % (round(math.log10(n)), CS[best[n]], t_right[0], t_right[-1], sweep[n][best[n]]))
    print("Standard decreasing rate bound, smallest value on the c grid: %.3f"
          % results["bound_floor_on_c_grid"])
    print("All toy regrets below the standard Hedge bounds: %s" % results["below_bounds"])
    print("Grouped vs brute force simulation (n=64), max gap: %.2e" % gap)
    print("Figure drawn with %s. Wrote results/results.json and results/figure.png" % backend)
    print("Elapsed %.1f s" % (time.time() - start))


if __name__ == "__main__":
    main()

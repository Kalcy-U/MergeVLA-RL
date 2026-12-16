"""Plot train-time fewshot5 success curves, grouped by merge/best/early.
Each run: thin line. Group: bold mean + shaded +/-std band (across runs at each step).
x = global_step, y = env/success_once (train-time eval success rate).
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = os.path.dirname(os.path.abspath(__file__))
GROUPS = {
    "merge":  ["merge_012054",],
    "best":   ["best_140211"],
}
COLORS = {"merge": "#D83466", "best": "#5286E8"}

def ema(x, alpha=0.6):
    """TensorBoard-style causal EMA: s_t = alpha*s_{t-1} + (1-alpha)*x_t."""
    s = np.empty_like(x, float)
    s[0] = x[0]
    for i in range(1, len(x)):
        s[i] = alpha * s[i - 1] + (1 - alpha) * x[i]
    return s

def load_curve(run):
    ea = EventAccumulator(os.path.join(ROOT, run), size_guidance={"scalars": 0})
    ea.Reload()
    s = ea.Scalars("env/success_once")
    return np.array([e.step for e in s]), np.array([e.value for e in s], float)

# resample each run onto integer step grid 0..99 (linear interp on its own range)
GRID = np.arange(0, 100)
curves = {}
for g, runs in GROUPS.items():
    grp = []
    for r in runs:
        st, vl = load_curve(r)
        # clip to the run's covered range so we don't extrapolate
        lo, hi = st.min(), st.max()
        mask = (GRID >= lo) & (GRID <= hi)
        xs = GRID[mask].astype(float)
        ys = np.interp(xs, st, vl)
        grp.append((xs, ys))
    curves[g] = grp

fig, ax = plt.subplots(figsize=(4, 4))
for g, grp in curves.items():
    c = COLORS[g]
    # smooth each run (TensorBoard-style EMA, smoothing=0.6), then stack on common grid
    allsteps = sorted(set(np.concatenate([xs for xs, _ in grp]).astype(int)))
    sm = []
    for xs, ys in grp:
        ys_s = ema(ys, 0.8)
        sm.append((xs.astype(int), ys_s))
    mean = np.full(len(allsteps), np.nan)
    lo = np.full(len(allsteps), np.nan)
    hi = np.full(len(allsteps), np.nan)
    for i, stp in enumerate(allsteps):
        vals = []
        for xs_i, ys_s in sm:
            j = np.where(xs_i == stp)[0]
            if j.size:
                vals.append(ys_s[j[0]])
        if vals:
            mean[i] = np.mean(vals)
            lo[i] = np.min(vals)
            hi[i] = np.max(vals)
    x = np.array(allsteps, float)
    # upper/lower envelope (semi-transparent) + bold mean line
    ax.fill_between(x, lo, hi, color=c, alpha=0.16)
    ax.plot(x, mean, color=c, lw=1.6, label=f"{g} (mean)")

ax.set_xlabel("RL global step")
ax.set_ylabel("success rate")
ax.set_title("Pi05 metaworld training curves (success)")
ax.set_xlim(0, 99)
ax.set_ylim(0.25, 0.7)
ax.grid(alpha=0.2)
ax.legend(loc="lower right")
fig.tight_layout()
out = os.path.join(ROOT, "train_curves_merge_best_early.png")
fig.savefig(out, dpi=160)
print("saved", out)

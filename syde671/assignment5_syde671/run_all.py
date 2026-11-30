"""Generate all figures for SYDE 671 Assignment 5."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from optical_flow import load_gray, optical_flow, horn_schunck

D, OUT, MEDIA = "data/", "outputs/", "media/"
os.makedirs(OUT, exist_ok=True)
os.makedirs(MEDIA, exist_ok=True)
TAU = 0.01
PAIRS = {  # name: (frame1, frame2, quiver step, LK windows)
    "synth":    (D + "synth/synth_000.pgm", D + "synth/synth_001.pgm", 4, [(9, 9), (15, 15)]),
    "sphere":   (D + "sphere/sphere.0.ppm", D + "sphere/sphere.1.ppm", 5, [(15, 15), (21, 21)]),
    "corridor": (D + "corridor/bt.000.pgm", D + "corridor/bt.001.pgm", 8, [(15, 15), (21, 21)]),
}


def quiver(ax, I, u, v, step, title):
    ax.imshow(I, cmap="gray", vmin=I.min(), vmax=I.max())
    H, W = I.shape
    ys, xs = np.mgrid[step // 2:H:step, step // 2:W:step]
    uu, vv = u[ys, xs], v[ys, xs]
    ok = ~np.isnan(uu)
    ax.quiver(xs[ok], ys[ok], uu[ok], vv[ok], color="red", angles="xy",
              scale_units="xy", scale=1, width=0.004, headwidth=4)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def single(I, u, v, step, title, fname):
    fig, ax = plt.subplots(figsize=(5, 5))
    quiver(ax, I, u, v, step, title)
    fig.tight_layout()
    fig.savefig(MEDIA + fname, dpi=150)
    plt.close(fig)


stats = []
for name, (a, b, step, wins) in PAIRS.items():
    I1, I2 = load_gray(a), load_gray(b)
    # ---- Part A: required LK plots
    for ws in wins:
        u, v = optical_flow(I1, I2, ws, TAU)
        single(I1, u, v, step, f"LK {name}, {ws[0]}x{ws[1]}, tau={TAU}", f"lk_{name}_{ws[0]}x{ws[1]}.png")
        ok = ~np.isnan(u)
        stats.append((f"LK {name} {ws[0]}x{ws[1]}", ok.mean(), np.mean(u[ok]), np.mean(v[ok]), np.percentile(np.hypot(u[ok], v[ok]), 95)))
    # ---- Part A extra: window-size sweep
    sweep = [(5, 5), (9, 9), (15, 15), (31, 31)]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.3))
    for ax, ws in zip(axs, sweep):
        u, v = optical_flow(I1, I2, ws, TAU)
        quiver(ax, I1, u, v, step, f"{ws[0]}x{ws[1]} ({100*np.mean(~np.isnan(u)):.0f}% valid)")
    fig.suptitle(f"LK window-size sweep: {name}")
    fig.tight_layout(); fig.savefig(MEDIA + f"lk_sweep_{name}.png", dpi=130); plt.close(fig)
    # ---- Part B: Horn-Schunck at lambda=150
    u, v = horn_schunck(I1, I2, 150)
    single(I1, u, v, step, f"Horn-Schunck {name}, lambda=150", f"hs_{name}_150.png")
    stats.append((f"HS {name} lam=150", 1.0, u.mean(), v.mean(), np.percentile(np.hypot(u, v), 95)))
    # ---- Part B extra: lambda sweep (+ literal lambda=150 on [0,1] data)
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.3))
    cfgs = [(150, False, "lambda=150 on [0,1] data (literal)"), (15, True, "lambda=15"),
            (150, True, "lambda=150 (0-255 units)"), (1500, True, "lambda=1500")]
    for ax, (lam, scaled, t) in zip(axs, cfgs):
        u, v = horn_schunck(I1, I2, lam, lam_in_255_units=scaled)
        quiver(ax, I1, u, v, step, t)
        stats.append((f"HS {name} {t}", 1.0, u.mean(), v.mean(), np.percentile(np.hypot(u, v), 95)))
    fig.suptitle(f"Horn-Schunck lambda sweep: {name}")
    fig.tight_layout(); fig.savefig(MEDIA + f"hs_sweep_{name}.png", dpi=130); plt.close(fig)

with open(OUT + "stats.txt", "w") as f:
    f.write(f"{'config':55s} valid  mean_u  mean_v  p95|flow|\n")
    for s in stats:
        f.write(f"{s[0]:55s} {s[1]:5.2f} {s[2]:7.2f} {s[3]:7.2f} {s[4]:8.2f}\n")
print(open(OUT + "stats.txt").read())

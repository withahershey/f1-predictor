import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from predict import nxt, event

cars = nxt[["driver", "team", "grid", "race_rank"]].copy()
cars["grid"] = cars["grid"].fillna(len(cars) + 1)
cars["start_slot"] = cars["grid"].rank(method="first")
cars["finish_slot"] = cars["race_rank"].rank(method="first")
cars = cars.sort_values("start_slot").reset_index(drop=True)
N = len(cars)
theta = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
r = 1 + 0.25 * np.cos(3*theta) + 0.1 * np.sin(5*theta)
tx = np.append(1.6 * r * np.cos(theta), 1.6 * r[0])
ty = np.append(r * np.sin(theta), 0.0)

seg = np.hypot(np.diff(tx), np.diff(ty))
dist = np.concatenate(([0], np.cumsum(seg)))
frac = dist / dist[-1]

def track_xy(progress):
    f = np.asarray(progress) % 1.0
    return np.interp(f, frac, tx), np.interp(f, frac, ty)

laps, gap, frames = 5, 0.012, 420
rng = np.random.default_rng(7)

start = -gap * (cars["start_slot"].values -1)
final = laps - gap * (cars["finish_slot"].values -1)
amp = rng.uniform(0.01, 0.025, N)
wave = rng.uniform(1, 4, N)
phase = rng.uniform(0, 2*np.pi, N)

s = np.clip(np.linspace(-0.08,1.08, frames), 0, 1)[:, None]
prog = (start + (final - start) * s+ amp * np.sin(np.pi * s) * np.sin(2 * np.pi * wave * s + phase))


teams = list(dict.fromkeys(cars["team"]))
cmap = plt.get_cmap("tab20")
colors = [cmap(teams.index(t) % 20) for t in cars["team"]]

fig, ax = plt.subplots(figsize=(12, 7))
fig.subplots_adjust(left=0.02, right=0.76)
ax.plot(tx, ty, color="gray", lw=14, alpha=0.3, solid_capstyle="round")
ax.plot(tx[0], ty[0], marker="|", ms=28, mew=3, color="black")
ax.set_aspect("equal"); ax.axis("off")

x0, y0 = track_xy(prog[0])
dots = ax.scatter(x0, y0, s=150, color=colors, edgecolor="black", lw=1.5, zorder=3)
labels = [ax.text(x0[i], y0[i], d, fontsize=7, zorder=4)
          for i, d in enumerate(cars["driver"])]
board = fig.text(0.79, 0.5, "", va="center", family="monospace", fontsize=10)

def update(i):
    x, y = track_xy(prog[i])
    dots.set_offsets(np.c_[x, y])
    for k, lab in enumerate(labels):
        lab.set_position((x[k] + 0.06, y[k] + 0.06))
    order = np.argsort(-prog[i])
    lines = [f"{pos:>2}. {cars['driver'][k]}" for pos, k in enumerate(order, 1)]
    board.set_text("\n".join(lines))
    lap = int(min(laps, np.floor(prog[i].max()) + 1))
    ax.set_title(f"{event}: predicted race   (lap {lap}/{laps})")
    return dots,

anim = FuncAnimation(fig, update, frames=frames, interval=40)

if __name__ == "__main__":
    plt.show()
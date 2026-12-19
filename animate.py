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
tx = np.append(1.6 * r * np.cos(theta), 1.6 * r[0]))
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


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
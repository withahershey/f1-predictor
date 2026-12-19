import pandas as pd
from data import real_grid
from features import build_features, quali_feats, race_feats
from model import fit

hist = pd.read_csv("results.csv")
quali_model = fit(build_features(hist), quali_feats, "quali_pos")
race_model = fit(build_features(hist), race_feats, "finish")

# year = int(hist.year.max())
# next_round = int(hist[hist.year==year][ "round"].max()) + 1
# event = "Austrialian Grand Prix"

year = 2027
next_round = 1
event = "Australian Grand Prix"

real_quali = False

prev = hist[hist.year == hist.year.max()]
last = prev[prev["round"] == prev["round"].max()]
future = last[["driver", "team"]].assign(year=year, round=next_round, event=event)

full = build_features(pd.concat([hist, future], ignore_index=True))
nxt = full[(full.year == year) & (full["round"] == next_round)].copy()

nxt["quali_pred"] = quali_model.predict(nxt[quali_feats])
nxt["quali_rank"] = nxt["quali_pred"].rank(method="first")

if real_quali:
    real = real_grid(year, next_round)
    nxt = nxt.drop(columns="grid").merge(real, on="driver", how="left")
else:
    nxt["grid"] = nxt["quali_rank"]


nxt["pred_finish"] = race_model.predict(nxt[race_feats])
nxt["race_rank"] = nxt["pred_finish"].rank(method="first")


if __name__ == "__main__":
    print(nxt.sort_values("race_rank")[["driver","team","quali_rank","race_rank"]])
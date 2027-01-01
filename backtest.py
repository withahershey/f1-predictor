import numpy as np
import pandas as pd
from scipy.stats import spearmanr

df  = pd.read_csv("results.csv")
df = df.dropna(subset=["finish"])
df["grid"] = df["grid"].fillna(20)
df = df.sort_values(["year", "round"]).reset_index(drop=True)   

def add_scores(history):
    field = history.groupby(["year", "round"])["finish"].transform("max")
    raw = field + 1 - history["finish"]
    shifted = raw - raw.min()
    return history.assign(score=shifted / shifted.mean())


def rate(history, decay=0.9, k=8):
    history = add_scores(history)
    out = {}

    for driver, g in history.groupby("driver"):
        n = len(g)
        w = decay ** np.arange(n)[::-1]
        wavg = np.average(g["score"], weights=w)
        out[driver] = (n*wavg+k*1.0)/(n+k)
    return pd.Series(out)

def track_effect(history, event, kt = 3 ):
    h = add_scores(history)
    season_avg = h.groupby(["driver", "year"])["score"].transform("mean")
    h["dev"] = h["score"] - season_avg
    visits = h[h["event"] == event]
    g = visits.groupby("driver")["dev"].agg(["sum", "count"])
    return g["sum"] / (g["count"] + kt)

def backtest(decay = 0.9, k=8, kt=3, test_year=None):
    test_year = test_year or df["year"].max()
    races = df[df["year"] == test_year][["year", "round"]].drop_duplicates()
    results = []

    for year,rnd in races.itertuples(index=False):
        past = df[(df["year"] < year) | ((df["year"] == year) & (df["round"] < rnd))]
        this = df[(df["year"] == year)& (df["round"] == rnd)].copy()
        if past.empty:
            continue

        r = rate(past, decay, k )
        this["rating"] = this["driver"].map(r).fillna(1.0)
        pos_rating = this["rating"].rank(ascending=False, method="first")

        te = track_effect(past, this["event"].iloc[0], kt)
        this["rating_t"] = this["rating"] + this["driver"].map(te).fillna(0.0)
        pos_rating_t = this["rating_t"].rank(ascending=False, method="first")
        
        pos_grid = this["grid"]

        last5 = past.groupby("driver").tail(5).groupby("driver")["finish"].mean()
        this["last5"] = this["driver"].map(last5).fillna(last5.mean())
        pos_last5 = this["last5"].rank(method="first")

        row = {"year": year, "round": rnd}
        for name, pos in [("rating", pos_rating), ("rating+track", pos_rating_t),("grid", pos_grid), ("last5", pos_last5)]:
            row[name+ "_sp"] = spearmanr(pos,this["finish"]).correlation
            row[name + "_mae"] = (pos-this["finish"]).abs().mean()
        results.append(row)

    return pd.DataFrame(results)


if __name__ == "__main__":
    res = backtest()
    print("races tested:", len(res))
    print("\nSpearman (higher = better):")
    print(res.filter(like="_sp").mean().round(3))
    print("\nAverage positions off (lower = better):")
    print(res.filter(like="_mae").mean().round(2))

    print(df.groupby("year")["round"].nunique().to_string())
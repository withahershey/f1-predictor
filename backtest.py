import numpy as np
import pandas as pd
from scipy.stats import spearmanr

df  = pd.read_csv("results.csv")
df = df.dropna(subset=["finish"])
df["grid"] = df["grid"].fillna(20)
df = df.sort_values(["year", "round"]).reset_index(drop=True)   

def rate(history, decay=0.9, k=8):
    field = history.groupby(["year", "round"])["finish"].transform("max")
    raw = field + 1 - history["finish"]
    shifted = raw - raw.min()
    history= history.assign(score=shifted/shifted.mean())

    out = {}
    for driver, g in history.groupby("driver"):
        n = len(g)
        w = decay ** np.arange(n)[::-1]
        wavg = np.average(g["score"], weights=w)
        out[driver] = (n*wavg+k*1.0)/(n+k)
    return pd.Series(out)

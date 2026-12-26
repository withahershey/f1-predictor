import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# lets us change improtance of the things that is being looked at
decay = 0.9
k = 8
#places them in order and re numbers them
df = pd.read_csv("results.csv")
df = df.dropna(subset=["finish"])
df = df.sort_values(["year", "round"]).reset_index(drop=True)

#looks at the number of cars and subtracts the lowest persson for thats races set
# so that the lowest finisher gets a score of 0 and then do mean to get a number of how ass they are
field = df.groupby(["year", "round"])["finish"].transform("max")
df["raw"] = field + 1 - df["finish"]
df["shifted"] = df["raw"] - df["raw"].min()
df["score"] = df["shifted"] / df["shifted"].mean()

#weighs teh races with the newer ones being more important
age = np.arange(5)[::-1]
print(age)
print(0.9 ** age)
# gives each driver a rating that is weighted by the races
rows = []
for driver, g in df.groupby("driver"):
    g = g.sort_values(["year", "round"])
    n = len(g)
    age = np.arange(n)[::-1]
    w = decay ** age
    wavg = np.average(g["score"], weights=w)
    rating = (n * wavg + k * 1.0) / (n+k)
    rows.append({"driver": driver, "races": n, "weighted_avg": wavg, "rating": rating})
ratings = pd.DataFrame(rows)

latest = df[df["year"] == df["year"].max()]
ratings = ratings[ratings["driver"].isin(latest["driver"].unique())].copy()
teams = latest.groupby("driver")["team"].last()
ratings["teams"] = ratings["driver"].map(teams)
ratings["rank"] = ratings["rating"].rank(ascending=False, method="first").astype(int)
ratings = ratings.sort_values("rank").reset_index(drop=True)
if __name__ == "__main__":
    print(ratings[["rank", "driver", "teams", "rating"]].round(3).to_string(index=False))


## to compare it to the wdc results
points = {1:25, 2:18, 3:15, 4:12, 5:10, 6:8, 7:6, 8:4, 9:2, 10:1}
season = df[df["year"] == df["year"].max()].copy()
season["points"] = season["finish"].map(points).fillna(0)
wdc = season.groupby("driver")["points"].sum()

check = ratings.set_index("driver").join(wdc.rename("points"))
check["wdc_rank"] = check["points"].rank(ascending=False, method="first").astype(int)
print(check[["rank", "wdc_rank", "rating", "points"]].sort_values("wdc_rank"))
print("agreement with WDC:", round(spearmanr(check["rank"], check["wdc_rank"]).correlation, 3))

print(df.groupby("year")["round"].nunique())
print(df[df["driver"] == "RUS"][["year", "round", "finish", "score"]].tail(12))
print(check.loc["RUS"])

#temp
print(df.groupby("year")["round"].nunique())
print(len(df))

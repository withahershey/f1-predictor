from backtest import backtest

print("decay-> mean Spearman (tuning on 2025)")
for decay in [0.6, 0.8, 0.9]:
    res = backtest(decay=decay, kt=1000, test_year=2026)
    print(decay, round(res["rating_sp"].mean(), 3))

print("\nkt-> mean Spearman, rating+track (1000 = track effect off)")
for kt in [3, 8, 15, 30, 1000]:
    res = backtest(kt=kt, test_year=2025)
    print(kt, round(res["rating+track_sp"].mean(), 3))


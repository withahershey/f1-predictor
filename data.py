import fastf1
import pandas as pd
import os



fastf1.Cache.enable_cache('cache') 

def weekend(year, round):
    q = fastf1.get_session(year, round, "Q")
    r = fastf1.get_session(year, round, "R")
    for s in (q, r):
        s.load(laps=False, telemetry=False, weather=False, messages=False)

    qr = q.results[["Abbreviation", "TeamName", "Position"]].rename(
            columns={"Abbreviation": "driver", "TeamName": "team", "Position": "quali_pos"})
       
    rr = r.results[["Abbreviation", "GridPosition", "Position", "Status"]].rename(
            columns={"Abbreviation": "driver", "GridPosition": "grid","Position": "finish", "Status": "status"})

    out = qr.merge(rr, on="driver", how="outer")
    out["grid"] = out["grid"].replace(0, 20)
    out["year"] = year
    out["round"] = round
    out["event"] = r.event["EventName"]
    return out

def real_grid(year, rnd):
    q = fastf1.get_session(year, rnd, "Q")
    q.load(laps=False, telemetry=False, weather=False, messages=False)
    out = q.results[["Abbreviation", "Position"]].rename(
        columns={"Abbreviation": "driver", "Position": "grid"})
    return out

if __name__ == "__main__":
    if os.path.exists("results.csv"):
        old = pd.read_csv("results.csv")
        done = set(zip(old["year"], old["round"]))
        rows = [old]
    else:
        done, rows = set(), []

    skipped = []
    for year in range(2018, pd.Timestamp.now().year + 1):
        sched = fastf1.get_event_schedule(year, include_testing=False)
        for _, ev in sched.iterrows():
            rnd = int(ev["RoundNumber"])
            if ev["EventDate"] > pd.Timestamp.now() or (year, rnd) in done:
                continue
            try:
                rows.append(weekend(year, rnd))
                pd.concat(rows).to_csv("results.csv", index=False)
                print("loaded", year, ev["EventName"])
            except Exception as e:
                if "RateLimit" in type(e).__name__:
                    raise SystemExit("Rate limit hit. Wait about an hour, then run data.py again. It continues where it stopped.")
                skipped.append((year, ev["EventName"]))
                print("skipped", year, ev["EventName"], "->", str(e)[:80])

    print("done.", len(skipped), "skipped")
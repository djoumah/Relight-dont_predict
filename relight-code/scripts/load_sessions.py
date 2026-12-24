"""Rebuild parking sessions from the Cambridge barrier files.
Usage: python3 -I load_sessions.py OUT.npz FILE [FILE ...]
Each exit row gives one session: arrival minute = exit minute - duration.
Minutes are counted from 2018-10-01 00:00 (local time, as published)."""
import sys, numpy as np, pandas as pd

out, files = sys.argv[1], sys.argv[2:]
T0 = pd.Timestamp("2018-10-01 00:00")
frames = []
for f in files:
    if f.lower().endswith(".xlsx"):
        df = pd.read_excel(f, engine="openpyxl")
    else:
        df = pd.read_csv(f)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    t = df["Time"]
    if not pd.api.types.is_datetime64_any_dtype(t):
        t = pd.to_datetime(t.astype(str).str.strip(), format="%d/%m/%Y %H:%M", errors="coerce")
    df["T"] = t
    print(f.split("/")[-1], "rows", len(df), "time range", t.min(), t.max(),
          "NaT", int(t.isna().sum()), "facilities", df["Facility"].unique()[:5], "carparks", df["Carpark"].unique()[:5])
    frames.append(df)
df = pd.concat(frames, ignore_index=True)
ent = df[df["Entries"] == 1]
ex = df[df["Exits"] == 1].copy()
print("entries", len(ent), "exits", len(ex))
exit_sec = (ex["T"] - T0).dt.total_seconds().astype(np.int64).to_numpy()
exit_min = exit_sec // 60
dur = pd.to_numeric(ex["Parking Duration"].astype(str).str.replace(",", "").str.strip()).astype(np.int64).to_numpy()
arr_min = exit_min - dur
year_end = int((pd.Timestamp("2019-10-01 00:00") - T0).total_seconds() // 60)
keep = (dur >= 1) & (arr_min >= 0) & (arr_min < year_end)
print("dropped: dur<1", int((dur < 1).sum()), "arrival outside year", int(((arr_min < 0) | (arr_min >= year_end)).sum()), "kept", int(keep.sum()))
ent_sec = (ent["T"] - T0).dt.total_seconds().astype(np.int64).to_numpy()
ent_min = ent_sec // 60
np.savez_compressed(out, arr=arr_min[keep], dep=exit_min[keep], dur=dur[keep], exit_sec=exit_sec[keep], ent_sec=ent_sec)
print("saved", out)

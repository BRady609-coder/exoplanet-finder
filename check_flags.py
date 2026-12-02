import pandas as pd

df = pd.read_csv("data/raw/koi.csv", comment="#")
labelled = df[df["koi_disposition"] != "CANDIDATE"]
share = (labelled["koi_disposition"] == "FALSE POSITIVE").mean()
print(f"Confirmed or false positive: {len(labelled):,}")
print(f"Always guessing false positive is right {share:.0%} of the time.")

if "koi_pdisposition" in df.columns:
    print("\nPipeline call vs final label:")
    print(pd.crosstab(df["koi_pdisposition"], df["koi_disposition"]))

flags = {
    "koi_fpflag_nt": "not transit-like",
    "koi_fpflag_ss": "stellar eclipse",
    "koi_fpflag_co": "centroid offset",
    "koi_fpflag_ec": "contamination",
}
for col, name in flags.items():
    print(f"\n{name} ({col})")
    print(pd.crosstab(df[col], df["koi_disposition"]))
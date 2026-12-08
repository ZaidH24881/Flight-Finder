"""
get_data.py — downloads the BTS and DOT data for Flight Finder automatically.

Run once from the VS Code terminal:
    pip install requests pandas
    python get_data.py

"""
import io, os, zipfile, time
import requests, pandas as pd

YEAR, MONTHS = 2022, range(4, 12)          # April - November 2022 data
AIRPORTS = {"ATL","BOS","CLT","DEN","DFW","DTW","EWR","IAD","JFK","LAX","LGA","MIA","OAK","ORD","PHL","SFO"}
KEEP = ["FlightDate","Reporting_Airline","Origin","Dest","CRSDepTime","ArrDelay","ArrDel15",
        "Cancelled","CancellationCode","CarrierDelay","WeatherDelay","NASDelay",
        "SecurityDelay","LateAircraftDelay"]
BTS_URL = "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip"
DOT_API = "https://data.transportation.gov/resource/tfrh-tu9e.csv"

os.makedirs("data/bts", exist_ok=True)


def fetch(url, **kw):
    """GET with a fallback: BTS's server sometimes has certificate problems."""
    try:
        r = requests.get(url, timeout=300, **kw)
    except requests.exceptions.SSLError:
        import urllib3; urllib3.disable_warnings()
        r = requests.get(url, timeout=300, verify=False, **kw)
    r.raise_for_status()
    return r


def shrink_bts_zip(raw_bytes):
    """Open a BTS monthly zip in memory, keep our columns + 16 airports only."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as z:
        csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))  
        with z.open(csv_name) as f:
            df = pd.read_csv(f, usecols=lambda c: c in KEEP, low_memory=False)
    return df[df["Origin"].isin(AIRPORTS) | df["Dest"].isin(AIRPORTS)]


#bts
for m in MONTHS:
    out = f"data/bts/bts_{YEAR}_{m:02d}.csv"
    if os.path.exists(out):
        print(f"BTS {YEAR}-{m:02d}: already have it, skipping"); continue
    print(f"BTS {YEAR}-{m:02d}: downloading…", end=" ", flush=True)
    t = time.time()
    raw = fetch(BTS_URL.format(y=YEAR, m=m)).content
    df = shrink_bts_zip(raw)
    df.to_csv(out, index=False)
    print(f"{len(raw)/1e6:.0f} MB zip -> {len(df):,} rows kept ({os.path.getsize(out)/1e6:.0f} MB)  [{time.time()-t:.0f}s]")

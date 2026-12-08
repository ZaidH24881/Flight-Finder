"""
Flight Finder - CS418
One script that:
  1. Loads the 30 GB Kaggle "Flight Prices" file with DuckDB and saves it as Parquet
  2. Keeps only flights to or from Chicago O'Hare (ORD) and cleans them
  3. Loads the BTS on-time data for our 16 airports
  4. Trains a baseline, Logistic Regression and a Decision Tree to predict delays
  5. Prints the numbers to copy into the final report

Before running:
  pip install duckdb pandas scikit-learn pyarrow
  - Kaggle: download itineraries.csv from https://www.kaggle.com/datasets/dilwong/flightprices
  - BTS: download the monthly "Reporting Carrier On-Time Performance" CSVs for
    April-November 2022 from https://www.transtats.bts.gov and put them in data/bts/
"""

import os
import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


# -------------------------------------------------------------------------------------------
# Settings: change these paths if your files are somewhere else srsly it will crash otherwise
# Zaid - fix: 11/25/26
# -------------------------------------------------------------------------------------------
KAGGLE_CSV = "itineraries.csv"          # the 30 GB Kaggle file
KAGGLE_PARQUET = "flights.parquet"      # made once by step 1
BTS_FILES = "data/bts/*.csv"            # BTS monthly files, April-November 2022
AIRPORTS = ('ATL', 'BOS', 'CLT', 'DEN', 'DFW', 'DTW', 'EWR', 'IAD',
            'JFK', 'LAX', 'LGA', 'MIA', 'OAK', 'ORD', 'PHL', 'SFO')


# ---------------------------------------------------------------
# Step 1: turn the 30 GB CSV into a Parquet file (only the first time)
# ---------------------------------------------------------------
def make_parquet():
    if os.path.exists(KAGGLE_PARQUET):
        print("Parquet file already exists, skipping step 1")
        return
    print("Step 1: converting the Kaggle CSV to Parquet (this can take a while)...")
    duckdb.sql(f"""
        COPY (SELECT * FROM read_csv_auto('{KAGGLE_CSV}'))
        TO '{KAGGLE_PARQUET}' (FORMAT PARQUET)
    """)


# ---------------------------------------------------------------
# Step 2: keep only ORD flights and clean them
# fixed the not connectinos issue - Turbayar
# ---------------------------------------------------------------
def load_and_clean_ord():
    print("Step 2: loading flights to or from ORD...")
    # Only the columns we use, so it fits in memory
    ord_df = duckdb.sql(f"""
        SELECT legId, searchDate, flightDate, startingAirport, destinationAirport,
               totalFare, isNonStop, segmentsAirlineName, segmentsDepartureTimeRaw
        FROM '{KAGGLE_PARQUET}'
        WHERE startingAirport = 'ORD' OR destinationAirport = 'ORD'
    """).df()
    rows_before = len(ord_df)

    df = ord_df.drop_duplicates()                              # remove duplicate rows
    df = df[df["totalFare"].notna() & (df["totalFare"] > 0)]  # remove missing/invalid fares

    # New columns for analysis
    df["searchDate"]  = pd.to_datetime(df["searchDate"])
    df["flightDate"]  = pd.to_datetime(df["flightDate"])
    df["days_before"] = (df["flightDate"] - df["searchDate"]).dt.days
    df["day_of_week"] = df["flightDate"].dt.day_name()

    # Flights with stops store every leg in one column, split by "||": keep the first leg
    df["airline"]  = df["segmentsAirlineName"].str.split("||", regex=False).str[0]
    first_dep      = df["segmentsDepartureTimeRaw"].str.split("||", regex=False).str[0]
    df["dep_hour"] = pd.to_datetime(first_dep.str[:19]).dt.hour

    df.to_parquet("ord_flights_clean.parquet", index=False)   # the cleaned data
    print(f"  ORD rows before cleaning: {rows_before:,}  after: {len(df):,}")
    return df


# ---------------------------------------------------------------
# Step 3: load the BTS delay data for our 16 airports
# get the code base for this into a pdf for the presenation - Turbayar
# ---------------------------------------------------------------
def load_bts():
    print("Step 3: loading BTS on-time data...")
    bts = duckdb.sql(f"""
        SELECT Reporting_Airline                     AS airline,
               Origin                                AS origin,
               Dest                                  AS dest,
               (CAST(CRSDepTime AS INT) // 100) % 24 AS dep_hour,
               Month                                 AS month,
               DayOfWeek                             AS day_of_week,
               ArrDelay                              AS arr_delay_minutes,
               CAST(ArrDel15 AS INT)                 AS delayed,
               Cancelled                             AS cancelled,
               Diverted                              AS diverted
        FROM read_csv_auto('{BTS_FILES}', union_by_name = true)
        WHERE Origin IN {AIRPORTS} OR Dest IN {AIRPORTS}
    """).df()
    bts.to_parquet("bts_clean.parquet", index=False)
    print(f"  BTS flights loaded: {len(bts):,}")
    return bts


# ---------------------------------------------------------------
# Step 4: predict whether a flight is delayed (15+ minutes late)
# Khaliq - fix the bug where its causing the crash!!!
# ---------------------------------------------------------------
def run_models(bts):
    print("Step 4: training models...")
    # Departing flights from our airports; canceled/diverted flights have no arrival time
    df = bts[bts["origin"].isin(AIRPORTS)
             & (bts["cancelled"] == 0) & (bts["diverted"] == 0)
             & bts["delayed"].notna()]
    df = df.sample(n=min(300_000, len(df)), random_state=42)   # 300,000 flights so it trains fast

    features = ["airline", "origin", "dep_hour", "month", "day_of_week"]
    X = df[features].astype(str)          # treat every feature as a category
    y = df["delayed"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    encode = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), features)])

    models = {
        "Baseline (always 'not delayed')": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=50,
                                                class_weight="balanced", random_state=42),
    }

    results = []
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("encode", encode), ("model", model)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC AUC": roc_auc_score(y_test, prob),
        })
    results = pd.DataFrame(results).set_index("Model").round(3)

    # Which values make a delay more or less likely? (Logistic Regression coefficients)
    lr = fitted["Logistic Regression"]
    names = lr.named_steps["encode"].get_feature_names_out()
    coefs = pd.Series(lr.named_steps["model"].coef_[0], index=names)
    coefs.index = coefs.index.str.replace("cat__", "")
    coefs = coefs.sort_values()

    return y.mean(), results, coefs


# ---------------------------------------------------------------
# Run everything and print what goes into the report
# Syed- it works now but doesnt run on my machine so try it with someone else
# ---------------------------------------------------------------
if __name__ == "__main__":
    make_parquet()
    load_and_clean_ord()
    bts = load_bts()
    share_delayed, results, coefs = run_models(bts)

    print("\n================ COPY THESE INTO THE REPORT ================")
    print(f"Share of sampled flights delayed: {share_delayed:.1%}")
    print("\nTable 1 (model results on test data):")
    print(results.to_string())
    print(f"\nLogistic Regression recall: {results.loc['Logistic Regression', 'Recall']:.0%}")
    print(f"Decision Tree recall:       {results.loc['Decision Tree', 'Recall']:.0%}")
    print("\nStrongest delay signals (higher chance of delay):")
    print(coefs.tail(5)[::-1].round(2).to_string())
    print("\nStrongest on-time signals (lower chance of delay):")
    print(coefs.head(5).round(2).to_string())

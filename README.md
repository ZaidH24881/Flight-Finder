# Flight Finder – CS418 Final Project

Analysis of U.S. flight delays, cancellations and ticket prices (April–November 2022, 16 major airports).

**Team:** Turbayar Zorig, Syed Hassaan Adnan, Zaid Haidry, Jehanzaib Khaliq

## Data (too large to include; original sources)
- Kaggle "Flight Prices" (Expedia, ~30 GB): ticket fares. Download `itineraries.csv` manually.
- BTS Reporting Carrier On-Time Performance: delays and cancellations.
- DOT Domestic Airline Consumer Airfare Report: average fares between airports.

## Files
- `get_data.py`: downloads and filters the BTS monthly files into `data/bts/`.
- `main.py`: full pipeline. Cleans the Kaggle data (ORD flights), loads BTS, trains the baseline, Logistic Regression and Decision Tree (Turbayar).
- `flight_finder_visuals.ipynb`: price and delay visualizations (Zaid).
- `CS418_Flight_Finder_Progress_Report.ipynb`: progress report notebook (team).
- `CS418_Flight_Finder_Jehanzaib (3).ipynb`: the progress report plus final additions: cancellation charts, most delayed routes and the Random Forest (Jehanzaib).

## How to run
1. `pip install duckdb pandas scikit-learn pyarrow matplotlib requests`
2. `python get_data.py`
3. Download the Kaggle file and run `python main.py`, or open the notebooks in Colab and run all cells.

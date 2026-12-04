# build_fno_universe.py

import pandas as pd

df = pd.read_csv(
    "screener_stocks(3).csv"
)

universe = {}

for _, row in df.iterrows():

    sector = row["Sector"].strip()

    ticker = (
        row["Instrument"].strip()
        + ".NS"
    )

    if sector not in universe:

        universe[sector] = []

    universe[sector].append(
        ticker
    )

with open(
    "universes/all_fno.py",
    "w"
) as f:

    f.write(
        "FNO_SECTORS = "
        + repr(universe)
    )
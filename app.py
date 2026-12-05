import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

import statsmodels.api as sm

from itertools import combinations

from statsmodels.tsa.stattools import (
    adfuller,
    coint
)

from universes.fno50 import FNO50
from universes.fno100 import FNO100
from universes.all_fno import FNO_SECTORS

st.set_page_config(
    page_title="Pair Trade Screener",
    layout="wide"
)

st.title(
    "Statistical Arbitrage Pair Screener"
)

# -------------------------------------------------------
# USER INPUT
# -------------------------------------------------------

universe_choice = st.sidebar.selectbox(
    "F&O Universe",
    [
        "FNO50",
        "FNO100",
        "FNO_SECTORS"
    ]
)

lookback = st.sidebar.slider(
    "Lookback Days",
    100,
    300,
    200
)

max_display = st.sidebar.slider(
    "Display Top Pairs",
    10,
    100,
    30
)

sector_choice = st.sidebar.selectbox(

    "Sector",

    ["ALL"]

    +

    sorted(
        list(
            FNO_SECTORS.keys()
        )
    )

)

run_scan = st.sidebar.button(
    "Run Scan"
)

# -------------------------------------------------------
# UNIVERSE
# -------------------------------------------------------

if universe_choice == "FNO50":
    universe = FNO50

elif universe_choice == "FNO100":
    universe = FNO100

else:
    universe = FNO_SECTORS

if sector_choice != "ALL":

    selected_universe = {

        sector_choice:
            FNO_SECTORS[
                sector_choice
            ]
    }

else:

    selected_universe = (
        FNO_SECTORS
    )

# -------------------------------------------------------
# DOWNLOAD
# -------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_stock(symbol):

    try:

        df = yf.download(
            symbol,
            period="300d",
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if len(df) < lookback:
            return None

        close = df["Close"]

        if isinstance(
            close,
            pd.DataFrame
        ):
            close = close.iloc[:, 0]

        close = (
            close
            .astype(float)
            .tail(lookback)
        )

        return close

    except:
        return None

# -------------------------------------------------------
# REGRESSION
# -------------------------------------------------------

def regression(x, y):

    X = sm.add_constant(x)

    model = sm.OLS(
        y,
        X
    ).fit()

    residuals = pd.Series(
        model.resid
    )

    stderr = residuals.std()

    stderr_intercept = (
        model.bse.iloc[0]
    )

    error_ratio = (
        stderr_intercept /
        stderr
    )

    return {

        "intercept":
            model.params.iloc[0],

        "slope":
            model.params.iloc[1],

        "residuals":
            residuals,

        "error_ratio":
            error_ratio
    }

# -------------------------------------------------------
# HALF LIFE
# -------------------------------------------------------

def half_life(spread):

    lag = spread.shift(1)

    delta = spread - lag

    df = pd.concat(
        [lag, delta],
        axis=1
    ).dropna()

    X = sm.add_constant(
        df.iloc[:,0]
    )

    model = sm.OLS(
        df.iloc[:,1],
        X
    ).fit()

    beta = (
        model.params.iloc[1]
    )

    if beta >= 0:
        return np.inf

    return (
        np.log(2)
        /
        (-beta)
    )

# -------------------------------------------------------
# MAIN SCAN
# -------------------------------------------------------

if run_scan:

    data = {}

    progress = st.progress(0)

    total_stocks = sum(
        len(stocks)
        for stocks in selected_universe.values()
    )

    counter = 0

    for sector, stocks in selected_universe.items():

        for stock in stocks:
        
            close = load_stock(stock)

            if close is not None:

                data[stock] = close

            counter += 1

            progress.progress(
                counter
                /
                total_stocks
            )

    st.success(
        f"Downloaded {len(data)} stocks"
    )

    pairs = []

    for sector, stocks in selected_universe.items():

        valid_stocks = [

            s

            for s in stocks

            if s in data

        ]

        sector_pairs = list(

            combinations(
                valid_stocks,
                2
            )

        )

        for s1, s2 in sector_pairs:

            pairs.append(

                (
                    sector,
                    s1,
                    s2
                )

            )

    results = []

    pair_progress = st.progress(0)

    for idx, (sector, s1, s2) in enumerate(pairs):

        try:

            df = pd.concat(
                [
                    data[s1],
                    data[s2]
                ],
                axis=1
            )

            df.columns = [
                "A",
                "B"
            ]

            df = (
                df
                .dropna()
            )

            if len(df) < 150:
                continue

            corr = (
                df["A"]
                .corr(df["B"])
            )

            # First filter

            if corr < 0.85:
                continue

            result_a = regression(
                df["A"],
                df["B"]
            )

            result_b = regression(
                df["B"],
                df["A"]
            )

            if (
                result_a["error_ratio"]
                <
                result_b["error_ratio"]
            ):

                final = result_a

                X = df["A"]

                Y = df["B"]

                x_name = s1

                y_name = s2

            else:

                final = result_b

                X = df["B"]

                Y = df["A"]

                x_name = s2

                y_name = s1

            residuals = (
                final["residuals"]
            )

            adf_stat, adf_p, *_ = (
                adfuller(
                    residuals
                )
            )

            if adf_p >= 0.05:
                continue

            coint_stat, coint_p, _ = (
                coint(
                    X,
                    Y
                )
            )

            if coint_p >= 0.05:
                continue

            hl = half_life(
                residuals
            )

            current_z = (

                residuals.iloc[-1]

                -

                residuals.mean()

            ) / residuals.std()

            if abs(current_z) < 2.25:
                continue

            if current_z > 2.25:

                signal = (
                    f"SHORT {y_name} "
                    f"/ LONG {x_name}"
                )

            else:

                signal = (
                    f"LONG {y_name} "
                    f"/ SHORT {x_name}"
                )

            results.append({

                "sector":
                    sector,
                
                "Stock X":
                    x_name,

                "Stock Y":
                    y_name,

                "Correlation":
                    round(corr,4),

                "ADF P":
                    round(adf_p,6),

                "Cointegration P":
                    round(coint_p,6),

                "Half Life":
                    round(hl,2),

                "Z Score":
                    round(current_z,2),

                "Signal":
                    signal
            })

        except:
            continue

        pair_progress.progress(
            (idx + 1)
            /
            len(pairs)
        )

    results_df = pd.DataFrame(
        results
    )

    if len(results_df) == 0:

        st.warning(
            "No trade opportunities found."
        )

    else:

        results_df = (

            results_df

            .sort_values(
                by="Z Score",
                key=np.abs,
                ascending=False
            )

            .head(max_display)

        )

        st.subheader(
            "Pair Trade Opportunities"
        )

        st.dataframe(
            results_df,
            use_container_width=True
        )

        csv = (
            results_df
            .to_csv(
                index=False
            )
        )

        st.download_button(
            "Download Results",
            csv,
            "pair_trades.csv",
            "text/csv"
        )

        st.metric(
            "Pairs Found",
            len(results_df)
        )
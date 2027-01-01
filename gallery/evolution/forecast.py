"""Practical example of forecast_chart."""

import numpy as np
import pandas as pd
import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Forecast",
    "Where a series is heading: actual values, the forecast and its confidence intervals",
)
show_params(gph.forecast_chart)

# z values of the intervals of a normal distribution
Z = {"80%": 1.2816, "95%": 1.96}


def co2_forecast(train_end: str, horizon: int) -> pd.DataFrame:
    """
    Monthly CO2 at Mauna Loa and its forecast: quadratic trend + monthly seasonality fitted up to
    `train_end` and projected `horizon` months. The intervals grow with the square root of the
    horizon (deviation of the residuals). Columns: date, actual (empty after train_end), forecast,
    lower/upper_80, lower/upper_95 and observed (what really happened over the horizon, for the
    backtest).
    """
    co2 = data.co2_concentration()[["Date", "CO2"]].rename(columns={"Date": "date"})
    co2["date"] = pd.to_datetime(co2["date"])
    co2 = co2.set_index("date").resample("MS").mean().interpolate().reset_index()
    train = co2[(co2["date"] >= "2008-01-01") & (co2["date"] <= train_end)]
    t = (train["date"] - train["date"].iloc[0]).dt.days / 365.25
    trend = np.polyfit(t, train["CO2"], 2)
    season = (train["CO2"] - np.polyval(trend, t)).groupby(train["date"].dt.month).mean()
    fitted = np.polyval(trend, t) + train["date"].dt.month.map(season)
    sigma = (train["CO2"] - fitted).std()

    future = pd.date_range(pd.Timestamp(train_end) + pd.offsets.MonthBegin(), periods=horizon,
                           freq="MS")
    tf = (future - train["date"].iloc[0]).days / 365.25
    point = np.polyval(trend, tf) + future.month.map(season).to_numpy()
    spread = sigma * np.sqrt(np.arange(1, horizon + 1))
    fc = pd.DataFrame({"date": future, "forecast": point})
    for name, z in Z.items():
        fc[f"lower_{name[:2]}"] = point - z * spread
        fc[f"upper_{name[:2]}"] = point + z * spread
    history = train[train["date"] >= "2014-01-01"].rename(columns={"CO2": "actual"})
    out = pd.concat([history, fc], ignore_index=True)
    return out.merge(co2.rename(columns={"CO2": "observed"}), on="date", how="left")


@st.cache_data
def load_co2() -> pd.DataFrame:
    # Forecast of 2018-2020 with the observations up to 2017
    return co2_forecast("2017-12-01", 36)


@st.cache_data
def load_backtest() -> pd.DataFrame:
    # Backtest: forecast of 2018-2020 against what happened (observed); the observed column only
    # over the horizon, to compare it with the forecast
    df = co2_forecast("2017-12-01", 28)
    df["observed"] = df["observed"].where(df["actual"].isna())
    return df


@st.cache_data
def load_stock() -> pd.DataFrame:
    # Monthly price of AAPL up to 2008 and one year of forecast as a random walk with drift (in
    # logarithms): the 95% interval widens with the square root of the horizon
    s = data.stocks()
    s = s[(s["symbol"] == "AAPL") & (s["date"] >= "2005-01-01") & (s["date"] < "2009-01-01")]
    s = s[["date", "price"]].rename(columns={"price": "actual"})
    returns = np.log(s["actual"]).diff().dropna()
    h = np.arange(1, 13)
    last = np.log(s["actual"].iloc[-1])
    future = pd.date_range(s["date"].iloc[-1] + pd.offsets.MonthBegin(), periods=12,
                           freq="MS")
    center = last + returns.mean() * h
    spread = Z["95%"] * returns.std() * np.sqrt(h)
    fc = pd.DataFrame({"date": future, "forecast": np.exp(center),
                       "lower": np.exp(center - spread), "upper": np.exp(center + spread)})
    return pd.concat([s, fc], ignore_index=True)


@st.cache_data
def load_seattle() -> pd.DataFrame:
    # Average maximum of each month in Seattle: actual for 2012-2014, and 2015 forecast as the
    # average of that month in the previous years (± its deviation); last_year = the same month one
    # year before
    w = data.seattle_weather()
    w["date"] = pd.to_datetime(w["date"])
    m = w.groupby(w["date"].dt.to_period("M").dt.to_timestamp())["temp_max"].mean()
    m = m.rename_axis("month").reset_index(name="actual")
    past = m[m["month"].dt.year < 2015]
    by_month = past.groupby(past["month"].dt.month)["actual"].agg(["mean", "std"])
    future = m.loc[m["month"].dt.year == 2015, ["month"]]
    stats = by_month.loc[future["month"].dt.month].to_numpy()
    future = future.assign(forecast=stats[:, 0], lower=stats[:, 0] - Z["80%"] * stats[:, 1],
                           upper=stats[:, 0] + Z["80%"] * stats[:, 1])
    out = pd.concat([past, future], ignore_index=True)
    out["last_year"] = out["month"].map(m.set_index("month")["actual"].shift(12))
    return out


co2 = load_co2()
backtest = load_backtest()
aapl = load_stock()
seattle = load_seattle()
two_levels = {"95%": ("lower_95", "upper_95"), "80%": ("lower_80", "upper_80")}

st.subheader("Basic")
st.caption(
    "Monthly CO2 at Mauna Loa and a 3-year forecast with its 80% and 95% intervals: the "
    "nested bands make the center darker. Hover a month to read every value."
)
with show_code():
    st.altair_chart(
        gph.forecast_chart(
            co2, x="date", actual="actual", forecast="forecast", intervals=two_levels,
            value_format=",.1f", date_format="%b %Y", auto_scale_y=True,
            y_title="CO2 (ppm)",
        )
    )

st.subheader("Interval lines")
st.caption(
    "The interval as two thin lines instead of a band, and a dashed forecast: a random "
    "walk with drift for AAPL's monthly price, whose 95% interval widens fast."
)
with show_code():
    st.altair_chart(
        gph.forecast_chart(
            aapl, x="date", actual="actual", forecast="forecast",
            intervals={"95%": ("lower", "upper")}, interval_style="lines",
            forecast_dash="dashed", value_format="$,.2f", axis_format="$,.0f",
            date_format="%b %Y",
        )
    )

st.subheader("Backtest")
st.caption(
    "How good was the forecast? The values observed after the cutoff as a comparison "
    "line, named with compare_label."
)
with show_code():
    st.altair_chart(
        gph.forecast_chart(
            backtest, x="date", actual="actual", forecast="forecast",
            intervals=two_levels, compare="observed", compare_label="Observed",
            compare_dash="dotted", split_label="Cutoff", value_format=",.1f",
            date_format="%b %Y", auto_scale_y=True, y_title="CO2 (ppm)",
        )
    )

st.subheader("Last year, labels and a reference line")
st.caption(
    "Seattle's monthly max temperature: last year as a dashed line for context, custom "
    "line names and colors, and a fixed reference line."
)
with show_code():
    st.altair_chart(
        gph.forecast_chart(
            seattle, x="month", actual="actual", forecast="forecast",
            compare="last_year", actual_label="Observed", forecast_label="Expected",
            palette={"Observed": "#4C566A", "Expected": "#D1603D", "Last year": "#A3A9B5"},
            interpolate="monotone", value_format=".1f", date_format="%b %Y",
            ref_lines=[gph.RefLine(25, label="25 °C", dash="dotted")],
            y_title="Max temperature (°C)",
        )
    )

st.subheader("Bands and notes")
st.caption(
    "A band over the summer of the forecast and a note on the warmest month so far, in the color "
    "of their line (`series`)."
)
with show_code():
    st.altair_chart(
        gph.forecast_chart(
            seattle, x="month", actual="actual", forecast="forecast", value_format=".1f",
            date_format="%b %Y", y_title="Max temperature (°C)",
            ref_bands=[
                gph.RefBand("2015-06-01", "2015-08-01", axis="x", label="Next summer",
                            series="Forecast"),
            ],
            notes=[gph.Note("Warmest month", x="2014-07-01", y=26.9, series="Actual")],
        )
    )

st.subheader("Zoom and pan")
st.caption("Scroll to zoom and drag to pan the date axis; double click resets.")
with show_code():
    st.altair_chart(
        gph.forecast_chart(
            co2, x="date", actual="actual", forecast="forecast", intervals=two_levels,
            value_format=",.1f", date_format="%b %Y", auto_scale_y=True, zoom=True,
            pan=True,
        )
    )

st.subheader("Selection")
st.caption(
    "Click near a month to select it; click it again to clear it. Dates come back as ISO "
    "text: pd.to_datetime turns them into datetimes to filter the data."
)
with show_code():
    event = st.altair_chart(
        gph.forecast_chart(
            co2, x="date", actual="actual", forecast="forecast", intervals=two_levels,
            value_format=",.1f", date_format="%b %Y", auto_scale_y=True,
            selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        dates = pd.to_datetime([point["date"] for point in event.selection["sel"]])
        st.dataframe(co2[co2["date"].isin(dates)], hide_index=True)

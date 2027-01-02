"""Practical example of prediction_error_chart."""

import numpy as np
import pandas as pd
import streamlit as st
from altair.datasets import data
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Prediction error",
    "Where a regression misses: predicted against actual values, or its residuals",
)
show_params(gph.prediction_error_chart)


@st.cache_data
def load_predictions() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    # Fuel economy (miles per gallon) of each car from its horsepower and its weight.
    # Cross-validated predictions (each car is predicted by a model that hasn't seen it)
    cars = data.cars().dropna(subset=["Miles_per_Gallon", "Horsepower", "Weight_in_lbs"])
    cars = cars.reset_index(drop=True)
    features = cars[["Horsepower", "Weight_in_lbs"]]
    target = cars["Miles_per_Gallon"]
    models = {
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                               random_state=0),
    }
    predictions = {
        name: cross_val_predict(model, features, target, cv=5)
        for name, model in models.items()
    }
    return cars, predictions


cars, predictions = load_predictions()
mpg = cars["Miles_per_Gallon"]
linear = predictions["Linear regression"]

st.subheader("Basic")
st.caption(
    "Miles per gallon of each car predicted by a linear regression from its horsepower "
    "and weight. The dashed diagonal is a perfect prediction: cars above it do better "
    "than predicted, cars below it worse. R² and RMSE are in the legend."
)
with show_code():
    st.altair_chart(gph.prediction_error_chart(mpg, linear, sample_names=cars["Name"]))

st.subheader("Residuals")
st.caption(
    "The same model with the error (actual - predicted) on the y axis. The curve in "
    "the cloud is a pattern the linear model misses: it overestimates the middle and "
    "underestimates both ends."
)
with show_code():
    st.altair_chart(
        gph.prediction_error_chart(mpg, linear, kind="residuals", sample_names=cars["Name"])
    )

st.subheader("Reference lines, bands and notes")
st.caption(
    "A band over the error you accept, a line at the average prediction and a note on the largest "
    "miss. Bands and lines also go on the predicted values, with `axis=\"x\"`."
)
with show_code():
    st.altair_chart(
        gph.prediction_error_chart(
            mpg, linear, kind="residuals", sample_names=cars["Name"],
            ref_lines=[gph.RefLine("mean", axis="x", label="Average car")],
            ref_bands=[gph.RefBand(-5, 5, label="Within 5 mpg")],
            notes=[gph.Note("Mazda GLC", x=28.07, y=18.53, position="right")],
        )
    )

st.subheader("Compare models")
st.caption(
    "A dict with the predictions of each model draws one color per model, with its "
    "metrics in the legend (click it to highlight a model)."
)
with show_code():
    st.altair_chart(
        gph.prediction_error_chart(
            mpg, predictions, kind="residuals", metrics=["r2", "mae", "rmse"],
        )
    )

st.subheader("Selection")
st.caption("Click a car to see its row (click it again to clear it).")
with show_code():
    event = st.altair_chart(
        gph.prediction_error_chart(mpg, linear, sample_names=cars["Name"],
                                   selection_name="sel"),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)

picked = [row["index"] for row in event.selection["sel"]]
if picked:
    st.dataframe(cars.loc[picked], hide_index=True)

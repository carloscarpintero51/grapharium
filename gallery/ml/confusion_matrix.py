"""Practical example of confusion_matrix_chart."""

import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_digits, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import GaussianNB

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Confusion matrix",
    "How a classifier performs: the actual class of each sample against the predicted one",
)
show_params(gph.confusion_matrix_chart)


@st.cache_data
def load_iris_predictions() -> pd.DataFrame:
    # Iris (3 species, 50 flowers each) classified with a logistic regression that only sees the
    # length and width of the sepal: it confuses versicolor and virginica. Cross-validated
    # predictions (each flower is predicted by a model that hasn't seen it)
    iris = load_iris(as_frame=True)
    features = iris.frame[["sepal length (cm)", "sepal width (cm)"]]
    predicted = cross_val_predict(LogisticRegression(max_iter=1000), features,
                                  iris.target, cv=5)
    names = iris.target_names
    return features.assign(actual=names[iris.target], predicted=names[predicted])


@st.cache_data
def load_cancer_predictions() -> tuple[pd.Series, pd.Series]:
    # Breast tumors (212 malignant, 357 benign) classified with Naive Bayes.
    # Classes 0 = malignant, 1 = benign
    cancer = load_breast_cancer()
    predicted = cross_val_predict(GaussianNB(), cancer.data, cancer.target, cv=5)
    return pd.Series(cancer.target), pd.Series(predicted)


@st.cache_data
def load_digits_predictions() -> tuple[pd.Series, pd.Series]:
    # Handwritten digits (0-9, 8x8 pixels) classified with Naive Bayes (~81%)
    digits = load_digits()
    predicted = cross_val_predict(GaussianNB(), digits.data, digits.target, cv=5)
    return pd.Series(digits.target), pd.Series(predicted)


iris = load_iris_predictions()
cancer_true, cancer_pred = load_cancer_predictions()
digits_true, digits_pred = load_digits_predictions()

st.subheader("Basic")
st.caption(
    "Iris species predicted from the sepal only. The diagonal holds the hits; "
    "versicolor and virginica are often mistaken for each other. Hover a cell for the "
    "share of its actual and predicted class."
)
with show_code():
    st.altair_chart(
        gph.confusion_matrix_chart(iris["actual"], iris["predicted"], height=360)
    )

st.subheader("Normalized by actual class")
st.caption(
    "Breast tumors: there are fewer malignant cases than benign ones, so the counts "
    "hide how each class does. With normalize=\"true\" every row adds up to 100% and "
    "the diagonal is the recall of each class. The classes are 0 and 1, so "
    "display_labels names them and labels sets the order."
)
with show_code():
    st.altair_chart(
        gph.confusion_matrix_chart(
            cancer_true, cancer_pred, labels=[0, 1],
            display_labels=["Malignant", "Benign"], normalize="true", height=300,
        )
    )

st.subheader("Many classes")
st.caption(
    "Handwritten digits 0-9: a multiclass model with 10 classes. The off-diagonal "
    "cells show which digits get confused (e.g. many 2s predicted as 8). Here with the Vega "
    "scheme \"blues\" instead of the theme palette."
)
with show_code():
    st.altair_chart(
        gph.confusion_matrix_chart(
            digits_true, digits_pred, palette="blues", cell_padding=0.03, height=480,
        )
    )

st.subheader("Selection")
st.caption(
    "Click a cell (shift+click for several) to list the samples behind it, e.g. the "
    "virginica flowers predicted as versicolor."
)
with show_code():
    event = st.altair_chart(
        gph.confusion_matrix_chart(
            iris["actual"], iris["predicted"], selection_name="sel", height=360,
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        cells = pd.DataFrame(event.selection["sel"])
        st.dataframe(iris.merge(cells, on=["actual", "predicted"]), hide_index=True)

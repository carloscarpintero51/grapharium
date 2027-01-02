"""Practical example of feature_importance_chart."""

import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Feature importance",
    "Which input features a model relies on the most, straight from the model",
)
show_params(gph.feature_importance_chart)


@st.cache_resource
def train_cancer_models() -> tuple[RandomForestClassifier, Pipeline, pd.DataFrame, pd.Series]:
    # Breast tumors (malignant / benign, 30 measurements). A random forest and a logistic
    # regression with standardized variables (so its coefficients are comparable), trained on 70%
    # of the tumors; the other 30% is left for the permutation
    cancer = load_breast_cancer(as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        cancer.data, cancer.target, test_size=0.3, random_state=0, stratify=cancer.target,
    )
    forest = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_train, y_train)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    logistic.fit(X_train, y_train)
    return forest, logistic, X_test, y_test


@st.cache_resource
def permutation(_forest: RandomForestClassifier, X: pd.DataFrame, y: pd.Series):
    # How much the accuracy of the forest on the test tumors drops when shuffling each variable (10
    # times each)
    return permutation_importance(_forest, X, y, n_repeats=10, random_state=0)


@st.cache_resource
def train_wine_model() -> Pipeline:
    # Wines from three cultivars (13 chemical measurements): multiclass logistic regression, with
    # one row of coefficients per cultivar
    wine = load_wine(as_frame=True)
    y = wine.target.map(dict(enumerate(["Cultivar A", "Cultivar B", "Cultivar C"])))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(wine.data, y)


forest, logistic, X_test, y_test = train_cancer_models()
perm = permutation(forest, X_test, y_test)
wine_model = train_wine_model()

st.subheader("Basic")
st.caption(
    "A random forest that tells malignant from benign breast tumors: the fitted model "
    "goes in as is, and the 15 most important of its 30 features come out sorted."
)
with show_code():
    st.altair_chart(gph.feature_importance_chart(forest))

st.subheader("Permutation importance")
st.caption(
    "How much the forest's accuracy on unseen tumors drops when each feature is "
    "shuffled, ± one standard deviation over 10 shuffles. It tells a different story "
    "than the basic chart: features that carry the same information share the credit."
)
with show_code():
    st.altair_chart(
        gph.feature_importance_chart(
            perm, X_test.columns, top_n=10, value_format=".3f",
        )
    )

st.subheader("Coefficients")
st.caption(
    "A logistic regression on standardized features (a Pipeline: the names come from "
    "the scaler). The sign says which way each feature pushes: toward benign (+) or "
    "malignant (−). All 30 features, sorted by size: most of the strongest ones point "
    "to malignant."
)
with show_code():
    st.altair_chart(
        gph.feature_importance_chart(
            logistic, top_n=None, style="lollipop", show_labels=True,
            value_format="+.2f", show_value_axis=False, height=700,
        )
    )

st.subheader("Share of the total")
st.caption(
    "The forest's importances as a share of the total, with the rest of the features "
    "grouped in one row: the top 8 carry most of the weight."
)
with show_code():
    st.altair_chart(
        gph.feature_importance_chart(
            forest, top_n=8, others=True, normalize=True, show_labels=True,
            show_value_axis=False, height=320,
        )
    )

st.subheader("Reference lines, bands and notes")
st.caption(
    "The average is that of the 30 features, not only of the 10 shown: nine are above it. "
    "Bands (`axis=\"x\"`) and notes go on a feature by its name."
)
with show_code():
    st.altair_chart(
        gph.feature_importance_chart(
            forest, top_n=10,
            ref_lines=[gph.RefLine("mean", label="Average")],
            ref_bands=[gph.RefBand("worst radius", "mean concave points", axis="x",
                                   label="60% of the total")],
            notes=[gph.Note("Only mean in the top 5", x="mean concave points", y=0.098)],
        )
    )

st.subheader("Multiclass")
st.caption(
    "Wines from three cultivars: one row of coefficients per cultivar. `class_label` "
    "picks one; without it, the chart shows the mean |coefficient| over all three."
)
with show_code():
    st.altair_chart(gph.feature_importance_chart(wine_model, height=360))
with show_code():
    st.altair_chart(
        gph.feature_importance_chart(wine_model, class_label="Cultivar A", height=360)
    )

st.subheader("Selection")
st.caption("Click a feature to select it, e.g. to see its distribution by class.")
with show_code():
    event = st.altair_chart(
        gph.feature_importance_chart(forest, top_n=10, selection_name="sel"),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        feature = event.selection["sel"][0]["feature"]
        by_class = X_test.groupby(y_test.map({0: "malignant", 1: "benign"}))[feature]
        st.dataframe(by_class.describe().round(2))

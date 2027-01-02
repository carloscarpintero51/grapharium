"""Practical example of roc_curve_chart."""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "ROC curve",
    "How well a classifier separates two classes at every threshold, and its AUC",
)
show_params(gph.roc_curve_chart)


@st.cache_data
def load_cancer_scores() -> tuple[pd.Series, dict[str, np.ndarray]]:
    # Breast tumors (0 = malignant, 1 = benign) with only two variables (texture and smoothness),
    # so the models aren't perfect. Cross-validated predict_proba (each tumor is scored by a model
    # that hasn't seen it): two columns per model
    cancer = load_breast_cancer(as_frame=True)
    features = cancer.frame[["mean texture", "mean smoothness"]]
    models = {
        "Naive Bayes": GaussianNB(),
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Decision tree": DecisionTreeClassifier(max_depth=3, random_state=0),
    }
    scores = {
        name: cross_val_predict(model, features, cancer.target, cv=5,
                                method="predict_proba")
        for name, model in models.items()
    }
    return cancer.target, scores


@st.cache_data
def load_iris_scores() -> tuple[pd.Series, np.ndarray, list[str]]:
    # Iris (3 species) with a logistic regression that only sees the sepal: predict_proba with one
    # column per species
    iris = load_iris(as_frame=True)
    features = iris.frame[["sepal length (cm)", "sepal width (cm)"]]
    proba = cross_val_predict(LogisticRegression(max_iter=1000), features, iris.target,
                              cv=5, method="predict_proba")
    return iris.target, proba, list(iris.target_names)


cancer_true, cancer_scores = load_cancer_scores()
naive_bayes = cancer_scores["Naive Bayes"]
iris_true, iris_proba, iris_names = load_iris_scores()

st.subheader("Basic")
st.caption(
    "Breast tumors scored by Naive Bayes from two features. The predict_proba output "
    "goes in as is (two columns: the positive class is benign, column 1). The dashed "
    "diagonal is a random model; hover the curve for the threshold of each point."
)
with show_code():
    st.altair_chart(gph.roc_curve_chart(cancer_true, naive_bayes, height=380))

st.subheader("Compare models")
st.caption(
    "A dict with the scores of each model draws one curve per model, with its AUC in "
    "the legend (click it to highlight a model). show_best marks the threshold "
    "farthest from the diagonal (Youden's index)."
)
with show_code():
    st.altair_chart(
        gph.roc_curve_chart(cancer_true, cancer_scores, show_best=True, height=380)
    )

st.subheader("Reference lines, bands and notes")
st.caption(
    "What the model has to meet: a minimum TPR (a line) and the FPR you accept (a band, with "
    "`axis=\"x\"`). The note is the cutoff in use, just outside. All of them are rates from 0 to 1."
)
with show_code():
    st.altair_chart(
        gph.roc_curve_chart(
            cancer_true, naive_bayes,
            ref_lines=[gph.RefLine(0.8, label="Minimum TPR")],
            ref_bands=[gph.RefBand(end=0.4, axis="x", label="Accepted FPR")],
            notes=[gph.Note("Cutoff 0.5", x=0.42, y=0.854)],
            height=380,
        )
    )

st.subheader("Legend position")
st.caption(
    "The legend on top, centered over the plot: in a narrow container the names are read "
    "in full, because they don't share the width with the plot."
)
with show_code():
    st.altair_chart(
        gph.roc_curve_chart(
            cancer_true, cancer_scores, legend_position="top", height=420,
        )
    )

st.subheader("Multiclass")
st.caption(
    "Iris species from the sepal only: with one predict_proba column per class, each "
    "class gets its own curve against the rest. Setosa is easy to tell apart; "
    "versicolor and virginica are not."
)
with show_code():
    st.altair_chart(
        gph.roc_curve_chart(iris_true, iris_proba, display_labels=iris_names, height=380)
    )

st.subheader("Selection")
st.caption(
    "Malignant as the positive class (pos_label=0). Click a point to pick its "
    "threshold (click it again to clear it) and see the confusion matrix it gives: a tumor is predicted malignant "
    "when its score is at least the threshold."
)
with show_code():
    event = st.altair_chart(
        gph.roc_curve_chart(
            cancer_true, naive_bayes, pos_label=0, selection_name="sel",
            show_points=True, height=380,
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)

picked = event.selection["sel"]
if picked:
    threshold = picked[0]["threshold"]
    malignant_score = naive_bayes[:, 0]
    is_malignant = (np.zeros(len(malignant_score), dtype=bool) if threshold is None
                    else malignant_score >= threshold)
    names = np.where(cancer_true == 0, "Malignant", "Benign")
    predicted = np.where(is_malignant, "Malignant", "Benign")
    st.altair_chart(
        gph.confusion_matrix_chart(
            names, predicted, labels=["Malignant", "Benign"], height=260,
            title="Threshold " + ("∞" if threshold is None else f"{threshold:.4g}"),
        )
    )

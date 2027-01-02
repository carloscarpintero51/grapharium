"""Practical example of precision_recall_chart."""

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
    "Precision-recall curve",
    "How much precision a classifier keeps as it finds more positives, and its AP",
)
show_params(gph.precision_recall_chart)


@st.cache_data
def load_rare_scores() -> tuple[pd.Series, dict[str, np.ndarray]]:
    # Breast tumors with only two variables (texture and smoothness), so the models aren't perfect,
    # and imbalanced on purpose: all the benign ones and one in five malignant ones (~10%
    # malignant, the rare class to find). Cross-validated predict_proba (each tumor is scored by a
    # model that hasn't seen it)
    cancer = load_breast_cancer(as_frame=True)
    frame = cancer.frame
    malignant = frame[frame["target"] == 0].sample(frac=0.2, random_state=0)
    frame = pd.concat([frame[frame["target"] == 1], malignant]).reset_index(drop=True)
    features = frame[["mean texture", "mean smoothness"]]
    target = (frame["target"] == 0).astype(int).rename("malignant")  # 1 = malignant
    models = {
        "Naive Bayes": GaussianNB(),
        "Logistic regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision tree": DecisionTreeClassifier(max_depth=3, random_state=0),
    }
    scores = {
        name: cross_val_predict(model, features, target, cv=5, method="predict_proba")
        for name, model in models.items()
    }
    return target, scores


@st.cache_data
def load_iris_scores() -> tuple[pd.Series, np.ndarray, list[str]]:
    # Iris (3 species) with a logistic regression that only sees the sepal: predict_proba with one
    # column per species
    iris = load_iris(as_frame=True)
    features = iris.frame[["sepal length (cm)", "sepal width (cm)"]]
    proba = cross_val_predict(LogisticRegression(max_iter=1000), features, iris.target,
                              cv=5, method="predict_proba")
    return iris.target, proba, list(iris.target_names)


rare_true, rare_scores = load_rare_scores()
naive_bayes = rare_scores["Naive Bayes"]
iris_true, iris_proba, iris_names = load_iris_scores()

st.subheader("Basic")
st.caption(
    "Breast tumors where only about 1 in 10 is malignant (the positive class, 1), "
    "scored by Naive Bayes from two features. The predict_proba output goes in as is. "
    "The dashed line is a random model: its precision is the share of malignant "
    "tumors. Hover the curve for the threshold of each point."
)
with show_code():
    st.altair_chart(gph.precision_recall_chart(rare_true, naive_bayes, height=380))

st.subheader("Compare models")
st.caption(
    "A dict with the scores of each model draws one curve per model, with its average "
    "precision in the legend (click it to highlight a model). show_best marks the "
    "threshold with the best F1 and show_iso_f1 draws the curves of equal F1."
)
with show_code():
    st.altair_chart(
        gph.precision_recall_chart(
            rare_true, rare_scores, show_best=True, show_iso_f1=True, height=380,
        )
    )

st.subheader("Reference lines, bands and notes")
st.caption(
    "A line at a precision, a band over the recall you need (`axis=\"x\"`) and a note on the "
    "cutoff in use: it finds 3 in 4 malignant tumors, but only 1 in 4 alarms is right."
)
with show_code():
    st.altair_chart(
        gph.precision_recall_chart(
            rare_true, naive_bayes,
            ref_lines=[gph.RefLine(0.5, label="Half of the alarms are right")],
            ref_bands=[gph.RefBand(start=0.7, axis="x", label="Recall needed")],
            notes=[gph.Note("Cutoff 0.1", x=0.738, y=0.24)],
            height=380,
        )
    )

st.subheader("ROC vs precision-recall")
st.caption(
    "The same three models on their ROC curve: all look decent and the logistic "
    "regression ties with the tree. The many benign tumors keep the false positive "
    "rate low; the precision-recall curves above show that most alarms are false and "
    "that the tree beats the logistic regression."
)
with show_code():
    st.altair_chart(gph.roc_curve_chart(rare_true, rare_scores, height=380))

st.subheader("Multiclass")
st.caption(
    "Iris species from the sepal only: with one predict_proba column per class, each "
    "class gets its own curve against the rest."
)
with show_code():
    st.altair_chart(
        gph.precision_recall_chart(iris_true, iris_proba, display_labels=iris_names,
                                   height=380)
    )

st.subheader("Selection")
st.caption(
    "Click a point to pick its threshold (click it again to clear it) and see the "
    "confusion matrix it gives: a tumor is predicted malignant when its score is at "
    "least the threshold."
)
with show_code():
    event = st.altair_chart(
        gph.precision_recall_chart(
            rare_true, naive_bayes, selection_name="sel", show_points=True, height=380,
        ),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)

picked = event.selection["sel"]
if picked:
    threshold = picked[0]["threshold"]
    malignant_score = naive_bayes[:, 1]
    is_malignant = (np.zeros(len(malignant_score), dtype=bool) if threshold is None
                    else malignant_score >= threshold)
    names = np.where(rare_true == 1, "Malignant", "Benign")
    predicted = np.where(is_malignant, "Malignant", "Benign")
    st.altair_chart(
        gph.confusion_matrix_chart(
            names, predicted, labels=["Malignant", "Benign"], height=260,
            title="Threshold " + ("∞" if threshold is None else f"{threshold:.4g}"),
        )
    )

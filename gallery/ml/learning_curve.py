"""Practical example of learning_curve_chart."""

import warnings

import numpy as np
import streamlit as st
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import learning_curve, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Learning curve",
    "Whether a model learns or overfits: train and validation loss epoch by epoch",
)
show_params(gph.learning_curve_chart)


@st.cache_data
def train_networks() -> dict[str, dict[str, list[float]]]:
    # Neural network (two layers of 256) that recognizes handwritten digits, trained epoch by epoch
    # with partial_fit. Few examples (400) and 15% of labels changed at random: the network ends up
    # memorizing them and overfits. History like Keras's: {"loss", "val_loss", "accuracy",
    # "val_accuracy"}
    X, y = load_digits(return_X_y=True)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, train_size=400, random_state=0, stratify=y)
    rng = np.random.default_rng(0)
    noisy = rng.random(len(y_train)) < 0.15
    y_train = np.where(noisy, rng.integers(0, 10, len(y_train)), y_train)
    scaler = StandardScaler().fit(X_train)
    X_train, X_val = scaler.transform(X_train), scaler.transform(X_val)
    classes = np.arange(10)
    histories = {}
    for name, options in {
        "Adam": dict(learning_rate_init=0.003),
        "SGD": dict(solver="sgd", learning_rate_init=0.01, momentum=0.9),
    }.items():
        model = MLPClassifier(hidden_layer_sizes=(256, 256), alpha=0, batch_size=32,
                              random_state=0, **options)
        history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
        for _ in range(80):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # partial_fit warns that it doesn't converge
                model.partial_fit(X_train, y_train, classes=classes)
            for prefix, (features, target) in {"": (X_train, y_train),
                                               "val_": (X_val, y_val)}.items():
                proba = model.predict_proba(features)
                history[f"{prefix}loss"].append(log_loss(target, proba, labels=classes))
                history[f"{prefix}accuracy"].append(
                    accuracy_score(target, proba.argmax(axis=1)))
        histories[name] = history
    return histories


@st.cache_data
def svm_learning_curve() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Accuracy of an SVM on the digits by number of training examples (5-fold cross-validation)
    X, y = load_digits(return_X_y=True)
    return learning_curve(SVC(gamma=0.001), X, y, train_sizes=np.linspace(0.1, 1, 8),
                          cv=5)


histories = train_networks()
history = histories["Adam"]
curve = svm_learning_curve()

st.subheader("Basic")
st.caption(
    "Loss of a neural network that reads handwritten digits, trained on 400 examples "
    "with 15 % wrong labels. The training loss keeps falling while the validation loss "
    "turns back up after the best epoch (marked): from there the network memorizes the "
    "training set instead of learning."
)
with show_code():
    st.altair_chart(gph.learning_curve_chart(history))

st.subheader("Accuracy and gap")
st.caption(
    "Any metric of the history by name. show_gap shades the gap between training and "
    "validation and adds it to the tooltip: the wider it gets, the more it overfits."
)
with show_code():
    st.altair_chart(
        gph.learning_curve_chart(history, "accuracy", show_gap=True, axis_format=".0%",
                                 value_format=".1%")
    )

st.subheader("Compare runs")
st.caption(
    "A dict of histories draws one line per run. With splits=['validation'] only the "
    "validation curves: SGD learns slower but overfits much less than Adam."
)
with show_code():
    st.altair_chart(gph.learning_curve_chart(histories, splits=["validation"]))

st.subheader("Reference lines, bands and notes")
st.caption(
    "A line can be a statistic of one curve, by its name in the legend: here, the lowest "
    "validation loss. Bands go over a range of epochs (`axis=\"x\"`) or of values, and notes on a "
    "point."
)
with show_code():
    st.altair_chart(
        gph.learning_curve_chart(
            history,
            ref_lines=[gph.RefLine("min", series="Validation", label="Lowest", show_value=True)],
            ref_bands=[gph.RefBand(5, None, axis="x", label="Overfitting")],
            notes=[gph.Note("Both losses\njump", x=28, y=0.692)],
        )
    )

st.subheader("By training size")
st.caption(
    "The output of sklearn's learning_curve: accuracy of an SVM by number of training "
    "examples, with a band of ± one standard deviation across the folds. The "
    "validation score is still rising: more data would help."
)
with show_code():
    st.altair_chart(gph.learning_curve_chart(curve, value_format=".1%", axis_format=".0%"))

st.subheader("Selection")
st.caption("Click an epoch to get its number (click it again to clear it).")
with show_code():
    event = st.altair_chart(
        gph.learning_curve_chart(history, selection_name="sel"),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)

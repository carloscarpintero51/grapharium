"""Practical example of pca_variance_chart."""

import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "PCA variance",
    "How many principal components you need to keep most of the information",
)
show_params(gph.pca_variance_chart)

# Breast tumors: 30 measurements per tumor (radius, texture, area...), in very different units (the
# area reaches the thousands; the smoothness stays below 0.2)
cancer = load_breast_cancer(as_frame=True)
X = cancer.data


@st.cache_resource
def fit_pca() -> Pipeline:
    # PCA with all the components on the standardized measurements
    return make_pipeline(StandardScaler(), PCA()).fit(X)


pca = fit_pca()

st.subheader("Basic")
st.caption(
    "The 30 measures of each breast tumor, straight in: the chart standardizes them and "
    "runs the PCA. Bars are the share of the variance each component explains, the "
    "line adds them up, and the ring marks the first component past 90 %: 7 out of 30."
)
with show_code():
    st.altair_chart(gph.pca_variance_chart(X))

st.subheader("Fitted PCA")
st.caption(
    "A fitted PCA (here inside a Pipeline with its scaler) goes in as is; the tooltip "
    "adds the variance (eigenvalue) of each component. A 95 % threshold and only the "
    "first 12 components."
)
with show_code():
    st.altair_chart(gph.pca_variance_chart(pca, threshold=0.95, max_components=12))

st.subheader("Without standardizing")
st.caption(
    "On the raw measures, the ones with the largest units (the areas) take over: the "
    "first component alone explains almost all the variance. That is why the chart "
    "standardizes by default."
)
with show_code():
    st.altair_chart(
        gph.pca_variance_chart(X, standardize=False, max_components=10, show_labels=True)
    )

st.subheader("Bars only")
st.caption(
    "Without the cumulative line the axis fits the bars, and the labels give each value."
)
with show_code():
    st.altair_chart(
        gph.pca_variance_chart(
            pca, show_cumulative=False, max_components=10, show_labels=True,
            show_value_axis=False, height=300,
        )
    )

st.subheader("Selection")
st.caption("Click a component to keep it and all the ones before it.")
with show_code():
    event = st.altair_chart(
        gph.pca_variance_chart(X, max_components=15, selection_name="sel"),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
    if event.selection["sel"]:
        n = event.selection["sel"][0]["n_components"]
        kept = pca[-1].explained_variance_ratio_[:n].sum()
        st.write(f"`PCA(n_components={n})` keeps {kept:.1%} of the variance.")

"""Practical example of cluster_chart."""

import numpy as np
import pandas as pd
import streamlit as st
from altair.datasets import data
from sklearn.cluster import DBSCAN, KMeans
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Clusters",
    "How the groups of a clustering spread out, projected to 2D with PCA",
)
show_params(gph.cluster_chart)

FEATURES = ["Beak Length (mm)", "Beak Depth (mm)", "Flipper Length (mm)", "Body Mass (g)"]


@st.cache_data
def load_penguins() -> pd.DataFrame:
    # Antarctic penguins: four measurements per bird, without those that lack them
    return data.penguins().dropna(subset=FEATURES).reset_index(drop=True)


@st.cache_resource
def fit_kmeans(df: pd.DataFrame) -> Pipeline:
    # The measurements have different units (mm and g): they are standardized before clustering
    return make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=0)
                         ).fit(df[FEATURES])


@st.cache_data
def elbow(df: pd.DataFrame) -> pd.DataFrame:
    # Inertia (sum of squared distances to the centroid) of k-means for k = 1..8
    scaled = StandardScaler().fit_transform(df[FEATURES])
    inertia = [KMeans(n_clusters=k, n_init=10, random_state=0).fit(scaled).inertia_
               for k in range(1, 9)]
    return pd.DataFrame({"k": range(1, 9), "inertia": inertia})


penguins = load_penguins()
kmeans = fit_kmeans(penguins)
penguins["cluster"] = kmeans.predict(penguins[FEATURES])
noise = penguins[FEATURES].copy()
dbscan_labels = DBSCAN(eps=0.6, min_samples=6).fit_predict(
    StandardScaler().fit_transform(noise)
)
k_curve = elbow(penguins)

st.subheader("Basic")
st.caption(
    "Penguins grouped by k-means from four body measurements. The fitted model goes "
    "in as is (here a Pipeline with a scaler: its predict gives the cluster). With "
    "more than two features the points are projected with PCA; hover a point for the "
    "share of the variance each axis keeps. The crosses are the cluster centroids."
)
with show_code():
    st.altair_chart(
        gph.cluster_chart(penguins, kmeans, features=FEATURES,
                          tooltip_fields=["Species", "Island"], height=420)
    )

st.subheader("Biplot")
st.caption(
    "show_loadings draws one arrow per feature: it points where that feature grows. "
    "The cluster to the right is the one with long flippers and heavy bodies; the "
    "beak depth arrow points the other way."
)
with show_code():
    st.altair_chart(
        gph.cluster_chart(penguins, "cluster", features=FEATURES, show_loadings=True,
                          show_value_axis=False, show_x_grid=False, show_grid=False,
                          height=420)
    )

st.subheader("Noise (DBSCAN)")
st.caption(
    "DBSCAN labels with -1 the points that belong to no cluster: they are drawn in "
    "gray, under the clusters, with no legend entry and no centroid. Click the legend "
    "to highlight a cluster. With these settings DBSCAN finds two groups: it joins the "
    "Adelie and Chinstrap penguins, which overlap in size."
)
with show_code():
    st.altair_chart(gph.cluster_chart(noise, dbscan_labels, height=420))

st.subheader("Reference lines, bands and notes")
st.caption(
    "With two features the axes keep their units. Notes name the clusters: on a centroid, the text "
    "goes after its cross. A line can be a statistic of all the points or, with `series`, of one "
    "cluster; the band is a range of values."
)
with show_code():
    st.altair_chart(
        gph.cluster_chart(
            penguins, "cluster", features=["Flipper Length (mm)", "Beak Length (mm)"],
            ref_lines=[gph.RefLine("mean", axis="x", label="Average flipper", show_value=True)],
            ref_bands=[gph.RefBand(start=50, label="Long beaks")],
            notes=[
                gph.Note("Mostly Gentoo", x=217.2, y=47.5, position="bottom", distance=110),
                gph.Note("Mostly Adelie", x=188.4, y=38.2, position="bottom", distance=65),
                gph.Note("Mostly Chinstrap", x=196.9, y=47.5, position="left", distance=130),
            ],
            height=420,
        )
    )

st.subheader("Choosing k")
st.caption(
    "Not a cluster_chart: the k-means inertia for k = 1 to 8. The bend (the "
    "elbow) suggests how many clusters to ask for."
)
with show_code():
    st.altair_chart(
        gph.line_chart(k_curve, x="k", y="inertia", show_points=True, value_format=",.0f",
                       height=260)
    )

st.subheader("Selection")
st.caption("Click a penguin to get its row (click it again to clear).")
with show_code():
    event = st.altair_chart(
        gph.cluster_chart(penguins, "cluster", features=FEATURES, selection_name="sel",
                          tooltip_fields=["Species"], zoom=True, pan=True, height=420),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)

picked = [p["index"] for p in event.selection["sel"]]
if picked:
    st.dataframe(penguins.loc[np.array(picked)], hide_index=True)

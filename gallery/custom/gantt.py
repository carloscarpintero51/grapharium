"""Practical example of gantt_chart."""

import numpy as np
import pandas as pd
import streamlit as st

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header(
    "Gantt chart",
    "When each task of a plan starts and ends, who owns it and how far along it is",
)
show_params(gph.gantt_chart)


@st.cache_data
def load_plan() -> pd.DataFrame:
    # Made-up plan for an app launch (altair.datasets has no real schedule dataset): one row per
    # task, with owner, team, progress and icon.
    rows = [
        ("Research", "Preliminary research", "2026-12-01", "2026-12-21", "Ana", "Design", 1.0, "menu_book"),
        ("Strategy", "Goals and KPIs", "2026-12-01", "2026-12-17", "Ana", "Design", 1.0, "lightbulb"),
        ("UX", "User flows and wireframes", "2026-12-12", "2027-01-16", "Ana", "Design", 0.7, "person"),
        ("Moodboard", "Moodboard", "2026-12-12", "2026-12-21", "Marta", "Design", 1.0, "favorite"),
        ("UI design", "UI design", "2027-01-11", "2027-01-24", "Marta", "Design", 0.3, "star"),
        ("Content", "Copy and microcopy", "2026-12-26", "2027-01-16", "Luis", "Marketing", 0.5, "menu_book"),
        ("Setup", "Requirements and setup", "2026-12-29", "2027-01-24", "Pedro", "Development", 0.4, "computer"),
        ("App code", "React Native code", "2027-01-26", "2027-02-11", "Pedro", "Development", 0.0, "smartphone"),
        ("Campaign", "Launch campaign", "2027-01-20", "2027-02-11", "Luis", "Marketing", 0.0, "bolt"),
    ]
    plan = pd.DataFrame(rows, columns=["task", "description", "start", "end", "owner",
                                       "team", "progress", "icon"])
    plan["start"] = pd.to_datetime(plan["start"])
    plan["end"] = pd.to_datetime(plan["end"])
    return plan


plan = load_plan()

st.subheader("Basic")
st.caption(
    "One pill per task, from its start to its end date (both included), with the date "
    "axis on top and a line on today's date."
)
with show_code():
    st.altair_chart(
        gph.gantt_chart(plan, task="task", start="start", end="end", today="2027-01-08")
    )

st.subheader("Progress, colors and icons")
st.caption(
    "progress (0 to 1) fills the done part of each bar and leaves the rest translucent. "
    "color picks a palette color per team (with a legend) and icon adds a Material icon "
    "before the title."
)
with show_code():
    st.altair_chart(
        gph.gantt_chart(
            plan, task="task", start="start", end="end", color="team",
            progress="progress", icon="icon", today="2027-01-08", grid_lines="vertical",
        )
    )

st.subheader("Progress percentage")
st.caption(
    "show_progress writes how much of each task is done right after its bar. When there "
    "is no room (the right edge, or the next task of the same row), it goes inside the bar."
)
with show_code():
    st.altair_chart(
        gph.gantt_chart(
            plan, task="task", start="start", end="end", row="owner", color="team",
            progress="progress", show_progress=True, icon="icon", label="description",
        )
    )

st.subheader("Axis by periods")
st.caption(
    "time_unit divides the date axis into whole periods (day, week, month, quarter or year) "
    "instead of specific dates. The bars keep their exact dates."
)
with show_code():
    st.altair_chart(
        gph.gantt_chart(
            plan, task="task", start="start", end="end", color="team",
            progress="progress", time_unit="month", today="2027-01-08", legend_zoom=True,
        )
    )

st.subheader("Custom colors")
st.caption(
    "palette as a dict gives each group its own color, like a traffic light by status: "
    "done in green, in progress in amber and overdue in red. The legend follows the "
    "order of the dict."
)
# Status of each task at a cutoff date: finished, overdue (its end has passed and it isn't
# finished) or in progress
status_date = pd.Timestamp("2027-01-20")
status = plan.assign(
    status=np.select(
        [plan["progress"] >= 1, plan["end"] < status_date],
        ["On time", "Overdue"],
        default="In progress",
    )
)
with show_code():
    st.altair_chart(
        gph.gantt_chart(
            status, task="task", start="start", end="end", color="status",
            palette={"On time": "#00A972", "In progress": "#C28800", "Overdue": "#FF3621"},
            progress="progress", show_progress=True, today="2027-01-20",
        )
    )

st.subheader("One row per owner")
st.caption(
    "row groups the tasks by a column. Tasks of the same row that overlap in time go to "
    "their own sub-row (Ana has three); label shows a longer title in the bar."
)
with show_code():
    st.altair_chart(
        gph.gantt_chart(
            plan, task="task", start="start", end="end", row="owner", color="team",
            progress="progress", icon="icon", label="description", today="2027-01-08",
        )
    )

st.subheader("Legend zoom")
st.caption(
    "Click a team in the legend to keep only its tasks: the dates zoom in to them and the "
    "empty rows go away. Click it again, or on an empty spot, to see every task."
)
with show_code():
    st.altair_chart(
        gph.gantt_chart(
            plan, task="task", start="start", end="end", color="team",
            progress="progress", icon="icon", legend_zoom=True,
        )
    )

st.subheader("Titles on the axis")
st.caption(
    "show_labels=False leaves the bars plain and writes each task on the y axis. "
    "grid_lines=\"horizontal\" keeps only the lines between rows."
)
with show_code():
    st.altair_chart(
        gph.gantt_chart(
            plan, task="task", start="start", end="end", color="team",
            progress="progress", show_labels=False, row_height=30,
            grid_lines="horizontal",
        )
    )

st.subheader("Deadlines, holidays and notes")
st.caption(
    "ref_lines marks a date, ref_bands shades a range of days (both included) and notes writes a "
    "short text on a task, with a date in `x` and its name in `y`."
)
with show_code():
    st.altair_chart(
        gph.gantt_chart(
            plan, task="task", start="start", end="end", color="team",
            progress="progress", today="2027-01-08",
            ref_lines=[gph.RefLine("2027-02-12", label="Launch", color="#00A972", dash="solid")],
            ref_bands=[gph.RefBand("2026-12-24", "2027-01-06", label="Holidays")],
            notes=[
                gph.Note("Client approval pending", x="2027-01-16", y="UX"),
                gph.Note("Kick-off", x="2026-12-03", y="Research"),
            ],
        )
    )

st.subheader("Zoom and pan")
st.caption("Scroll to zoom and drag to pan along the dates; double-click to reset.")
with show_code():
    st.altair_chart(
        gph.gantt_chart(
            plan, task="task", start="start", end="end", color="team",
            progress="progress", icon="icon", today="2027-01-08", zoom=True, pan=True,
        )
    )

st.subheader("Selection")
st.caption("Click a task to send its name to Python.")
with show_code():
    event = st.altair_chart(
        gph.gantt_chart(
            plan, task="task", start="start", end="end", color="team",
            progress="progress", today="2027-01-08", selection_name="sel",
        ),
        on_select="rerun",
        selection_mode="sel",
    )
    st.write(event.selection)
    if event.selection["sel"]:
        tasks = [point["task"] for point in event.selection["sel"]]
        st.dataframe(plan[plan["task"].isin(tasks)], hide_index=True)

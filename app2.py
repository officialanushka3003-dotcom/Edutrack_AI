import os
from datetime import date, timedelta

from chatbot import get_chat_response
from advisor import generate_study_advice
from study_planner import generate_study_plan
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

try:
    if "OPENROUTER_API_KEY" in st.secrets:
        os.environ["OPENROUTER_API_KEY"] = (
            st.secrets["OPENROUTER_API_KEY"]
        )
except Exception:
    pass

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Edutrack AI",
    page_icon="✨",
    layout="wide"
)

# ---------------- FILE PATHS ----------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_model"

MODEL_PATH = MODEL_DIR / "extra_trees_model.pkl"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"
INFO_PATH = MODEL_DIR / "model_info.json"


DATASET_PATH = BASE_DIR / "Dataset3.csv"
DEMO_PASSWORD = "Student@123"

MODEL_FEATURES = [
    "course_category",
    "login_frequency_per_week",
    "avg_session_minutes",
    "course_progress_percent",
    "assignments_completed",
    "quiz_average_score",
    "forum_interactions",
    "video_watch_percent",
    "device_type",
    "avg_minutes_per_login",
]

# ---------------- EDUTRACK AI VISUAL THEME ----------------
st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    html, body, [class*="css"] { font-size: 16px; }
    [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background: #171922; color: #F4F5F8;
    }
    [data-testid="stSidebar"] {
        background: #222530; border-right: 1px solid #3B4050;
    }
    [data-testid="stSidebar"] * { color: #F4F5F8 !important; }
    h1 { color: #FFFFFF !important; font-size: 2.15rem !important; font-weight: 800 !important; letter-spacing: -0.025em; }
    h2 { color: #FFFFFF !important; font-size: 1.55rem !important; font-weight: 750 !important; }
    h3 { color: #F4F5F8 !important; font-size: 1.2rem !important; font-weight: 700 !important; }
    p, label, [data-testid="stMarkdownContainer"] { color: #E0E3EA; }
    small, [data-testid="stCaptionContainer"] { color: #B9C0CD !important; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #292D3A, #232733);
        border: 1px solid #454B5D; padding: 18px; border-radius: 15px;
        box-shadow: 0 5px 18px rgba(0,0,0,.16);
    }
    [data-testid="stMetricLabel"] { color: #C5CBD6 !important; font-size: .95rem !important; }
    [data-testid="stMetricValue"] { color: #FFFFFF !important; font-size: 1.9rem !important; font-weight: 750 !important; }
    [data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #414758 !important; border-radius: 14px !important;
    }
    .stButton > button, .stFormSubmitButton > button {
        background: #13A895; color: #101820; border: 1px solid #42D7C2;
        border-radius: 10px; min-height: 2.75rem; font-size: 1rem; font-weight: 750;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: #42D7C2; color: #111820; border-color: #8AF0E2;
    }
    [data-baseweb="input"] input, [data-baseweb="select"] > div,
    [data-baseweb="textarea"] textarea {
        background: #292E3B !important; color: #FFFFFF !important;
        border-color: #596174 !important; min-height: 2.7rem; font-size: 1rem !important;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] { background: #252A36; }
    [data-testid="stProgressBar"] > div > div { background: #13A895; }
    [data-testid="stSlider"] [role="slider"] { background: #FF8066; }
    hr { border-color: #414758; }
    .edutrack-note { color: #BEC5D2; font-size: .95rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Standard is the default density. Users can change it from the sidebar.
if "display_density" not in st.session_state:
    st.session_state["display_density"] = "Standard"

@st.cache_data
def load_student_data(csv_path, modified_time):
    data = pd.read_csv(csv_path)
    required = [
        "student_id", *MODEL_FEATURES,
        "assignment_completion_percent", "engagement_score",
        "dropout_risk", "dropout_status",
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError("Dataset3.csv is missing required columns: " + ", ".join(missing))
    data["student_id"] = data["student_id"].astype(str).str.strip()
    return data


def get_student_row(data, student_id):
    found = data.loc[data["student_id"] == str(student_id).strip()]
    return None if found.empty else found.iloc[0]


def show_risk_label(value, heading="Dataset risk label"):
    risk = str(value).strip().lower()
    if risk == "high":
        st.error(f"{heading}: **{value}**")
    elif risk == "medium":
        st.warning(f"{heading}: **{value}**")
    elif risk == "low":
        st.success(f"{heading}: **{value}**")
    else:
        st.info(f"{heading}: **{value}**")


def make_dark_chart():
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor="#142238")
    ax.set_facecolor("#142238")
    ax.tick_params(colors="#dce7f5", labelsize=10)
    for spine in ax.spines.values():
        spine.set_color("#52647d")
    ax.grid(axis="x", color="#34465f", alpha=0.65, linestyle="--")
    return fig, ax


def student_dashboard(data, student, model, preprocessor):
    st.title("Edutrack AI · Student Dashboard")
    st.caption(f"Personal learning profile · Student ID: {student['student_id']}")

    progress = float(student["course_progress_percent"])
    assignment_pct = float(student["assignment_completion_percent"])
    quiz = float(student["quiz_average_score"])
    engagement = float(student["engagement_score"])

    st.subheader("Learning at a glance")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Course progress", f"{progress:.1f}%")
    k2.metric("Assignment completion", f"{assignment_pct:.1f}%")
    k3.metric("Average quiz score", f"{quiz:.1f}%")
    k4.metric("Engagement score", f"{engagement:.1f}/100")

    left, right = st.columns([1.05, 1.4])
    with left:
        st.subheader("Course information")
        st.write(f"**Course category:** {student['course_category']}")
        st.write(f"**Learning device:** {student['device_type']}")
        st.progress(max(0.0, min(progress / 100, 1.0)), text=f"Course progress · {progress:.1f}%")
        st.progress(max(0.0, min(assignment_pct / 100, 1.0)), text=f"Assignment completion · {assignment_pct:.1f}%")
    with right:
        st.subheader("Activity indicators")
        activity = pd.DataFrame({
            "Activity": ["Logins / week", "Avg. session (min)", "Video watched (%)", "Forum interactions"],
            "Value": [
                float(student["login_frequency_per_week"]),
                float(student["avg_session_minutes"]),
                float(student["video_watch_percent"]),
                float(student["forum_interactions"]),
            ],
        }).set_index("Activity")
        activity_fig = px.bar(
            activity.reset_index(), x="Value", y="Activity", orientation="h",
            text="Value", color="Activity",
            color_discrete_sequence=["#13A895", "#FF8066", "#E8C66A", "#8B9CF6"],
            template="plotly_dark",
        )
        activity_fig.update_layout(
            height=330, showlegend=False, paper_bgcolor="#222530",
            plot_bgcolor="#222530", font=dict(color="#F4F5F8", size=13),
            margin=dict(l=12, r=24, t=18, b=18),
            xaxis_title="Recorded value", yaxis_title=None,
        )
        activity_fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(activity_fig, use_container_width=True, config={
            "displayModeBar": True, "scrollZoom": True,
            "modeBarButtonsToAdd": ["zoomIn2d", "zoomOut2d", "resetScale2d"],
            "displaylogo": False,
        })

    st.divider()
    st.subheader("Your learning profile")
    radar_fields = {
        "Course progress": "course_progress_percent",
        "Assignments": "assignment_completion_percent",
        "Quiz score": "quiz_average_score",
        "Video watch": "video_watch_percent",
        "Engagement": "engagement_score",
        "Login activity": "login_frequency_per_week",
        "Session duration": "avg_session_minutes",
        "Forum activity": "forum_interactions",
    }
    labels = list(radar_fields.keys())
    values = []
    for label, column in radar_fields.items():
        low = float(data[column].min())
        high = float(data[column].max())
        current = float(student[column])
        scaled = 0.0 if high == low else (current - low) / (high - low) * 100
        values.append(scaled)

    radar_fig = go.Figure()
    radar_fig.add_trace(go.Scatterpolar(
        r=values + values[:1],
        theta=labels + labels[:1],
        fill="toself",
        name="Student profile",
        line=dict(color="#13D6BE", width=3),
        fillcolor="rgba(19,214,190,0.22)",
        marker=dict(size=7, color="#FF8066"),
    ))
    radar_fig.update_layout(
        template="plotly_dark", height=440,
        paper_bgcolor="#222530", plot_bgcolor="#222530",
        font=dict(color="#F4F5F8", size=13),
        margin=dict(l=55, r=55, t=35, b=35),
        polar=dict(
            bgcolor="#222530",
            radialaxis=dict(range=[0, 100], tickfont=dict(color="#C5CBD6"), gridcolor="#555B6B"),
            angularaxis=dict(tickfont=dict(color="#F4F5F8", size=11), gridcolor="#555B6B"),
        ),
        showlegend=False,
    )
    st.plotly_chart(radar_fig, use_container_width=True, config={
        "displayModeBar": True, "scrollZoom": True,
        "modeBarButtonsToAdd": ["zoomIn2d", "zoomOut2d", "resetScale2d"],
        "displaylogo": False,
    })

    st.divider()
    st.subheader("Assignment status")
    st.caption("This pie chart uses the student's assignment-completion percentage and its remaining percentage.")
    completed = max(0.0, min(assignment_pct, 100.0))
    pending = 100.0 - completed
    assignment_fig = go.Figure(data=[go.Pie(
        labels=["Completed", "Remaining"],
        values=[completed, pending],
        hole=0.62,
        sort=False,
        marker=dict(colors=["#13D6BE", "#FF8066"], line=dict(color="#222530", width=3)),
        textinfo="label+percent",
        textfont=dict(size=13, color="#FFFFFF"),
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
    )])
    assignment_fig.update_layout(
        title=dict(text="Assignment completion breakdown", font=dict(size=17, color="#FFFFFF")),
        template="plotly_dark", height=390,
        paper_bgcolor="#222530", plot_bgcolor="#222530",
        font=dict(color="#F4F5F8", size=13),
        margin=dict(l=25, r=25, t=55, b=25),
        annotations=[dict(text=f"{completed:.1f}%<br><span style='font-size:12px'>Done</span>",
                          x=0.5, y=0.5, showarrow=False,
                          font=dict(size=22, color="#FFFFFF"))],
        legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
    )
    st.plotly_chart(assignment_fig, use_container_width=True, config={
        "displayModeBar": True, "scrollZoom": True,
        "modeBarButtonsToAdd": ["zoomIn2d", "zoomOut2d", "resetScale2d"],
        "displaylogo": False,
    })

    st.divider()
    st.subheader("Dropout risk assessment")
    show_risk_label(student["dropout_risk"], "Risk category")

    if model is not None and preprocessor is not None:
        try:
            model_input = pd.DataFrame([student[MODEL_FEATURES].to_dict()], columns=MODEL_FEATURES)
            transformed = preprocessor.transform(model_input)
            prediction = str(model.predict(transformed)[0])
            st.markdown("**Fresh prediction from the saved Extra Trees model**")
            show_risk_label(prediction, "Model-predicted dropout risk")
            st.session_state["last_predicted_risk"] = prediction
        except Exception as error:
            st.warning(f"Could not generate a fresh model prediction: {error}")




# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_artifacts():
    """Load the trained model, preprocessor and model information."""

    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    info = {}
    if INFO_PATH.exists():
        with INFO_PATH.open("r", encoding="utf-8") as file:
            info = json.load(file)

    return model, preprocessor, info


# ---------------- APP HEADER ----------------
st.title("✨ Edutrack AI")


# ---------------- CHECK MODEL FILES ----------------
missing_files = [
    path.name
    for path in [MODEL_PATH, PREPROCESSOR_PATH]
    if not path.is_file()
]

if missing_files:
    st.error(
        "Required model files were not found in the "
        "'saved_model' folder."
    )

    st.write("Missing files:")
    for filename in missing_files:
        st.write(f"- {filename}")

    st.info(
        "Ensure that the files are uploaded to GitHub "
        "inside the saved_model folder and that Git LFS "
        "has uploaded the actual model files."
    )
    st.stop()

# ---------------- INITIALIZE MODEL ----------------
try:
    model, preprocessor, info = load_artifacts()

except Exception as e:
    st.error("The model could not be loaded.")
    st.code(str(e))
    st.info(
        "Check the Streamlit logs and verify that the "
        "saved model files are valid and compatible "
        "with the installed Python libraries."
    )
    st.stop()

# ---------------- STUDENT DATA & LOGIN ----------------
if not DATASET_PATH.is_file():
    st.error("Student records could not be found. Please check the application files.")
    st.stop()

try:
    student_df = load_student_data(str(DATASET_PATH), DATASET_PATH.stat().st_mtime)
except Exception as error:
    st.error("Student records could not be loaded or their columns do not match the dashboard.")
    st.exception(error)
    st.stop()

if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
if "logged_student_id" not in st.session_state:
    st.session_state["logged_student_id"] = None
if "advisor_chat_history" not in st.session_state:
    st.session_state["advisor_chat_history"] = []

if not st.session_state["authenticated"]:
    st.title("🎓 Student Learning Portal")
    st.markdown("### Welcome back")
    _, login_col, _ = st.columns([1, 1.15, 1])
    with login_col:
        with st.container(border=True):
            st.subheader("Student Login")
            with st.form("student_login_form"):
                entered_id = st.text_input("Student ID", placeholder="e.g. 10")
                entered_password = st.text_input("Password", type="password")
                submitted_login = st.form_submit_button("Sign in", use_container_width=True)
            if submitted_login:
                student_record = get_student_row(student_df, entered_id)
                if student_record is None:
                    st.error("That Student ID was not found. Please check your ID and try again.")
                elif entered_password != DEMO_PASSWORD:
                    st.error("Incorrect password.")
                else:
                    st.session_state["authenticated"] = True
                    st.session_state["logged_student_id"] = str(entered_id).strip()
                    st.session_state["advisor_chat_history"] = []
                    st.rerun()
            st.caption("Demo password: Student@123")
    st.stop()

current_student = get_student_row(student_df, st.session_state["logged_student_id"])
if current_student is None:
    st.session_state["authenticated"] = False
    st.session_state["logged_student_id"] = None
    st.error("Student record not found. Please sign in again.")
    st.rerun()

# ---------------- SIDEBAR ----------------
st.sidebar.title("✨ Edutrack AI")
st.sidebar.subheader("Appearance")
density_choice = st.sidebar.selectbox(
    "Display density",
    ["Comfortable", "Standard", "Compact"],
    index=["Comfortable", "Standard", "Compact"].index(st.session_state["display_density"]),
    key="density_selector",
)
st.session_state["display_density"] = density_choice
density_styles = {
    "Comfortable": "1.12",
    "Standard": "1.0",
    "Compact": "0.90",
}
st.markdown(
    f"<style> [data-testid='stAppViewContainer'] {{ zoom: {density_styles[density_choice]}; }} </style>",
    unsafe_allow_html=True,
)
st.sidebar.caption(f"Signed in as {st.session_state['logged_student_id']}")
if st.sidebar.button("Logout", use_container_width=True):
    st.session_state["authenticated"] = False
    st.session_state["logged_student_id"] = None
    st.session_state["advisor_chat_history"] = []
    st.session_state.pop("last_predicted_risk", None)
    st.rerun()

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a page",
    [
        "Student Dashboard",
        "Project Overview",
        "Predict Dropout Risk",
        "AI Student Advisor",
        "About Project"
    ]
)


# ---------------- STUDENT DASHBOARD ----------------
if page == "Student Dashboard":
    student_dashboard(student_df, current_student, model, preprocessor)


# ---------------- PROJECT OVERVIEW ----------------
elif page == "Project Overview":

    st.subheader("Edutrack AI · Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dataset Size",
        info.get("dataset_rows", "N/A")
    )

    accuracy = info.get("test_accuracy_percent", "N/A")
    accuracy_display = (
        f"{accuracy}%"
        if accuracy != "N/A" and accuracy is not None
        else "N/A"
    )

    col2.metric(
        "Reported Test Accuracy",
        accuracy_display
    )

    col3.metric(
        "Machine Learning Model",
        info.get("model_name", "Extra Trees")
    )

    st.info(
        "The dataset used for model development is a hybrid dataset "
        "combining real-world student data with added instances "
        "showing student dropout risk. "
        "These figures describe the project dataset and model evaluation."
    )

    st.subheader("Supported Risk Categories")

    a, b, c = st.columns(3)

    a.success("LOW RISK")
    b.warning("MEDIUM RISK")
    c.error("HIGH RISK")

    st.write(
        "Select 'Predict Dropout Risk' from the sidebar "
        "to evaluate an individual student profile."
    )


# ---------------- PREDICTION PAGE ----------------
elif page == "Predict Dropout Risk":

    st.subheader("Student Activity Details")

    student_defaults = {
        "course_category": str(current_student["course_category"]),
        "login_frequency_per_week": int(round(float(current_student["login_frequency_per_week"]))),
        "avg_session_minutes": int(round(float(current_student["avg_session_minutes"]))),
        "course_progress_percent": int(round(float(current_student["course_progress_percent"]))),
        "assignments_completed": int(round(float(current_student["assignments_completed"]))),
        "quiz_average_score": float(current_student["quiz_average_score"]),
        "forum_interactions": int(round(float(current_student["forum_interactions"]))),
        "video_watch_percent": float(current_student["video_watch_percent"]),
        "device_type": str(current_student["device_type"]),
    }

    mode = st.radio(
        "Prediction input source",
        ["Use saved values", "Manually edit values"],
        horizontal=True,
        key="prediction_input_mode",
    )

    if st.button("↺ Reset values", use_container_width=False):
        for feature_name, feature_value in student_defaults.items():
            st.session_state[f"prediction_{feature_name}"] = feature_value
        st.session_state.pop("prediction_result", None)
        st.rerun()

    categories = sorted(student_df["course_category"].dropna().astype(str).unique().tolist())
    devices = sorted(student_df["device_type"].dropna().astype(str).unique().tolist())
    if student_defaults["course_category"] not in categories:
        categories.append(student_defaults["course_category"])
    if student_defaults["device_type"] not in devices:
        devices.append(student_defaults["device_type"])

    # In CSV mode the values remain locked to the logged-in student's record.
    # Manual mode exposes editable widgets initialized from the same CSV values.
    with st.form("student_prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            course_category = st.selectbox(
                "Course Category", categories,
                index=categories.index(student_defaults["course_category"]),
                key="prediction_course_category",
                disabled=(mode == "Use saved values"),
            )
            login_frequency = st.number_input(
                "Logins per Week", min_value=0, max_value=500,
                value=student_defaults["login_frequency_per_week"],
                key="prediction_login_frequency",
                disabled=(mode == "Use saved values"),
            )
            avg_session_minutes = st.number_input(
                "Average Session Duration (minutes)", min_value=0, max_value=1440,
                value=student_defaults["avg_session_minutes"],
                key="prediction_avg_session",
                disabled=(mode == "Use saved values"),
            )
            course_progress = st.slider(
                "Course Progress (%)", min_value=0, max_value=100,
                value=max(0, min(100, student_defaults["course_progress_percent"])),
                key="prediction_course_progress",
                disabled=(mode == "Use saved values"),
            )
            assignments_completed = st.number_input(
                "Assignments Completed", min_value=0, max_value=1000,
                value=max(0, student_defaults["assignments_completed"]),
                key="prediction_assignments",
                disabled=(mode == "Use saved values"),
            )
        with col2:
            quiz_average = st.slider(
                "Average Quiz Score (%)", min_value=0.0, max_value=100.0,
                value=max(0.0, min(100.0, student_defaults["quiz_average_score"])),
                key="prediction_quiz",
                disabled=(mode == "Use saved values"),
            )
            forum_interactions = st.number_input(
                "Forum Interactions", min_value=0, max_value=100000,
                value=max(0, student_defaults["forum_interactions"]),
                key="prediction_forum",
                disabled=(mode == "Use saved values"),
            )
            video_watch = st.slider(
                "Video Watch Percentage (%)", min_value=0.0, max_value=100.0,
                value=max(0.0, min(100.0, student_defaults["video_watch_percent"])),
                key="prediction_video",
                disabled=(mode == "Use saved values"),
            )
            device_type = st.selectbox(
                "Device Type", devices,
                index=devices.index(student_defaults["device_type"]),
                key="prediction_device",
                disabled=(mode == "Use saved values"),
            )

        submitted = st.form_submit_button(
            "Predict Dropout Risk", use_container_width=True
        )

    if submitted:
        # In CSV mode, deliberately take the values directly from the
        # authenticated student's dataset row rather than relying on widget state.
        if mode == "Use saved values":
            course_category = student_defaults["course_category"]
            login_frequency = student_defaults["login_frequency_per_week"]
            avg_session_minutes = student_defaults["avg_session_minutes"]
            course_progress = student_defaults["course_progress_percent"]
            assignments_completed = student_defaults["assignments_completed"]
            quiz_average = student_defaults["quiz_average_score"]
            forum_interactions = student_defaults["forum_interactions"]
            video_watch = student_defaults["video_watch_percent"]
            device_type = student_defaults["device_type"]

        if login_frequency <= 0:
            st.error("Logins per week must be greater than zero to calculate average minutes per login.")
        else:
            avg_minutes_per_login = float(avg_session_minutes) / float(login_frequency)
            prediction_input = pd.DataFrame([{
                "course_category": course_category,
                "login_frequency_per_week": login_frequency,
                "avg_session_minutes": avg_session_minutes,
                "course_progress_percent": course_progress,
                "assignments_completed": assignments_completed,
                "quiz_average_score": quiz_average,
                "forum_interactions": forum_interactions,
                "video_watch_percent": video_watch,
                "device_type": device_type,
                "avg_minutes_per_login": avg_minutes_per_login,
            }], columns=MODEL_FEATURES)

            try:
                processed_student = preprocessor.transform(prediction_input)
                prediction = str(model.predict(processed_student)[0])
                st.session_state["last_predicted_risk"] = prediction

                st.divider()
                st.subheader("Prediction Result")
                show_risk_label(prediction, "Model-predicted dropout risk")
                st.caption(
                    "This is a model estimate based on the current form values, "
                    "not a definitive judgment about a student's future."
                )

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(processed_student)[0]
                    results = pd.DataFrame({
                        "Risk Category": model.classes_,
                        "Estimated Probability (%)": [float(value) * 100 for value in probabilities],
                    })
                    st.subheader("Model Probability Estimates")
                    chart_results = results.sort_values("Estimated Probability (%)")
                    risk_colors = {"low": "#36D6A5", "medium": "#E8C66A", "high": "#FF8066"}
                    prob_fig = px.bar(
                        chart_results, x="Estimated Probability (%)", y="Risk Category",
                        orientation="h", text="Estimated Probability (%)",
                        color="Risk Category",
                        color_discrete_map={
                            category: risk_colors.get(str(category).strip().lower(), "#8B9CF6")
                            for category in chart_results["Risk Category"]
                        },
                        template="plotly_dark",
                    )
                    prob_fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
                    prob_fig.update_layout(
                        title="Model probability by risk category",
                        height=360, xaxis=dict(range=[0, 110], title="Estimated probability (%)"),
                        yaxis_title=None, showlegend=False,
                        paper_bgcolor="#222530", plot_bgcolor="#222530",
                        font=dict(color="#F4F5F8", size=13),
                        margin=dict(l=20, r=40, t=55, b=35),
                    )
                    st.plotly_chart(prob_fig, use_container_width=True, config={
                        "displayModeBar": True, "scrollZoom": True,
                        "modeBarButtonsToAdd": ["zoomIn2d", "zoomOut2d", "resetScale2d"],
                        "displaylogo": False,
                    })
                    st.dataframe(results.round(2), hide_index=True, use_container_width=True)
                st.subheader("Values used for this prediction")
                st.dataframe(prediction_input, hide_index=True, use_container_width=True)
            except Exception as error:
                st.error(f"Prediction failed: {error}")


# ---------------- ABOUT PROJECT ----------------
elif page == "About Project":

    st.subheader("About the Project")

    st.write("""
    **Project:** Predictive Analytics for E-Learning Dropouts

    **Objective:** Identify patterns in student engagement
    that may be associated with dropout risk.

    **Algorithm:** Extra Trees Classifier

    **Preprocessing:** The saved preprocessing pipeline is
    used to transform student activity data.

    **Target:** dropout_risk
    """)

# ---------------- AI STUDENT ADVISOR ----------------
elif page == "AI Student Advisor":

    st.title("🤖 AI Student Advisor")

    st.write(
        "Get personalized academic guidance, "
        "chat with the AI assistant and generate "
        "your study timetable."
    )

    # ---------------- STUDENT PROFILE ----------------
    st.subheader("1. Your Academic Profile")

    col1, col2 = st.columns(2)

    with col1:
        attendance = st.number_input(
            "Attendance (%)",
            min_value=0,
            max_value=100,
            value=65
        )

        average_marks = st.number_input(
            "Average Marks (%)",
            min_value=0,
            max_value=100,
            value=48
        )

    with col2:
        assignment_completion = st.number_input(
            "Assignment Completion (%)",
            min_value=0,
            max_value=100,
            value=60
        )

        weekly_study_hours = st.number_input(
            "Weekly Study Hours",
            min_value=0,
            max_value=100,
            value=5
        )

    student_data = {
        "attendance": attendance,
        "average_marks": average_marks,
        "assignment_completion": assignment_completion,
        "weekly_study_hours": weekly_study_hours
    }

    risk_level = st.session_state.get(
        "last_predicted_risk",
        "Unknown"
    )

    st.caption(f"Last predicted dropout risk: {risk_level}")

    # ---------------- PERSONALIZED ADVICE ----------------
    st.divider()
    st.subheader("2. Personalized Study Advice")

    if st.button("Generate My Study Advice"):

        advice = generate_study_advice(
            student_data,
            risk_level=risk_level
        )

        for i, suggestion in enumerate(advice, start=1):
            st.success(f"{i}. {suggestion}")

    # ---------------- AI CHATBOT ----------------
    st.divider()
    st.subheader("3. Chat with AI Student Advisor")

    if "advisor_chat_history" not in st.session_state:
        st.session_state.advisor_chat_history = []

    student_context = f"""
    Attendance: {attendance}%
    Average marks: {average_marks}%
    Assignment completion: {assignment_completion}%
    Weekly study hours: {weekly_study_hours}
    Last predicted dropout risk: {risk_level}
    """

    prompt = st.chat_input(
        "Ask your academic question..."
    )

    if prompt:

        st.session_state.advisor_chat_history.append({
            "role": "user",
            "content": prompt
        })

        with st.spinner("AI is preparing your answer..."):

            answer = get_chat_response(
                question=prompt,
                student_context=student_context,
                chat_history=st.session_state.advisor_chat_history[:-1]
            )

        st.session_state.advisor_chat_history.append({
            "role": "assistant",
            "content": answer
        })

    for message in st.session_state.advisor_chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if st.button("Clear Chat"):
        st.session_state.advisor_chat_history = []
        st.rerun()

    # ---------------- STUDY PLAN GENERATOR ----------------
    st.divider()
    st.subheader("4. Generate Your Study Plan")

    with st.form("study_plan_form"):

        subjects = st.text_input(
            "Enter your subjects (comma separated)",
            placeholder="Python, DAA, Data Mining, Computer Networks"
        )

        weak_subjects = st.text_input(
            "Enter your weak subjects",
            placeholder="DAA, Computer Networks"
        )

        hours_per_day = st.slider(
            "Study hours per day",
            min_value=1,
            max_value=12,
            value=4
        )

        exam_date = st.date_input(
            "Examination Date",
            value=date.today() + timedelta(days=7),
            min_value=date.today() + timedelta(days=1)
        )

        generate_plan = st.form_submit_button(
            "Generate Study Timetable"
        )

    if generate_plan:

        try:

            study_plan = generate_study_plan(
                subjects=subjects,
                weak_subjects=weak_subjects,
                hours_per_day=hours_per_day,
                exam_date=exam_date
            )

            st.success("Your study timetable is ready!")

            st.dataframe(
                study_plan,
                use_container_width=True,
                hide_index=True
            )

            csv_data = study_plan.to_csv(index=False)

            st.download_button(
                "Download Study Plan",
                data=csv_data,
                file_name="personalized_study_plan.csv",
                mime="text/csv"
            )

        except Exception as error:
            st.error(str(error))

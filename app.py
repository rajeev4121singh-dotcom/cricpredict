
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from datetime import date, timedelta
from core import History

st.set_page_config(
    page_title="CricPredict AI",
    page_icon="🏏",
    layout="wide"
)

st.title("🏏 CricPredict AI")
st.caption("Global Cricket Analytics & Player Performance Prediction")

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


@st.cache_resource
def load():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.warning("Model not found. Train the model first.")
    st.code("python -u train.py all_json.zip")
    st.stop()

with st.spinner("Loading trained model..."):
    a = load()

h = a["history"]

# Sidebar inputs

st.sidebar.header("Match Configuration")

f = st.sidebar.selectbox(
    "Match Format",
    sorted({k[1] for k in h.form})
)

players = sorted({
    k[0] for k in h.form if k[1] == f
})

p = st.sidebar.selectbox("Select Batter", players)

v = st.sidebar.selectbox(
    "Match Venue",
    sorted({k[1] for k in h.ground if k[0] == f})
)

o = st.sidebar.selectbox(
    "Opposition Team",
    sorted({k[2] for k in h.opp if k[1] == f})
)

pos = st.sidebar.number_input(
    "Expected Batting Position",
    min_value=1,
    max_value=11,
    value=3
)

inn = st.sidebar.number_input(
    "Innings Number",
    min_value=1,
    max_value=4 if f == "Test" else 2,
    value=1
)

min_date = pd.Timestamp(a["asof"]).date() + timedelta(days=1)

dt = st.sidebar.date_input(
    "Match Date",
    value=max(date.today(), min_date),
    min_value=min_date
)

# Opposition bowlers

st.subheader("Opposition Bowling Attack")

pool = sorted({
    k[0] for k in h.bowl
    if k[1] == f
    and h.bowl[k][1] > 0
    and k[0] != p
})

bs = []
cols = st.columns(5)

for i in range(5):
    with cols[i]:
        b = st.selectbox(
            f"Bowler {i + 1}",
            ["Unknown"] + [
                b for b in pool if b not in bs
            ],
            key=f"bowler_{i}"
        )
        bs.append(b)

st.divider()

# Player statistics

recent = h.form[p, f][-10:]

st.subheader(f"Player Analysis: {p}")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Player", p)
c2.metric("Format", f)
c3.metric(
    "Recent Average Runs",
    f"{sum(recent)/len(recent):.1f}" if recent else "N/A"
)
c4.metric(
    "Highest Recent Score",
    max(recent) if recent else "N/A"
)

# Prediction

if st.button(
    "🏏 Predict Player Runs",
    type="primary",
    use_container_width=True
):

    with st.spinner("Analyzing player performance..."):

        bs = sorted(bs)

        x = h.features(
            p, f, v, o, bs,
            str(dt), pos, inn
        )

        X = pd.DataFrame([x]).reindex(
            columns=a["columns"]
        )

        prediction = a["model"].predict(X)[0]

    st.success("Prediction completed successfully!")

    st.metric(
        "Predicted Runs",
        f"{prediction:.1f}"
    )

    st.caption(
        "Estimated runs conditional on the player batting."
    )

st.divider()

# Recent performance

st.subheader("Recent Batting Performance")

if recent:
    recent_df = pd.DataFrame({
        "Innings": range(1, len(recent) + 1),
        "Runs": recent
    })

    st.line_chart(
        recent_df.set_index("Innings")
    )
else:
    st.info("No recent batting records available.")

# Head-to-head analysis

st.subheader("Batter vs Opposition Bowlers")

table = []

for b in bs:

    if b == "Unknown":
        continue

    r, n, w, d, bd = h.duel[p, b, f]

    table.append({
        "Bowler": b,
        "Runs": r,
        "Balls": n,
        "Dismissals": w,
        "Strike Rate": round(100 * r / n, 2) if n else None,
        "Dot Ball %": round(100 * d / n, 2) if n else None
    })

if table:

    matchup_df = pd.DataFrame(table)

    st.dataframe(
        matchup_df,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        matchup_df.set_index("Bowler")[["Runs", "Balls"]]
    )

else:
    st.info("Select opposition bowlers to view matchup statistics.")

# Model evaluation

st.divider()

st.subheader("Machine Learning Model Performance")

metrics = a["metrics"]

m1, m2, m3, m4 = st.columns(4)

m1.metric("MAE", f"{metrics['mae']:.2f}")
m2.metric("RMSE", f"{metrics['rmse']:.2f}")
m3.metric("Baseline MAE", f"{metrics['baseline_mae']:.2f}")
m4.metric("Test Samples", f"{metrics['test_rows']:,}")

with st.expander("View Complete Model Evaluation"):
    st.json(metrics)

st.caption("Historical data through: " + a["asof"])

st.caption(
    "Predictions are statistical estimates, not guaranteed scores. "
    "Venue scoring is a pitch proxy, not a live pitch report."
)

st.divider()

st.markdown(
    "### CricPredict AI | Machine Learning Cricket Analytics"
)

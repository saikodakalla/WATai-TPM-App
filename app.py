from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from tts_arena.adapters import available_adapters, default_asr
from tts_arena.metrics import normalize_text
from tts_arena.runner import evaluate_run
from tts_arena.schemas import EvaluationRecord, Prompt, VoiceSettings
from tts_arena.storage import RunStore


ROOT = Path(__file__).parent
DATASET_PATH = ROOT / "datasets" / "prompts.json"
STORE = RunStore(ROOT)
PLOT_CONFIG = {
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "zoom2d", "pan2d", "select2d", "lasso2d", "zoomIn2d", "zoomOut2d",
        "autoScale2d", "resetScale2d", "toImage", "hoverClosestCartesian",
        "hoverCompareCartesian", "toggleSpikelines",
    ],
}


def load_prompts() -> list[Prompt]:
    # Filter by declared dataclass fields so a Streamlit hot reload cannot crash
    # if it still holds an older Prompt module while this dataset has new columns.
    prompt_fields = set(Prompt.__dataclass_fields__)
    return [Prompt(**{key: value for key, value in row.items() if key in prompt_fields}) for row in json.loads(DATASET_PATH.read_text())]


def measured_run_ids() -> list[str]:
    """Show only real runs that completed ASR and therefore have an actual WER."""
    run_ids: list[str] = []
    for candidate in STORE.list_run_ids():
        records = STORE.load_records(candidate)
        if records and not all(record.model_id.startswith("demo_") for record in records) and any(record.wer is not None for record in records):
            run_ids.append(candidate)
    return run_ids


def record_frame(records: list[EvaluationRecord]) -> pd.DataFrame:
    rows = []
    for record in records:
        rows.append({
            "Model": record.model_label,
            "Model ID": record.model_id,
            "Prompt": record.prompt_id,
            "Category": record.category,
            "Expected text": record.expected_text,
            "ASR transcript": record.asr_transcript,
            "WER": record.wer,
            "Latency (s)": record.latency_seconds,
            "Audio duration (s)": record.audio_duration_seconds,
            "Real-time factor": record.real_time_factor,
            "Error": record.error,
            "Audio path": record.audio_path,
        })
    return pd.DataFrame(rows)


def metric(value: float | None, suffix: str, decimals: int = 2) -> str:
    return "Not measured" if value is None or pd.isna(value) else f"{value:.{decimals}f}{suffix}"


def percentage(value: float | None, decimals: int = 1) -> str:
    return "Not measured" if value is None or pd.isna(value) else f"{value * 100:.{decimals}f}%"


def compact_mean(series: pd.Series) -> float | None:
    clean = series.dropna()
    return None if clean.empty else float(clean.mean())


def normalized_cost(values: pd.Series) -> pd.Series:
    """Map a lower-is-better metric to 0..1 without inventing separation."""
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    filled = numeric.fillna(numeric.mean() if numeric.notna().any() else 0.0)
    span = filled.max() - filled.min()
    return pd.Series(0.5, index=filled.index) if span == 0 else (filled - filled.min()) / span


def recommendation(summary: pd.DataFrame, detailed: pd.DataFrame, use_case: str) -> tuple[str | None, str, pd.DataFrame, str]:
    if summary.empty:
        return None, "Run a benchmark to generate a recommendation.", pd.DataFrame(), ""
    scored = summary.copy()
    latency_cost = normalized_cost(scored["Latency (s)"])
    rtf_cost = normalized_cost(scored["Real-time factor"])
    wer_cost = normalized_cost(scored["WER"])
    if use_case == "Voice assistant":
        scored["Decision score"] = 0.60 * latency_cost + 0.25 * rtf_cost + 0.15 * wer_cost
        rationale = "prioritizes response time, then efficiency, while still accounting for intelligibility"
        weights = "Weights: 60% latency, 25% real-time factor, 15% WER"
    elif use_case == "Audiobook":
        prosody_wer = detailed[detailed["Category"] == "Prosody & punctuation"].groupby("Model", as_index=True)["WER"].mean()
        prosody_cost = normalized_cost(scored["Model"].map(prosody_wer))
        scored["Decision score"] = 0.60 * wer_cost + 0.25 * prosody_cost + 0.15 * rtf_cost
        rationale = "prioritizes intelligibility overall and on prosody-heavy passages, with efficiency as a tie-breaker"
        weights = "Weights: 60% WER, 25% prosody/punctuation WER, 15% real-time factor"
    else:
        scored["Decision score"] = 0.50 * wer_cost + 0.30 * latency_cost + 0.20 * rtf_cost
        rationale = "balances intelligibility, synthesis time, and synthesis efficiency"
        weights = "Weights: 50% WER, 30% latency, 20% real-time factor"
    winner = scored.sort_values("Decision score").iloc[0]
    if detailed["WER"].dropna().empty:
        rationale += "; WER is unavailable, so this is a performance-only provisional recommendation"
    return str(winner["Model"]), rationale, scored.sort_values("Decision score"), weights


def decision_table(scored_models: pd.DataFrame) -> str:
    header = "<div class='decision-row decision-head'><div>Rank</div><div>Model</div><div>Score</div><div>WER</div><div>Latency</div><div>RTF</div></div>"
    rows = []
    for rank, (_, row) in enumerate(scored_models.iterrows(), start=1):
        badge_class = "decision-badge decision-badge-win" if rank == 1 else "decision-badge"
        rows.append(
            "<div class='decision-row decision-body'>"
            f"<div><span class='{badge_class}'>#{rank}</span></div>"
            f"<div class='decision-model'>{html.escape(str(row['Model']))}</div>"
            f"<div class='decision-value'>{row['Decision score']:.3f}</div>"
            f"<div class='decision-value'>{row['WER'] * 100:.1f}%</div>"
            f"<div class='decision-value'>{row['Latency (s)']:.2f}s</div>"
            f"<div class='decision-value'>{row['Real-time factor']:.2f}x</div>"
            "</div>"
        )
    return f"<div class='decision-table'>{header}{''.join(rows)}</div>"


def audio_for(record: EvaluationRecord) -> bytes | None:
    path = record.resolved_audio_path(ROOT)
    return path.read_bytes() if path and path.exists() else None


st.set_page_config(page_title="TTS Evaluation Arena", page_icon=None, layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
    :root { --bg: #090A0A; --surface: #151515; --surface-raised: #202020; --line: #3A3A3A; --text: #F5F5F3; --muted: #BDBDBA; --accent: #F2F2F0; }
    .stApp { background: var(--bg); color: var(--text); }
    [data-testid="stSidebar"] { background: #101010; border-right: 1px solid var(--line); }
    .block-container { max-width: 1440px; padding-top: 2.25rem; }
    h1, h2, h3, p, li { color: var(--text); }
    h1, h2, h3 { letter-spacing: -0.035em; }
    .eyebrow { color: var(--accent); display: block; min-height: 1.65rem; overflow: visible; padding-top: .2rem; font: 650 0.73rem/1.65rem ui-monospace, SFMono-Regular, Menlo, monospace; letter-spacing: .11em; text-transform: uppercase; }
    .intro { color: var(--muted); font-size: 1.05rem; max-width: 720px; line-height: 1.6; }
    .model-label { font: 650 .77rem/1.5rem ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--accent); text-transform: uppercase; letter-spacing: .08em; }
    div[data-testid="stMetricValue"] { color: var(--text); font-size: 1.75rem; }
    div[data-testid="stMetricLabel"] p, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
    .transcript { color: var(--text); padding: 1rem 0; border-top: 1px solid var(--line); line-height: 1.6; }
    .expected { color: var(--text); font-size: 1.06rem; line-height: 1.65; }
    .muted { color: var(--muted); }
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span { color: var(--text); }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="base-input"] { background: var(--surface-raised) !important; border-color: #565656 !important; color: var(--text) !important; }
    [data-baseweb="select"] *, [data-baseweb="input"] input, [data-baseweb="base-input"] input { color: var(--text) !important; }
    [data-baseweb="tag"] { background: #2A2A2A !important; border-color: #565656 !important; }
    [data-baseweb="tag"] span { color: var(--text) !important; }
    [data-testid="stExpander"] { border: 1px solid var(--line); background: var(--surface); }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color: var(--text) !important; }
    [data-testid="stTabs"] [role="tab"] { color: var(--muted); font-weight: 650; }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] { color: var(--text); border-bottom-color: var(--accent); }
    .stButton button, [data-testid="stDownloadButton"] button { border-radius: 6px; border: 1px solid #858583; background: #282828; color: #F5F5F3; font-weight: 750; transition: transform .2s cubic-bezier(.16, 1, .3, 1), background .2s cubic-bezier(.16, 1, .3, 1); }
    .stButton button:hover, [data-testid="stDownloadButton"] button:hover { background: #393939; border-color: #F2F2F0; }
    .stButton button:active, [data-testid="stDownloadButton"] button:active { transform: translateY(1px); }
    .stButton button:disabled { background: #202020 !important; border-color: #70706E !important; color: #F5F5F3 !important; opacity: 1 !important; cursor: not-allowed; }
    [data-testid="stDataFrame"], [data-testid="stAudio"] { border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
    .decision-table { border: 1px solid var(--line); border-radius: 6px; overflow: hidden; margin: .75rem 0 1rem; }
    .decision-row { display: grid; grid-template-columns: .7fr 1.6fr 1fr 1fr 1fr 1fr; gap: .75rem; align-items: center; padding: .85rem 1rem; border-top: 1px solid var(--line); }
    .decision-row:first-child { border-top: 0; }
    .decision-head { background: #202020; color: var(--muted); font: 700 .72rem/1.2rem ui-monospace, SFMono-Regular, Menlo, monospace; letter-spacing: .08em; text-transform: uppercase; }
    .decision-body { background: #151515; color: var(--text); }
    .decision-model { font-weight: 750; }
    .decision-value { font-variant-numeric: tabular-nums; }
    .decision-badge { display: inline-flex; align-items: center; justify-content: center; min-width: 2.2rem; padding: .2rem .5rem; border-radius: 999px; background: #2A2A2A; border: 1px solid #565656; color: var(--text); font-weight: 800; }
    .decision-badge-win { background: #F2F2F0; border-color: #F2F2F0; color: #090A0A; }
    [data-testid="stAlert"] { background: #1A1A1A !important; border: 1px solid #505050; }
    [data-testid="stAlert"] *, [data-testid="stAlert"] p { color: var(--text) !important; }
    [data-testid="stAlert"] svg { fill: #D6D6D3 !important; }
    hr { border-color: var(--line); }
</style>
""", unsafe_allow_html=True)

prompts = load_prompts()
adapters = available_adapters()
asr = default_asr()

with st.sidebar:
    st.markdown("<div class='eyebrow'>Benchmark configuration</div>", unsafe_allow_html=True)
    st.subheader("Evaluation set")
    categories = sorted({prompt.category for prompt in prompts})
    selected_categories = st.multiselect("Prompt categories", categories, default=categories, help="Every selected prompt is synthesized once per model.")
    chosen_prompts = [prompt for prompt in prompts if prompt.category in selected_categories]
    st.caption(f"{len(chosen_prompts)} standardized prompts selected")

    st.subheader("Model pair")
    configured = {key: adapter for key, adapter in adapters.items() if adapter.configured}
    if len(configured) < 2:
        st.error("Two usable TTS adapters are required. On macOS, ensure system voices and `afconvert` are available.")
    model_keys = list(configured) or list(adapters)
    first_key = st.selectbox("Model A", model_keys, format_func=lambda key: adapters[key].label)
    second_default = 1 if len(model_keys) > 1 else 0
    second_key = st.selectbox("Model B", model_keys, index=second_default, format_func=lambda key: adapters[key].label)

    def settings_for(key: str, position: str) -> VoiceSettings:
        adapter = adapters[key]
        with st.expander(f"{position} settings", expanded=False):
            default_voice = getattr(adapter, "default_voice", "default")
            voice = st.text_input("Voice", value=default_voice, key=f"voice-{position}")
            speed = st.slider("Speed", min_value=0.5, max_value=2.0, value=1.0, step=0.05, key=f"speed-{position}")
            model = st.text_input("Engine", value="macOS say", key=f"model-{position}")
        return VoiceSettings(voice=voice, speed=speed, model=model)

    first_settings = settings_for(first_key, "Model A")
    second_settings = settings_for(second_key, "Model B")
    st.divider()
    st.caption("ASR: local faster-whisper (base.en)" if asr.configured else "ASR: local faster-whisper is not installed.")
    run_disabled = not chosen_prompts or len(configured) < 2 or not asr.configured
    run_clicked = st.button("Run benchmark", width="stretch", disabled=run_disabled)
    if run_disabled:
        st.caption("Select a prompt category, configure two system voices, and install local ASR to enable the benchmark.")

if run_clicked:
    if first_key == second_key:
        st.warning("Choose two distinct models before running the arena.")
    else:
        with st.spinner(f"Synthesizing {len(chosen_prompts)} prompts across two models..."):
            run_id, records = evaluate_run(
                STORE,
                chosen_prompts,
                [(adapters[first_key], first_settings), (adapters[second_key], second_settings)],
                asr,
            )
        st.session_state["active_run"] = run_id
        st.success(f"Saved run {run_id}. {len(records)} model–prompt results are ready to inspect.")

run_ids = measured_run_ids()
if "active_run" not in st.session_state and run_ids:
    st.session_state["active_run"] = run_ids[0]

st.markdown("<div class='eyebrow'>Reproducible evaluation</div>", unsafe_allow_html=True)
st.title("TTS Model Evaluation Arena")
st.markdown("<p class='intro'>Generate the same speech prompts, listen for failure modes, and make an explicit model-selection decision from intelligibility and performance evidence.</p>", unsafe_allow_html=True)
st.caption("Starter suite: [Trelis Tricky TTS (MIT)](https://huggingface.co/datasets/Trelis/tricky-tts-public) — imported symbol, abbreviation, proper-noun, and prosody stress tests.")

if not run_ids:
    st.info("Configure the two system voices, then run the local starter set. The first benchmark downloads the local Whisper model; results, audio, settings, and transcripts are written to `runs/`.")
    st.stop()

active_run = st.selectbox("Saved benchmark run", run_ids, index=run_ids.index(st.session_state["active_run"]) if st.session_state["active_run"] in run_ids else 0)
st.session_state["active_run"] = active_run
records = STORE.load_records(active_run)
df = record_frame(records)
if df.empty:
    st.warning("This run has no records.")
    st.stop()

failures = df[df["Error"].notna()]
if not failures.empty:
    st.error(f"{len(failures)} synthesis jobs failed. Open the records table to inspect the error messages.")

successful = df[df["Error"].isna()].copy()
summary = successful.groupby("Model", as_index=False).agg({"WER": "mean", "Latency (s)": "mean", "Real-time factor": "mean", "Audio duration (s)": "mean"})
arena_tab, dashboard_tab, records_tab = st.tabs(["Arena", "Decision Dashboard", "Evidence log"])
with arena_tab:
    prompt_options = successful.drop_duplicates("Prompt").sort_values("Prompt")
    selected_id = st.selectbox("Compare prompt", prompt_options["Prompt"].tolist(), format_func=lambda prompt_id: f"{prompt_id} — {prompt_options.loc[prompt_options['Prompt'] == prompt_id, 'Category'].iloc[0]}")
    compared = successful[successful["Prompt"] == selected_id].sort_values("Model")
    expected = compared["Expected text"].iloc[0]
    st.markdown("<div class='eyebrow'>Expected text</div>", unsafe_allow_html=True)
    st.markdown(f"<p class='expected'>{expected}</p>", unsafe_allow_html=True)
    columns = st.columns(len(compared))
    for column, (_, row) in zip(columns, compared.iterrows()):
        source_record = next(record for record in records if record.prompt_id == row["Prompt"] and record.model_id == row["Model ID"])
        with column:
            st.markdown(f"<div class='model-label'>{row['Model']}</div>", unsafe_allow_html=True)
            clip = audio_for(source_record)
            if clip:
                st.audio(clip, format="audio/wav" if str(row["Audio path"]).endswith(".wav") else "audio/mpeg")
            else:
                st.warning("Audio artifact is missing.")
            word_count = len(normalize_text(expected))
            accuracy = None if pd.isna(row["WER"]) else 1 - float(row["WER"])
            m1, m2, m3 = st.columns(3)
            m1.metric("WER", percentage(row["WER"]))
            m2.metric("Word accuracy", percentage(accuracy))
            m3.metric("Latency", metric(row["Latency (s)"], "s"))
            m4, m5, m6 = st.columns(3)
            m4.metric("RTF", metric(row["Real-time factor"], "×"))
            m5.metric("Duration", metric(row["Audio duration (s)"], "s"))
            m6.metric("Reference words", str(word_count))
            st.markdown(f"<div class='transcript'><strong>ASR transcription</strong><br><span class='muted'>{row['ASR transcript'] if pd.notna(row['ASR transcript']) else 'No ASR backend was configured for this run.'}</span></div>", unsafe_allow_html=True)

with dashboard_tab:
    if summary.empty:
        st.info("No successful outputs to aggregate yet.")
    else:
        st.markdown("<div class='eyebrow'>Model selection</div>", unsafe_allow_html=True)
        st.subheader("Recommendation by deployment goal")
        use_case = st.selectbox("Optimize selection for", ["Voice assistant", "Audiobook", "Balanced deployment"])
        winner, rationale, scored_models, weights = recommendation(summary, successful, use_case)
        st.success(f"Recommended: {winner}. The decision score {rationale}.")
        st.caption(weights)
        st.caption("Lower decision score is better. The raw evidence stays visible below so the recommendation is not a black box.")

        st.markdown(decision_table(scored_models), unsafe_allow_html=True)

        st.subheader("Model scorecard")
        metrics = st.columns(len(summary))
        for column, (_, row) in zip(metrics, summary.iterrows()):
            with column:
                st.markdown(f"<div class='model-label'>{row['Model']}</div>", unsafe_allow_html=True)
                st.metric("Mean latency", metric(row["Latency (s)"], "s"))
                st.caption(f"WER {percentage(row['WER'])} · RTF {metric(row['Real-time factor'], '×')}")

        st.subheader("Decision trade-off: speed versus intelligibility")
        chart_frame = summary.dropna(subset=["Latency (s)"]).copy()
        if chart_frame["WER"].dropna().empty:
            chart = px.scatter(chart_frame, x="Latency (s)", y="Real-time factor", color="Model", text="Model", size="Audio duration (s)", size_max=32,
                               labels={"Real-time factor": "Mean real-time factor"}, color_discrete_sequence=["#F2F2F0", "#9A9A97"])
            st.caption("WER is not plotted because this run did not have an ASR backend; this view compares performance only.")
        else:
            chart_frame["WER display"] = chart_frame["WER"] * 100
            chart = px.scatter(chart_frame, x="Latency (s)", y="WER display", color="Model", text="Model", size="Audio duration (s)", size_max=32,
                               labels={"WER display": "Mean WER (%)"}, color_discrete_sequence=["#F2F2F0", "#9A9A97"])
        chart.update_traces(textposition="top center")
        chart.update_layout(height=380, paper_bgcolor="#090A0A", plot_bgcolor="#090A0A", legend_title_text="", font_color="#F5F5F3", xaxis_gridcolor="#3A3A3A", yaxis_gridcolor="#3A3A3A")
        st.plotly_chart(chart, width="stretch", config=PLOT_CONFIG)

        st.subheader("Risk map by prompt category")
        category = successful.groupby(["Category", "Model"], as_index=False)["WER"].mean().dropna()
        if category.empty:
            st.info("Configure ASR to populate the WER failure map. Performance metrics are still available above.")
        else:
            failure_matrix = category.pivot(index="Model", columns="Category", values="WER") * 100
            failure_map = px.imshow(
                failure_matrix,
                text_auto=".1f",
                aspect="auto",
                color_continuous_scale=["#1B1B1B", "#F2F2F0"],
                labels={"x": "Prompt category", "y": "Model", "color": "Mean WER (%)"},
            )
            failure_map.update_traces(texttemplate="%{z:.1f}%", hovertemplate="Model: %{y}<br>Category: %{x}<br>Mean WER: %{z:.1f}%<extra></extra>")
            failure_map.update_layout(height=320, paper_bgcolor="#090A0A", plot_bgcolor="#090A0A", font_color="#F5F5F3", xaxis_gridcolor="#3A3A3A", yaxis_gridcolor="#3A3A3A")
            st.plotly_chart(failure_map, width="stretch", config=PLOT_CONFIG)

with records_tab:
    st.caption("Each row links a prompt, model settings, timing, audio artifact, ASR output, and error state. This is the audit trail behind the arena.")
    st.dataframe(df.drop(columns=["Audio path"]), width="stretch", hide_index=True)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download results CSV", data=csv, file_name=f"{active_run}-results.csv", mime="text/csv")

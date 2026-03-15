import streamlit as st
from transformers import pipeline
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime

st.set_page_config(
    page_title="SentiScan",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 700; color: #065A82; }
    .subtitle   { font-size: 1rem; color: #6c757d; margin-bottom: 1.5rem; }
    .metric-card {
        background: #f8f9fa; border-radius: 12px;
        padding: 1rem 1.2rem; border-left: 4px solid #065A82;
    }
    .pos-badge  { background:#d4edda; color:#155724; padding:4px 12px; border-radius:20px; font-weight:600; }
    .neg-badge  { background:#f8d7da; color:#721c24; padding:4px 12px; border-radius:20px; font-weight:600; }
    .neu-badge  { background:#fff3cd; color:#856404; padding:4px 12px; border-radius:20px; font-weight:600; }
    .stButton>button { background:#065A82; color:white; border-radius:8px; border:none; font-weight:600; }
    .stButton>button:hover { background:#1C7293; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

def get_sentiment_label(label, score):
    if label == "POSITIVE" and score > 0.85:
        return "POSITIVE", "pos-badge"
    elif label == "NEGATIVE" and score > 0.85:
        return "NEGATIVE", "neg-badge"
    else:
        return "NEUTRAL", "neu-badge"

def make_wordcloud(texts, sentiment_filter, df):
    filtered = df[df["Sentiment"] == sentiment_filter]["Text"].tolist()
    if not filtered:
        return None
    text = " ".join(filtered)
    color = "#065A82" if sentiment_filter == "POSITIVE" else "#c0392b" if sentiment_filter == "NEGATIVE" else "#f39c12"
    wc = WordCloud(width=600, height=300, background_color="white",
                   colormap="Blues" if sentiment_filter=="POSITIVE" else "Reds" if sentiment_filter=="NEGATIVE" else "YlOrBr",
                   max_words=60).generate(text)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    buf = io.BytesIO()
    plt.tight_layout(pad=0)
    fig.savefig(buf, format="png", dpi=120)
    plt.close()
    buf.seek(0)
    return buf

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    confidence_threshold = st.slider("Confidence threshold", 0.5, 1.0, 0.7, 0.05)
    show_confidence = st.checkbox("Show confidence scores", True)
    st.markdown("---")
    st.markdown("### About SentiScan")
    st.markdown("""
    **SentiScan** uses *DistilBERT*, a transformer-based NLP model trained on SST-2 dataset.
    - Model accuracy: ~97%
    - Languages: English
    - Built with HuggingFace + Streamlit
    """)

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🧠 SentiScan</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered Sentiment Analysis Dashboard — powered by DistilBERT</div>', unsafe_allow_html=True)

classifier = load_model()

tab1, tab2, tab3 = st.tabs(["✏️ Single Analysis", "📂 Bulk / CSV Analysis", "📊 History"])

if "history" not in st.session_state:
    st.session_state.history = []

# ─── Tab 1: Single ─────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Analyze a single text")
    user_input = st.text_area("Enter your text:", height=130,
        placeholder="Type a product review, tweet, feedback, or any English text...")
    col1, col2 = st.columns([1, 5])
    with col1:
        analyse_btn = st.button("🔍 Analyse", use_container_width=True)

    if analyse_btn and user_input.strip():
        with st.spinner("Analysing..."):
            result = classifier(user_input[:512])[0]
            label, badge = get_sentiment_label(result["label"], result["score"])
            score_pct = round(result["score"] * 100, 1)

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Sentiment", label)
        with c2:
            st.metric("Confidence", f"{score_pct}%")
        with c3:
            st.metric("Characters", len(user_input))

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score_pct,
            title={"text": "Confidence Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#065A82" if label=="POSITIVE" else "#c0392b" if label=="NEGATIVE" else "#f39c12"},
                "steps": [
                    {"range": [0, 50], "color": "#f8f9fa"},
                    {"range": [50, 80], "color": "#e9ecef"},
                    {"range": [80, 100], "color": "#dee2e6"}
                ]
            }
        ))
        fig.update_layout(height=250, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

        st.session_state.history.append({
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Text": user_input[:80] + ("..." if len(user_input)>80 else ""),
            "Sentiment": label,
            "Confidence": f"{score_pct}%"
        })

# ─── Tab 2: Bulk ───────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Bulk Analysis")
    input_mode = st.radio("Input mode", ["Paste text (one per line)", "Upload CSV"], horizontal=True)
    df_result = None

    if input_mode == "Paste text (one per line)":
        bulk_text = st.text_area("One sentence per line:", height=150,
            placeholder="Great product, love it!\nTerrible experience, never again.\nIt was okay, nothing special.")
        if st.button("🚀 Analyse All"):
            lines = [l.strip() for l in bulk_text.split("\n") if l.strip()]
            if lines:
                with st.spinner(f"Analysing {len(lines)} texts..."):
                    results = classifier(lines)
                labels = [get_sentiment_label(r["label"], r["score"])[0] for r in results]
                scores = [round(r["score"]*100, 1) for r in results]
                df_result = pd.DataFrame({"Text": lines, "Sentiment": labels, "Confidence (%)": scores})

    else:
        uploaded = st.file_uploader("Upload CSV (must have a 'text' column)", type=["csv"])
        if uploaded and st.button("🚀 Analyse CSV"):
            df_in = pd.read_csv(uploaded)
            col_name = next((c for c in df_in.columns if "text" in c.lower()), df_in.columns[0])
            texts = df_in[col_name].dropna().astype(str).tolist()
            with st.spinner(f"Analysing {len(texts)} rows..."):
                results = classifier(texts[:500])
            labels = [get_sentiment_label(r["label"], r["score"])[0] for r in results]
            scores = [round(r["score"]*100, 1) for r in results]
            df_result = pd.DataFrame({"Text": texts[:500], "Sentiment": labels, "Confidence (%)": scores})

    if df_result is not None and not df_result.empty:
        st.markdown("---")
        counts = df_result["Sentiment"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total", len(df_result))
        c2.metric("Positive", counts.get("POSITIVE", 0))
        c3.metric("Negative", counts.get("NEGATIVE", 0))
        c4.metric("Neutral",  counts.get("NEUTRAL", 0))

        col_a, col_b = st.columns(2)
        with col_a:
            fig_pie = px.pie(df_result, names="Sentiment",
                color="Sentiment",
                color_discrete_map={"POSITIVE":"#065A82","NEGATIVE":"#c0392b","NEUTRAL":"#f39c12"},
                title="Sentiment Distribution")
            st.plotly_chart(fig_pie, use_container_width=True)
        with col_b:
            fig_bar = px.histogram(df_result, x="Confidence (%)", color="Sentiment",
                color_discrete_map={"POSITIVE":"#065A82","NEGATIVE":"#c0392b","NEUTRAL":"#f39c12"},
                title="Confidence Distribution", nbins=20)
            st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("Results Table")
        st.dataframe(df_result, use_container_width=True, height=300)

        csv_out = df_result.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Results CSV", csv_out, "sentiscan_results.csv", "text/csv")

        st.subheader("Word Clouds")
        wc1, wc2 = st.columns(2)
        with wc1:
            st.markdown("**Positive texts**")
            buf = make_wordcloud(None, "POSITIVE", df_result)
            if buf: st.image(buf)
            else: st.info("No positive texts found.")
        with wc2:
            st.markdown("**Negative texts**")
            buf = make_wordcloud(None, "NEGATIVE", df_result)
            if buf: st.image(buf)
            else: st.info("No negative texts found.")

# ─── Tab 3: History ────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Session History")
    if st.session_state.history:
        df_hist = pd.DataFrame(st.session_state.history)
        st.dataframe(df_hist, use_container_width=True)
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No analyses yet. Go to the Single Analysis tab to get started!")

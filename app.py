import html
import json
import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

from sklearn.metrics import accuracy_score, f1_score
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from preprocessing import clean_text


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
SAMPLE_DIR = BASE_DIR / "samples"

MODELS = {
    "Linear SVC (Calibrated)": "linear_svc_calibrated.joblib",
    "Linear SVC": "linear_svc.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Multinomial NB": "multinomial_nb.joblib",
    "K-Nearest Neighbors": "k-nearest_neighbors.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "DistilBERT": None
}

# random forest and distilbert is too big for github (more than 100 MB),
# so I upload them to hugging face. if the file is not in the models folder,
# the app will download it from this repo (change it if the username is different)
HF_REPO = "CVerrell/news-lens-models"
HF_MODELS = ["random_forest.joblib", "distilbert-agnews"]

MAX_LENGTH = 128  # must be same with the distilbert notebook
DEFAULT_THRESHOLD = 0.70  # only used if the model dont have threshold from validation
MAX_BATCH_ROWS = 5000
DISTILBERT_BATCH_SIZE = 32

CATEGORIES = ["World", "Sports", "Business", "Sci/Tech"]

# I pick colors that not too bright so it look like printed newspaper
CATEGORY_COLORS = {
    "World": "#2C5F8D",
    "Sports": "#2E7D4F",
    "Business": "#B7791F",
    "Sci/Tech": "#6B4C9A",
}

STATUS_COLORS = {
    "AUTO-FILED": "#2E7D4F",
    "EDITOR REVIEW": "#A4262C",
    "NO SCORE": "#7A7468",
}

# people can write the label in many ways, so I map all of them to the desk name
LABEL_ALIASES = {
    "0": "World", "world": "World",
    "1": "Sports", "sports": "Sports", "sport": "Sports",
    "2": "Business", "business": "Business",
    "3": "Sci/Tech", "sci/tech": "Sci/Tech", "scitech": "Sci/Tech", "sci-tech": "Sci/Tech",
    "science and technology": "Sci/Tech", "science & technology": "Sci/Tech",
}

EXAMPLES = {
    "Sports": "The team secured a dramatic victory after scoring "
              "a last-minute goal in the championship final.",
    "World": "World leaders gathered for an international summit "
             "to discuss global security and climate change.",
    "Business": "The stock market rose sharply as major technology "
                "companies reported stronger quarterly earnings.",
    "Sci/Tech": "Scientists have developed a new artificial intelligence "
                "system that can improve medical diagnosis.",
}

st.set_page_config(page_title="NewsLens", page_icon="📰", layout="wide")

# main colors and fonts is set in .streamlit/config.toml
# I add this css because streamlit dont have a newspaper style by default
st.markdown("""
<style>
.block-container {max-width: 1150px; padding-top: 2.5rem;}

/* masthead */
.masthead-top {display: flex; justify-content: space-between; font-size: 12px;
    text-transform: uppercase; letter-spacing: 1px; color: #6B6458;
    border-bottom: 1px solid #1E1E1E; padding-bottom: 4px;}
.masthead-row {display: grid; grid-template-columns: minmax(0, 150px) 1fr minmax(0, 150px);
    align-items: center; gap: 12px; margin-top: 8px;}
.ear {border: 1px solid #1E1E1E; padding: 6px 8px; font-size: 11px; line-height: 1.35; text-align: center;}
.ear b {display: block; font-family: Georgia, serif; font-size: 17px;}
.masthead-title {font-family: Georgia, serif; font-size: clamp(40px, 5.5vw, 72px); font-weight: bold;
    text-align: center; line-height: 1.05;}
.masthead-tagline {font-family: Georgia, serif; font-style: italic; text-align: center;
    color: #4A453D; margin-top: 4px;}
.section-bar {display: flex; justify-content: center; gap: 28px; border-top: 3px double #1E1E1E;
    border-bottom: 1px solid #1E1E1E; padding: 5px 0; margin: 10px 0 18px 0;
    font-size: 12px; font-weight: bold; letter-spacing: 2px; text-transform: uppercase;}
.section-bar span::before {content: "\\25A0"; margin-right: 6px; color: var(--c);}

/* news in brief part, 4 columns with line in between like real newspaper */
.page-heading {font-family: Georgia, serif; font-size: 26px; font-weight: bold;
    border-bottom: 1px solid #1E1E1E; margin-top: 8px;}
.page-heading small {font-family: sans-serif; font-size: 12px; font-weight: normal; color: #6B6458;
    float: right; margin-top: 12px;}
.brief-grid {display: grid; grid-template-columns: repeat(4, 1fr); margin-top: 10px;}
.brief-col {padding: 0 14px; border-left: 1px solid #D8D1C4;}
.brief-col:first-child {padding-left: 0; border-left: none;}
.brief-col:last-child {padding-right: 0;}
.brief-desk {font-size: 12px; font-weight: bold; letter-spacing: 2px; text-transform: uppercase;
    border-bottom: 3px solid; padding-bottom: 3px; margin-bottom: 8px;}
.brief {font-family: Georgia, serif; font-size: 14px; line-height: 1.45; border-bottom: 1px solid #E3DDD1; padding-bottom: 8px; margin-bottom: 10px;}
.brief b {font-size: 15px;}
.brief-meta {font-family: sans-serif; font-size: 11px; color: #6B6458; margin-top: 4px; text-align: left;}
.brief-meta .wrong {color: #A4262C; font-weight: bold;}

/* batch tab */
.notice {border: 1px solid #1E1E1E; padding: 10px 14px; font-size: 14px; line-height: 1.5;}
.notice-title {font-family: Georgia, serif; font-weight: bold; font-size: 16px; text-align: center;
    border-bottom: 1px solid #1E1E1E; padding-bottom: 4px; margin-bottom: 6px;}
.big-headline {font-family: Georgia, serif; font-size: 38px; font-weight: bold; line-height: 1.15;
    margin-top: 10px;}
.deck {font-family: Georgia, serif; font-style: italic; font-size: 17px; color: #4A453D;
    border-bottom: 1px solid #1E1E1E; padding-bottom: 10px; margin-bottom: 14px;}
.tally {display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px;}
.tally div {border-top: 4px solid; padding-top: 4px; font-size: 12px; font-weight: bold;
    letter-spacing: 1.5px; text-transform: uppercase;}
.tally b {display: block; font-family: Georgia, serif; font-size: 34px; letter-spacing: 0;}
.route-bar {display: flex; height: 22px; margin: 16px 0 4px 0; border: 1px solid #1E1E1E;}
.route-bar div {color: white; font-size: 12px; font-weight: bold; padding: 2px 6px; white-space: nowrap;
    overflow: hidden;}
.brief-flow {column-count: 3; column-gap: 28px; column-rule: 1px solid #D8D1C4; margin-top: 10px;}
.brief-flow .brief {break-inside: avoid;}

/* model comparison tab, I make it like the standings table in sports page */
.league {width: 100%; border-collapse: collapse; font-size: 14px;}
.league th {text-align: right; font-size: 11px; text-transform: uppercase; letter-spacing: 1px;
    color: #6B6458; border-bottom: 2px solid #1E1E1E; padding: 4px 6px; white-space: nowrap;}
.league td {text-align: right; padding: 6px; border-bottom: 1px solid #E3DDD1;
    font-family: Georgia, serif; white-space: nowrap;}
.league th:nth-child(-n+2), .league td:nth-child(-n+2) {text-align: left;}
.league tr.selected td {background: #F1E3DC; font-weight: bold;}
.league td.rank {font-weight: bold; width: 28px;}
.numbers-box {border-top: 4px solid #1E1E1E; border-bottom: 1px solid #1E1E1E; padding: 6px 0;}
.numbers-box .kicker {margin-bottom: 4px;}
.number-item {border-bottom: 1px dotted #B9B1A3; padding: 6px 0; font-size: 13px;}
.number-item:last-child {border-bottom: none;}
.number-item b {display: block; font-family: Georgia, serif; font-size: 24px;}

/* big first letter (drop cap) for the article */
.clipping {font-family: Georgia, serif; font-size: 16px; line-height: 1.5; margin-top: 12px;}
.clipping::first-letter {float: left; font-size: 52px; line-height: 0.9; padding: 4px 6px 0 0; font-weight: bold;}

.kicker {font-size: 12px; text-transform: uppercase; letter-spacing: 1.5px; color: #6B6458;}
.desk-name {font-family: Georgia, serif; font-size: 44px; font-weight: bold; line-height: 1.15;}
.stamp {display: inline-block; border: 2px solid; padding: 3px 10px; margin-top: 8px;
    font-weight: bold; letter-spacing: 2px; font-size: 14px;}
.article-quote {font-family: Georgia, serif; font-size: 17px; border-left: 3px solid #D8D1C4;
    padding-left: 14px; margin-top: 14px; color: #3A362F;}

[data-testid="stMetric"] {border-top: 2px solid #1E1E1E; padding-top: 6px;}
[data-testid="stMetricValue"] {font-family: Georgia, serif;}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {font-size: 1.6rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_vectorizer():
    return joblib.load(MODEL_DIR / "vectorizer.joblib")


@st.cache_resource(show_spinner="Loading the model (first time can be slow)...")
def load_model(filename):
    path = MODEL_DIR / filename
    if not path.exists() and filename in HF_MODELS and HF_REPO:
        # not in the folder (for example when deployed), so download from hugging face
        path = hf_hub_download(repo_id=HF_REPO, filename=filename)
    return joblib.load(path)


@st.cache_resource
def load_label_mapping():
    with open(MODEL_DIR / "label_mapping.json", "r") as file:
        mapping = json.load(file)
    # json save the keys as string, so I change it back to int
    return {int(key): value for key, value in mapping.items()}


@st.cache_resource
def load_comparison():
    # this csv is saved from my notebook after evaluation
    for folder in [RESULTS_DIR, MODEL_DIR]:
        for filename in ["final_comparison.csv", "final_summary.csv"]:
            if (folder / filename).exists():
                return pd.read_csv(folder / filename)
    return None


@st.cache_resource
def load_thresholds():
    # every model have its own threshold, I choose it in the notebook using validation set
    # (the lowest threshold that still give >= 95% accuracy for auto-filed articles)
    table = load_comparison()
    if table is None:
        for folder in [RESULTS_DIR, MODEL_DIR]:
            if (folder / "routing_results.csv").exists():
                table = pd.read_csv(folder / "routing_results.csv")
                break

    column = "Threshold (from validation)"
    if table is None or column not in table.columns:
        return {}

    table = table.dropna(subset=[column])
    return dict(zip(table["Model"], table[column]))


@st.cache_resource(show_spinner="Loading DistilBERT (first time it download about 250 MB)...")
def load_distilbert():
    folder = MODEL_DIR / "distilbert-agnews"
    if folder.exists():
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True)
    else:
        # the model is inside the "distilbert-agnews" folder of the hugging face repo
        tokenizer = AutoTokenizer.from_pretrained(HF_REPO, subfolder="distilbert-agnews")
        model = AutoModelForSequenceClassification.from_pretrained(HF_REPO, subfolder="distilbert-agnews")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def model_is_available(name):
    # a model can be used if the file is in the models folder,
    # or if it is one of the big models that I put on hugging face
    filename = MODELS[name] or "distilbert-agnews"
    if (MODEL_DIR / filename).exists():
        return True
    return filename in HF_MODELS and HF_REPO != ""


def predict_distilbert(texts, progress=None):
    tokenizer, model, device = load_distilbert()
    all_probs = []

    # I predict per batch because if all at once the memory can be full for big csv
    for start in range(0, len(texts), DISTILBERT_BATCH_SIZE):
        batch = texts[start:start + DISTILBERT_BATCH_SIZE]
        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=MAX_LENGTH)
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            logits = model(**inputs).logits
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())

        if progress is not None:
            done = min(start + DISTILBERT_BATCH_SIZE, len(texts))
            progress(done / len(texts))

    return np.vstack(all_probs)


def predict_texts(texts, model_name, progress=None):
    label_mapping = load_label_mapping()
    # the models is trained with cleaned text, so the input must be cleaned the same way
    cleaned_texts = [clean_text(text) for text in texts]

    probs = None
    if model_name == "DistilBERT":
        probs = predict_distilbert(cleaned_texts, progress)
        predictions = probs.argmax(axis=1)
        class_ids = list(range(probs.shape[1]))
    else:
        vectorizer = load_vectorizer()
        model = load_model(MODELS[model_name])
        X = vectorizer.transform(cleaned_texts)
        predictions = model.predict(X)
        class_ids = [int(c) for c in model.classes_]
        # normal Linear SVC dont have predict_proba, thats why I also made the calibrated one
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)
        if progress is not None:
            progress(1.0)

    categories = [label_mapping[int(p)] for p in predictions]

    probabilities = None
    confidence = None
    if probs is not None:
        columns = [label_mapping[c] for c in class_ids]
        probabilities = pd.DataFrame(probs, columns=columns)
        confidence = probs.max(axis=1)

    return {
        "categories": categories,
        "confidence": confidence,
        "probabilities": probabilities,
        "cleaned_texts": cleaned_texts
    }


def classify_news(article, model_name):
    output = predict_texts([article], model_name)

    probabilities = None
    if output["probabilities"] is not None:
        probabilities = output["probabilities"].iloc[0].to_dict()

    return {
        "category": output["categories"][0],
        "original_text": article,
        "cleaned_text": output["cleaned_texts"][0],
        "probabilities": probabilities,
        "model": model_name
    }


def editorial_status(confidence, threshold):
    if confidence is None or pd.isna(confidence):
        return "NO SCORE"
    if confidence >= threshold:
        return "AUTO-FILED"
    return "EDITOR REVIEW"


def read_batch_csv(uploaded_file):
    try:
        data = pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        # sometimes csv from excel is not utf-8 so I try latin-1
        uploaded_file.seek(0)
        data = pd.read_csv(uploaded_file, encoding="latin-1")
    except pd.errors.EmptyDataError:
        raise ValueError("The CSV file is empty.")
    except pd.errors.ParserError:
        raise ValueError("Could not read the file as CSV.")

    if data.empty:
        raise ValueError("The CSV file has no rows.")

    # I make the column names lowercase so "Text" or "TEXT" can also be read
    columns = {col.strip().lower(): col for col in data.columns}

    if "text" in columns:
        texts = data[columns["text"]]
    elif "title" in columns and "description" in columns:
        title = data[columns["title"]].fillna("").astype(str)
        desc = data[columns["description"]].fillna("").astype(str)
        texts = title + " " + desc
    else:
        raise ValueError("The CSV needs a `text` column, or `title` and `description` columns.")

    texts = texts.fillna("").astype(str).str.strip()

    # skip the rows that is empty
    not_empty = texts != ""
    skipped_rows = int((~not_empty).sum())
    data = data[not_empty].reset_index(drop=True)
    texts = texts[not_empty].reset_index(drop=True)

    if data.empty:
        raise ValueError("All articles in the file are empty.")
    if len(data) > MAX_BATCH_ROWS:
        raise ValueError(f"Too many rows ({len(data):,}). Maximum is {MAX_BATCH_ROWS:,}.")

    # label column is not required, I only use it to check the accuracy
    labels = None
    if "label" in columns:
        labels = data[columns["label"]].astype(str).str.strip().str.lower().map(LABEL_ALIASES)
        if labels.isna().all():
            labels = None

    return data, texts, labels, skipped_rows


def probability_chart(probabilities, threshold=None):
    chart_data = pd.DataFrame({
        "Category": list(probabilities.keys()),
        "Score": [value * 100 for value in probabilities.values()]
    })
    chart_data = chart_data.sort_values("Score", ascending=False)

    color_scale = alt.Scale(domain=list(CATEGORY_COLORS), range=list(CATEGORY_COLORS.values()))
    bars = alt.Chart(chart_data).mark_bar(height=22).encode(
        x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 100]), title="Probability (%)"),
        y=alt.Y("Category:N", sort=list(chart_data["Category"]), title=None),
        color=alt.Color("Category:N", scale=color_scale, legend=None),
        tooltip=["Category", alt.Tooltip("Score:Q", format=".2f")]
    )
    numbers = bars.mark_text(align="left", dx=4).encode(
        text=alt.Text("Score:Q", format=".1f"), color=alt.value("#1E1E1E")
    )
    chart = bars + numbers

    # dashed line so user can see where is the threshold
    if threshold is not None:
        line = alt.Chart(pd.DataFrame({"x": [threshold * 100]})).mark_rule(
            strokeDash=[4, 4], color="#1E1E1E"
        ).encode(x="x:Q")
        chart = chart + line

    return chart.properties(height=190)


def routing_chart(comparison):
    # I want to show the trade-off, more auto-filed articles vs the accuracy of it
    data = comparison.dropna(subset=["Test Coverage"])
    points = alt.Chart(data).mark_circle(size=120, color="#A4262C").encode(
        x=alt.X("Test Coverage:Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="%"),
                title="Articles auto-filed (test)"),
        y=alt.Y("Test Auto-filed Accuracy:Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="%"),
                title="Accuracy of auto-filed articles"),
        tooltip=["Model", "Threshold (from validation)",
                 alt.Tooltip("Test Coverage:Q", format=".1%"),
                 alt.Tooltip("Test Auto-filed Accuracy:Q", format=".1%")]
    )
    names = points.mark_text(align="left", dx=8, fontSize=12, color="#1E1E1E").encode(text="Model:N")
    return (points + names).properties(height=320)


def confusion_chart(true_labels, predicted_labels):
    table = pd.crosstab(
        pd.Categorical(true_labels, categories=CATEGORIES),
        pd.Categorical(predicted_labels, categories=CATEGORIES),
        dropna=False
    )
    # altair need long format data, so I use stack()
    table = table.stack().reset_index()
    table.columns = ["Actual", "Predicted", "Articles"]

    base = alt.Chart(table).encode(
        x=alt.X("Predicted:N", sort=CATEGORIES),
        y=alt.Y("Actual:N", sort=CATEGORIES)
    )
    heatmap = base.mark_rect().encode(
        color=alt.Color("Articles:Q", scale=alt.Scale(range=["#F6F2EA", "#2C5F8D"]), legend=None),
        tooltip=["Actual", "Predicted", "Articles"]
    )
    # if the cell is dark the number is not visible, so I make it white
    half = table["Articles"].max() / 2
    numbers = base.mark_text(fontSize=14).encode(
        text="Articles:Q",
        color=alt.condition(f"datum.Articles > {half}", alt.value("white"), alt.value("#1E1E1E"))
    )
    return (heatmap + numbers).properties(height=300, title="Confusion Matrix")


def show_model_error(error):
    if isinstance(error, FileNotFoundError):
        st.error(f"Model file not found: {Path(str(error.filename)).name}. Check the models folder.")
    elif "huggingface" in str(error).lower():
        st.error(f"Could not download the model from Hugging Face ({HF_REPO}). "
                 "Check if the repo name is correct and the repo is public.")
    else:
        st.error(f"Error: {error}")


def readable(text):
    # this is only for showing the text, I dont use clean_text here because it make everything lowercase
    text = text.replace("#39;", "'").replace("\\", " ")
    # remove tags like "(Reuters)" or "AP - " because it look messy
    text = re.sub(r"\((Reuters|AP|AFP)\)|\b(Reuters|AP|AFP) -", " ", text)
    return " ".join(html.unescape(text).split())


def lead_and_body(text, lead_words=5, max_words=40):
    # like "news in brief" in newspaper, first few words is bold then the rest
    words = readable(text).split()
    lead = " ".join(words[:lead_words])
    body = " ".join(words[lead_words:max_words])
    if len(words) > max_words:
        body += " ..."
    return html.escape(lead), html.escape(body)


@st.cache_data(show_spinner="Preparing the front page...")
def front_page(model_name, per_desk=2):
    # I use the sample csv (it have true label) and take 2 articles for each desk
    path = SAMPLE_DIR / "sample_batch_labeled.csv"
    if not path.exists():
        return None
    data = pd.read_csv(path)
    output = predict_texts(data["text"].tolist(), model_name)
    data["Predicted"] = output["categories"]
    data["Confidence"] = output["confidence"] if output["confidence"] is not None else np.nan
    data = data.sort_values("Confidence", ascending=False)
    return {desk: data[data["Predicted"] == desk].head(per_desk) for desk in CATEGORIES}


def front_page_html(stories, threshold):
    columns = ""
    for desk in CATEGORIES:
        color = CATEGORY_COLORS[desk]
        items = ""
        for _, row in stories[desk].iterrows():
            lead, body = lead_and_body(row["text"])
            if pd.isna(row["Confidence"]):
                meta = "no confidence score"
            else:
                status = editorial_status(row["Confidence"], threshold).lower()
                meta = f"{row['Confidence'] * 100:.0f}% sure, {status}"
            # because the sample have the true label, I can show if the model is wrong
            if row["label"] != desk:
                meta += f', <span class="wrong">wrong, it is {row["label"]}</span>'
            items += f'<div class="brief"><b>{lead}</b> {body}<div class="brief-meta">{meta}</div></div>'
        if not items:
            items = '<div class="brief-meta">No sample article was put here.</div>'
        columns += (f'<div class="brief-col"><div class="brief-desk" style="color:{color}; '
                    f'border-color:{color}">{desk}</div>{items}</div>')
    return f'<div class="brief-grid">{columns}</div>'


comparison = load_comparison()
thresholds = load_thresholds()


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")

    selected_model = st.selectbox("Model", [name for name in MODELS if model_is_available(name)])

    default_threshold = float(thresholds.get(selected_model, DEFAULT_THRESHOLD))
    # I give different key for each model so the slider go back to the model threshold
    threshold = st.slider(
        "Threshold",
        min_value=0.50,
        max_value=1.00,
        value=default_threshold,
        step=0.05,
        key=f"threshold_{selected_model}",
        help="Articles with confidence below this value are sent to an editor."
    )
    if selected_model in thresholds:
        st.caption(f"Threshold from validation: {default_threshold:.2f}")

    # show the test result of the model that user choose
    if comparison is not None and selected_model in comparison["Model"].values:
        row = comparison[comparison["Model"] == selected_model].iloc[0]
        st.divider()
        st.markdown('<div class="kicker">On the test set</div>', unsafe_allow_html=True)
        st.metric("Macro-F1", f"{row['Macro-F1']:.4f}")
        if "Test Coverage" in row and pd.notna(row["Test Coverage"]):
            st.metric("Auto-filed", f"{row['Test Coverage'] * 100:.1f}%")
        if "Model Size (MB)" in row and pd.notna(row["Model Size (MB)"]):
            st.metric("Model size", f"{row['Model Size (MB)']:.1f} MB")


# ---------------- main page ----------------
# I make the header look like the top part of a newspaper
today = pd.Timestamp.today().strftime("%A, %d %B %Y")
if comparison is not None:
    best = comparison.sort_values("Macro-F1", ascending=False).iloc[0]
    left_ear = f"Best model<b>{best['Model']}</b>Macro-F1 {best['Macro-F1']:.3f}"
else:
    left_ear = "Best model<b>-</b>"
right_ear = "Test set<b>7,600</b>articles, 4 desks"
sections = "".join(f'<span style="--c:{color}">{desk}</span>' for desk, color in CATEGORY_COLORS.items())

st.markdown(
    f"""
    <div class="masthead-top">
        <span>Vol. 1, No. 1</span><span>Data Mining Final Project</span><span>{today}</span>
    </div>
    <div class="masthead-row">
        <div class="ear">{left_ear}</div>
        <div class="masthead-title">NewsLens</div>
        <div class="ear">{right_ear}</div>
    </div>
    <div class="masthead-tagline">
        Sorting English news into four desks, {len(MODELS)} models trained on 120,000 AG News articles
    </div>
    <div class="section-bar">{sections}</div>
    """,
    unsafe_allow_html=True
)

single_tab, batch_tab, compare_tab = st.tabs(["Classify an article", "Batch CSV", "Model comparison"])


with single_tab:
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.subheader("Incoming story")
        st.caption("Paste an English news article, or try one of the examples.")

        example_columns = st.columns(2)
        for i, (name, example) in enumerate(EXAMPLES.items()):
            if example_columns[i % 2].button(name, width="stretch", key=f"example_{i}"):
                st.session_state["article"] = example
                st.session_state.pop("result", None)
                st.rerun()

        article = st.text_area(
            "News Article",
            key="article",
            height=200,
            max_chars=2000,
            placeholder="Paste your news article here...",
            label_visibility="collapsed"
        )

        if st.button("Classify", type="primary", width="stretch", key="classify_single"):
            if not article.strip():
                st.warning("Please enter a news article first.")
            else:
                try:
                    with st.spinner("Classifying..."):
                        st.session_state["result"] = classify_news(article, selected_model)
                except Exception as error:
                    show_model_error(error)

    with right:
        result = st.session_state.get("result")
        if not result or result["model"] != selected_model:
            st.markdown(
                '<div class="kicker">Filed under</div>'
                '<div class="desk-name" style="color:#C9C1B3">?</div>'
                '<div class="article-quote" style="color:#8A8376">Nothing filed yet. Paste a story on the left '
                'and click Classify, the model will decide which desk it belongs to.</div>',
                unsafe_allow_html=True
            )
        else:
            category = result["category"]
            probabilities = result["probabilities"]
            confidence = probabilities[category] if probabilities is not None else None
            status = editorial_status(confidence, threshold)
            color = CATEGORY_COLORS[category]
            stamp_color = STATUS_COLORS[status]

            st.markdown(
                f"""
                <div class="kicker">Filed under</div>
                <div class="desk-name" style="color:{color}">{category}</div>
                <div class="stamp" style="color:{stamp_color}; border-color:{stamp_color}">{status}</div>
                """,
                unsafe_allow_html=True
            )
            lead, body = lead_and_body(result.get("original_text", result["cleaned_text"]), max_words=60)
            st.markdown(f'<div class="clipping"><b>{lead}</b> {body}</div>', unsafe_allow_html=True)

            if confidence is not None:
                st.caption(f"Confidence {confidence * 100:.1f}%, threshold {threshold * 100:.0f}%, "
                           f"model: {result['model']}")
                st.altair_chart(probability_chart(probabilities, threshold), width="stretch")
                st.caption("Dashed line = threshold. Below it, the article goes to an editor.")
            else:
                st.caption(f"Model: {result['model']}")
                st.info("This model has no predict_proba, so there is no confidence score. "
                        "Use Linear SVC (Calibrated) for routing.")

            with st.expander("Text after cleaning"):
                st.markdown(f'<div class="article-quote">{html.escape(result["cleaned_text"])}</div>',
                            unsafe_allow_html=True)
                if result["model"] == "DistilBERT":
                    st.caption(f"DistilBERT uses its own tokenizer on this text (max {MAX_LENGTH} tokens).")

    # news in brief: real articles from test set, sorted by the model that is selected
    try:
        stories = front_page(selected_model)
    except Exception as error:
        stories = None
        show_model_error(error)
    if stories is not None:
        st.markdown(
            f'<div class="page-heading">News in Brief <small>test articles sorted by '
            f'{html.escape(selected_model)}</small></div>' + front_page_html(stories, threshold),
            unsafe_allow_html=True
        )


with batch_tab:
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.subheader("The wire desk")
        st.write(
            "Here you can upload a CSV file with many news articles. All of them will be "
            "classified using the model and threshold in the sidebar."
        )
        st.markdown(
            f"""
            <div class="notice">
                <div class="notice-title">How to submit a file</div>
                &bull; a <b>text</b> column, or <b>title</b> + <b>description</b> columns<br>
                &bull; optional <b>label</b> column (0-3 or the desk name) to check the accuracy<br>
                &bull; maximum {MAX_BATCH_ROWS:,} rows, empty rows are skipped
            </div>
            """,
            unsafe_allow_html=True
        )

    with right:
        st.subheader("Upload")
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"], key="batch_file",
                                         label_visibility="collapsed")
        st.caption("No file? Download one of the samples (40 test articles, 10 per desk):")
        col1, col2 = st.columns(2)
        samples = [
            (col1, "sample_batch_labeled.csv", "Sample with labels"),
            (col2, "sample_batch.csv", "Sample, text only"),
        ]
        for column, filename, button_text in samples:
            path = SAMPLE_DIR / filename
            if path.exists():
                column.download_button(button_text, data=path.read_bytes(), file_name=filename,
                                       mime="text/csv", width="stretch", key=f"sample_{filename}")

    if uploaded_file is not None:
        batch_data = None
        try:
            batch_data, batch_texts, batch_labels, skipped_rows = read_batch_csv(uploaded_file)
        except ValueError as error:
            st.error(str(error))

        if batch_data is not None:
            message = f"{len(batch_data):,} articles loaded"
            if skipped_rows:
                message += f", {skipped_rows:,} empty rows skipped"
            if batch_labels is not None:
                message += f", {int(batch_labels.notna().sum()):,} rows have a label"
            st.info(message)

            if st.button(f"Classify with {selected_model}", type="primary",
                         width="stretch", key="classify_batch"):
                progress_bar = st.progress(0.0, text="Classifying...")
                try:
                    output = predict_texts(batch_texts.tolist(), selected_model,
                                           progress=progress_bar.progress)
                    st.session_state["batch_result"] = {
                        "file": uploaded_file.name,
                        "model": selected_model,
                        "data": batch_data,
                        "texts": batch_texts,
                        "labels": batch_labels,
                        "categories": output["categories"],
                        "confidence": output["confidence"]
                    }
                except Exception as error:
                    show_model_error(error)
                progress_bar.empty()

    batch_result = st.session_state.get("batch_result")
    if (
        uploaded_file is not None
        and batch_result is not None
        and batch_result["file"] == uploaded_file.name
        and batch_result["model"] == selected_model
    ):
        # I calculate the status here and not save it, so when the slider move the result also change
        result_data = batch_result["data"].copy()
        result_data["Predicted Category"] = batch_result["categories"]
        has_confidence = batch_result["confidence"] is not None

        if has_confidence:
            result_data["Confidence"] = np.round(batch_result["confidence"], 4)
            result_data["Editorial Status"] = [
                editorial_status(c, threshold) for c in batch_result["confidence"]
            ]
        else:
            result_data["Confidence"] = np.nan
            result_data["Editorial Status"] = "NO SCORE"

        total = len(result_data)
        auto_filed = int((result_data["Editorial Status"] == "AUTO-FILED").sum())
        review = int((result_data["Editorial Status"] == "EDITOR REVIEW").sum())
        labels = batch_result["labels"]
        if labels is not None:
            has_label = labels.notna()
            result_data["Correct"] = np.where(has_label, labels == result_data["Predicted Category"], None)

        # the headline is made from the result numbers so it is different for every file
        if has_confidence:
            headline = f"{auto_filed} of {total} stories filed automatically, {review} sent to the editor"
        else:
            headline = f"{total} stories sorted into four desks"
        deck = f"Classified by {selected_model}"
        if has_confidence:
            deck += f" with a {threshold * 100:.0f}% threshold. Average confidence " \
                    f"{np.mean(batch_result['confidence']) * 100:.1f}%."
        st.markdown(
            f'<div class="big-headline">{headline}</div>'
            f'<div class="deck">{html.escape(deck)}</div>',
            unsafe_allow_html=True
        )

        # count how many article go to each desk
        counts = result_data["Predicted Category"].value_counts()
        tally = "".join(
            f'<div style="border-color:{CATEGORY_COLORS[desk]}; color:{CATEGORY_COLORS[desk]}">'
            f'{desk}<b style="color:#1E1E1E">{counts.get(desk, 0)}</b></div>'
            for desk in CATEGORIES
        )
        st.markdown(f'<div class="tally">{tally}</div>', unsafe_allow_html=True)

        # simple bar for auto-filed vs editor review, I think it is easier to read than pie chart
        if has_confidence:
            auto_pct = auto_filed / total * 100
            st.markdown(
                f'<div class="route-bar">'
                f'<div style="width:{auto_pct}%; background:{STATUS_COLORS["AUTO-FILED"]}">'
                f'Auto-filed {auto_pct:.0f}%</div>'
                f'<div style="width:{100 - auto_pct}%; background:{STATUS_COLORS["EDITOR REVIEW"]}">'
                f'Editor {100 - auto_pct:.0f}%</div></div>',
                unsafe_allow_html=True
            )
        else:
            st.info("This model has no predict_proba, so routing is not available. "
                    "Use Linear SVC (Calibrated).")

        # accuracy check, only if the csv have label column
        if labels is not None:
            y_true = labels[has_label]
            y_pred = result_data.loc[has_label, "Predicted Category"]

            st.markdown('<div class="page-heading">Fact check</div>', unsafe_allow_html=True)
            st.caption("The predictions compared with the label column in your file.")
            c1, c2 = st.columns([1, 1.4], gap="large")
            with c1:
                st.metric("Accuracy", f"{accuracy_score(y_true, y_pred) * 100:.2f}%")
                # only use desks that exist in the label, if not the macro-f1 become wrong
                used_labels = [c for c in CATEGORIES if c in y_true.values]
                macro_f1 = f1_score(y_true, y_pred, average="macro", labels=used_labels, zero_division=0)
                st.metric("Macro-F1", f"{macro_f1:.4f}")
                auto = has_label & (result_data["Editorial Status"] == "AUTO-FILED")
                if auto.any():
                    auto_acc = accuracy_score(labels[auto], result_data.loc[auto, "Predicted Category"])
                    st.metric("Accuracy (auto-filed only)", f"{auto_acc * 100:.2f}%")
            with c2:
                st.altair_chart(confusion_chart(y_true, y_pred), width="stretch")

        # article that editor need to check, I sort from the lowest confidence
        if has_confidence and review > 0:
            to_check = result_data[result_data["Editorial Status"] == "EDITOR REVIEW"]
            to_check = to_check.sort_values("Confidence").head(9)
            briefs = ""
            for i, row in to_check.iterrows():
                lead, body = lead_and_body(batch_result["texts"][i], max_words=35)
                meta = f"looks like {row['Predicted Category']}, only {row['Confidence'] * 100:.0f}% sure"
                if labels is not None and pd.notna(labels[i]) and labels[i] != row["Predicted Category"]:
                    meta += f', <span class="wrong">it is {labels[i]}</span>'
                briefs += f'<div class="brief"><b>{lead}</b> {body}<div class="brief-meta">{meta}</div></div>'
            st.markdown(
                f'<div class="page-heading">On the editor\'s desk <small>{review} stories, showing the '
                f'{len(to_check)} least confident</small></div><div class="brief-flow">{briefs}</div>',
                unsafe_allow_html=True
            )

        st.markdown('<div class="page-heading">All predictions</div>', unsafe_allow_html=True)
        status_filter = st.segmented_control(
            "Show", ["All", "AUTO-FILED", "EDITOR REVIEW"], default="All", key="batch_filter"
        )
        shown_data = result_data
        if status_filter in ["AUTO-FILED", "EDITOR REVIEW"]:
            shown_data = result_data[result_data["Editorial Status"] == status_filter]

        # prediction columns in front so it is easier to see
        first = [c for c in ["Predicted Category", "Confidence", "Editorial Status", "Correct"]
                 if c in shown_data.columns]
        column_order = first + [c for c in shown_data.columns if c not in first]

        st.dataframe(
            shown_data,
            width="stretch",
            hide_index=True,
            column_order=column_order,
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0.0, max_value=1.0, format="percent"
                )
            }
        )

        st.download_button(
            "Download predictions (CSV)",
            data=result_data.to_csv(index=False).encode("utf-8"),
            file_name="newslens_predictions.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
            key="download_batch"
        )


with compare_tab:
    if comparison is None:
        st.info("final_comparison.csv not found in the results folder.")
    else:
        table = comparison.sort_values("Macro-F1", ascending=False).reset_index(drop=True)
        best = table.iloc[0]

        # headline show the best model and how far the best normal (CPU) model is behind
        classical = table[table["Model"] != "DistilBERT"]
        headline = f"{best['Model']} tops the table with {best['Macro-F1']:.3f} Macro-F1"
        deck = "All scores are from the same 7,600 AG News test articles."
        if best["Model"] == "DistilBERT" and not classical.empty:
            runner = classical.iloc[0]
            gap = (best["Macro-F1"] - runner["Macro-F1"]) * 100
            ratio = best["Model Size (MB)"] / runner["Model Size (MB)"]
            deck = (f"The best classical model, {runner['Model']}, is only {gap:.1f} points behind, "
                    f"runs on a normal CPU and is about {ratio:.0f} times smaller.")
        st.markdown(f'<div class="big-headline">{headline}</div><div class="deck">{deck}</div>',
                    unsafe_allow_html=True)

        left, right = st.columns([2.3, 1], gap="large")

        with left:
            # table like football standings, "behind" means the gap to number 1
            rows = ""
            for rank, row in table.iterrows():
                behind = "-" if rank == 0 else f"{row['Macro-F1'] - best['Macro-F1']:.3f}"
                css = ' class="selected"' if row["Model"] == selected_model else ""
                rows += (f"<tr{css}><td class='rank'>{rank + 1}</td><td>{row['Model']}</td>"
                         f"<td>{row['Macro-F1']:.4f}</td><td>{behind}</td>"
                         f"<td>{row['Accuracy'] * 100:.2f}%</td>"
                         f"<td>{row['Time per Article (ms)']:.4f}</td>"
                         f"<td>{row['Model Size (MB)']:.1f}</td><td>{row['Device']}</td></tr>")
            st.markdown(
                '<div class="kicker">The league table</div>'
                '<table class="league"><tr><th>#</th><th>Model</th><th>Macro-F1</th><th>Behind</th>'
                '<th>Accuracy</th><th>ms/article</th><th>Size MB</th><th>Device</th></tr>'
                f'{rows}</table>',
                unsafe_allow_html=True
            )
            st.caption("The model selected in the sidebar is highlighted. DistilBERT was timed on a "
                       "Colab T4 GPU and the others on CPU, so ms/article is not a fair comparison.")

        with right:
            fastest = table.loc[table["Time per Article (ms)"].idxmin()]
            smallest = table.loc[table["Model Size (MB)"].idxmin()]
            heaviest = table.loc[table["Model Size (MB)"].idxmax()]
            items = [
                ("Fastest", f"{fastest['Time per Article (ms)']:.4f} ms", fastest["Model"]),
                ("Smallest", f"{smallest['Model Size (MB)']:.1f} MB", smallest["Model"]),
                ("Heaviest", f"{heaviest['Model Size (MB)']:.0f} MB", heaviest["Model"]),
            ]
            if table["Test Coverage"].notna().any():
                most_auto = table.loc[table["Test Coverage"].idxmax()]
                items.append(("Most auto-filed", f"{most_auto['Test Coverage'] * 100:.1f}%",
                              most_auto["Model"]))
            numbers = "".join(f'<div class="number-item">{name}<b>{value}</b>{model}</div>'
                              for name, value, model in items)
            st.markdown(f'<div class="numbers-box"><div class="kicker">By the numbers</div>{numbers}</div>',
                        unsafe_allow_html=True)

        st.markdown('<div class="page-heading">The trade-off</div>', unsafe_allow_html=True)
        c1, c2 = st.columns([1, 2.3], gap="large")
        with c1:
            st.markdown(
                '<div class="clipping">Each model has a different threshold. We choose it on the '
                'validation set so the auto-filed articles are around 95% correct. If a model is more '
                'confident, more articles can be auto-filed and the editor gets less work. So the '
                'more to the right, the better.</div>',
                unsafe_allow_html=True
            )
        with c2:
            st.altair_chart(routing_chart(comparison), width="stretch")

        # I only save the f1 per desk for distilbert in the notebook
        report_path = RESULTS_DIR / "distilbert_classification_report.csv"
        if report_path.exists():
            report = pd.read_csv(report_path, index_col=0)
            desk_f1 = report.loc[CATEGORIES, "f1-score"]
            hardest = desk_f1.idxmin()
            st.markdown('<div class="page-heading">Desk by desk <small>F1 per desk, DistilBERT</small></div>',
                        unsafe_allow_html=True)
            tally = "".join(
                f'<div style="border-color:{CATEGORY_COLORS[desk]}; color:{CATEGORY_COLORS[desk]}">'
                f'{desk}<b style="color:#1E1E1E">{desk_f1[desk]:.3f}</b></div>'
                for desk in CATEGORIES
            )
            st.markdown(f'<div class="tally" style="margin-top:12px">{tally}</div>', unsafe_allow_html=True)
            note = f"{hardest} is the hardest desk."
            if hardest == "Business":
                note += " Many business articles are about tech companies, so they get mixed up with Sci/Tech."
            st.caption(note)

        with st.expander("Full data"):
            columns = ["Model", "Macro-F1", "Accuracy", "Time per Article (ms)", "Model Size (MB)",
                       "Training Time (s)", "Threshold (from validation)", "Test Coverage",
                       "Test Auto-filed Accuracy", "Device"]
            columns = [c for c in columns if c in comparison.columns]
            st.dataframe(
                comparison[columns],
                hide_index=True,
                width="stretch",
                column_config={
                    "Macro-F1": st.column_config.NumberColumn(format="%.4f"),
                    "Accuracy": st.column_config.NumberColumn(format="%.4f"),
                    "Time per Article (ms)": st.column_config.NumberColumn(format="%.3f"),
                    "Model Size (MB)": st.column_config.NumberColumn(format="%.1f"),
                    "Training Time (s)": st.column_config.NumberColumn(format="%.1f"),
                    "Test Coverage": st.column_config.NumberColumn(format="percent"),
                    "Test Auto-filed Accuracy": st.column_config.NumberColumn(format="percent"),
                }
            )


st.divider()
st.caption("NewsLens - Data Mining Final Project. Dataset: AG News (Zhang, Zhao & LeCun, 2015)")

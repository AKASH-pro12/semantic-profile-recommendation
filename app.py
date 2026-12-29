import html
import os
import random
import re

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()


# // Page Configuration //

st.set_page_config(
    page_title="Semantic Profile Recommendation",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)


# // Environment Configuration //

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

try:
    REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "45"))
except ValueError:
    REQUEST_TIMEOUT = 45


# // Canonical Interest Taxonomy (UI pill parsing only; zero ML imports) //

CANONICAL_INTERESTS = (
    "Business and entrepreneurship",
    "Social causes and activism",
    "Finance and investments",
    "Education and learning",
    "Cars and automobiles",
    "Parenting and family",
    "Health and wellness",
    "Outdoor activities",
    "Food and dining",
    "DIY and crafts",
    "Photography",
    "Technology",
    "Gardening",
    "Politics",
    "Cooking",
    "Fashion",
    "Fitness",
    "History",
    "Science",
    "Beauty",
    "Gaming",
    "Movies",
    "Nature",
    "Sports",
    "Travel",
    "Books",
    "Music",
    "Pets",
    "Art",
)

_INTEREST_PATTERN = re.compile(
    r"(?<!\S)(?:"
    + "|".join(re.escape(item) for item in CANONICAL_INTERESTS)
    + r")(?!\S)"
)

CURATED_DEMO_USERS = {
    1: "User #1 · Fashion, Movies & Books (Indonesia)",
    2: "User #2 · Gaming, Finance & Travel (Libya)",
    3: "User #3 · DIY, Music, Science & Fashion (Jordan)",
    13: "User #13 · Gaming, Travel, Tech & Art (China)",
    25: "User #25 · Science, Movies, Health & Finance (Colombia)",
    100: "User #100 · Movies, Music, Business & Dining (Belarus)",
    500: "User #500 · Politics, History, Science & Books (China)",
    1000: "User #1000 · Photography, Gardening & Gaming (Australia)",
}

FALLBACK_MARKERS = (
    "currently unavailable",
    "temporarily unavailable",
    "not configured",
    "rate limit",
)
DISABLED_MARKER = "turned off for this search"


def parse_interest_list(value):
    """Parse Clean_Interests into ordered canonical interest labels for UI display."""

    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    if not text:
        return []

    interests = []
    cursor = 0
    for match in _INTEREST_PATTERN.finditer(text):
        residual = text[cursor:match.start()].strip()
        if residual:
            interests.append(residual)
        interests.append(match.group(0))
        cursor = match.end()
    trailing = text[cursor:].strip()
    if trailing:
        interests.append(trailing)
    return interests


def _resolve_users_csv_path():
    """Locate clean_users.csv from ARTIFACTS_DIR, else ./artifacts, else ./data."""

    base_dir = os.path.dirname(os.path.abspath(__file__))
    env_dir = (os.getenv("ARTIFACTS_DIR") or "").strip()
    if env_dir:
        target_dir = env_dir if os.path.isabs(env_dir) else os.path.join(base_dir, env_dir)
        return os.path.join(target_dir, "clean_users.csv")

    opt_path = os.path.join(base_dir, "artifacts", "clean_users.csv")
    if os.path.isfile(opt_path):
        return opt_path

    return os.path.join(base_dir, "data", "clean_users.csv")


USERS_CSV_PATH = _resolve_users_csv_path()


@st.cache_data(show_spinner=False)
def load_users(csv_path):
    return pd.read_csv(csv_path)


@st.cache_data(show_spinner=False)
def get_country_options(df):
    return sorted(df["Country"].dropna().astype(str).unique().tolist())


@st.cache_data(ttl=15, show_spinner=False)
def check_api_health(api_url):
    try:
        resp = requests.get(f"{api_url}/", timeout=2)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def inject_styles():
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }
        .hero-card {
            border-radius: 16px;
            padding: 1.6rem 1.8rem;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.14) 0%, rgba(14, 165, 233, 0.10) 100%);
            border: 1px solid rgba(99, 102, 241, 0.28);
            margin-bottom: 1.25rem;
        }
        .hero-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #6366f1;
            background: rgba(99, 102, 241, 0.14);
            border: 1px solid rgba(99, 102, 241, 0.28);
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            line-height: 1.18;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            opacity: 0.85;
            margin: 0 0 1rem 0;
            max-width: 780px;
            line-height: 1.5;
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.7rem;
        }
        .kpi-box {
            background: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 10px;
            padding: 0.65rem 0.85rem;
        }
        .kpi-val {
            font-size: 1.12rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .kpi-label {
            font-size: 0.74rem;
            opacity: 0.72;
            margin-top: 0.15rem;
        }
        .profile-card, .rec-card, .arch-step {
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            background: rgba(128, 128, 128, 0.05);
            border: 1px solid rgba(128, 128, 128, 0.2);
            margin-bottom: 0.95rem;
        }
        .rec-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
            margin-bottom: 0.65rem;
        }
        .rec-title-group {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            min-width: 0;
        }
        .rank-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 34px;
            height: 34px;
            border-radius: 10px;
            font-weight: 800;
            font-size: 0.88rem;
            color: #ffffff;
            background: linear-gradient(135deg, #6366f1, #0ea5e9);
            flex-shrink: 0;
        }
        .avatar-circle {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 44px;
            height: 44px;
            border-radius: 50%;
            font-weight: 800;
            font-size: 0.95rem;
            color: #ffffff;
            background: linear-gradient(135deg, #4f46e5, #06b6d4);
            flex-shrink: 0;
        }
        .card-heading {
            font-size: 1.12rem;
            font-weight: 700;
            margin: 0;
            line-height: 1.25;
        }
        .card-meta {
            font-size: 0.84rem;
            opacity: 0.76;
            margin: 0.1rem 0 0 0;
        }
        .meta-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
        }
        .meta-chip {
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            background: rgba(128, 128, 128, 0.12);
            border: 1px solid rgba(128, 128, 128, 0.22);
            white-space: nowrap;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-top: 0.45rem;
            margin-bottom: 0.7rem;
        }
        .pill {
            font-size: 0.78rem;
            font-weight: 500;
            padding: 0.24rem 0.68rem;
            border-radius: 999px;
            background: rgba(128, 128, 128, 0.1);
            border: 1px solid rgba(128, 128, 128, 0.22);
        }
        .pill-shared {
            font-weight: 600;
            color: #059669;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.38);
        }
        .pill-target {
            font-weight: 600;
            color: #4f46e5;
            background: rgba(99, 102, 241, 0.12);
            border: 1px solid rgba(99, 102, 241, 0.34);
        }
        .summary-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.7rem;
            margin: 0.65rem 0 1rem 0;
        }
        .summary-box {
            background: rgba(128, 128, 128, 0.07);
            border: 1px solid rgba(128, 128, 128, 0.2);
            border-radius: 12px;
            padding: 0.72rem 0.9rem;
        }
        .summary-label {
            font-size: 0.74rem;
            font-weight: 600;
            opacity: 0.74;
            margin-bottom: 0.22rem;
            line-height: 1.25;
        }
        .summary-val {
            font-size: 1.38rem;
            font-weight: 800;
            line-height: 1.15;
            white-space: nowrap;
        }
        .score-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.8rem;
            margin-top: 0.4rem;
            margin-bottom: 0.75rem;
        }
        .score-block {
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            background: rgba(128, 128, 128, 0.06);
            border-radius: 10px;
            padding: 0.6rem 0.78rem;
        }
        .score-label-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.45rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.42rem;
        }
        .stack-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.86rem;
            margin-top: 0.4rem;
            margin-bottom: 0.9rem;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid rgba(128, 128, 128, 0.22);
        }
        .stack-table th, .stack-table td {
            text-align: left;
            padding: 0.6rem 0.85rem;
            border-bottom: 1px solid rgba(128, 128, 128, 0.16);
            vertical-align: top;
            word-break: break-word;
        }
        .stack-table th {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            background: rgba(99, 102, 241, 0.12);
            font-weight: 700;
        }
        .stack-table tr:last-child td {
            border-bottom: none;
        }
        .bar-track {
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: rgba(128, 128, 128, 0.2);
            overflow: hidden;
        }
        .bar-fill {
            height: 100%;
            border-radius: 999px;
        }
        .explain-box {
            border-radius: 10px;
            padding: 0.7rem 0.9rem;
            font-size: 0.89rem;
            line-height: 1.5;
            border-left: 3px solid #6366f1;
            background: rgba(99, 102, 241, 0.08);
        }
        .explain-fallback {
            border-left-color: #d97706;
            background: rgba(245, 158, 11, 0.1);
        }
        .explain-disabled {
            border-left-color: #64748b;
            background: rgba(100, 116, 139, 0.09);
            opacity: 0.85;
        }
        .explain-title {
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            opacity: 0.78;
            margin-bottom: 0.25rem;
        }
        .pipeline-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.65rem;
            margin: 0.75rem 0 1.2rem 0;
        }
        .arch-step {
            margin-bottom: 0;
            padding: 0.9rem;
        }
        .step-num {
            font-size: 0.7rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            color: #6366f1;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }
        .step-name {
            font-size: 0.92rem;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .step-desc {
            font-size: 0.8rem;
            opacity: 0.8;
            line-height: 1.42;
        }
        .section-caption {
            font-size: 0.8rem;
            opacity: 0.68;
            margin-top: -0.35rem;
            margin-bottom: 0.7rem;
        }
        .app-footer {
            margin-top: 2rem;
            padding-top: 0.9rem;
            border-top: 1px solid rgba(128, 128, 128, 0.18);
            font-size: 0.78rem;
            opacity: 0.7;
            text-align: center;
        }
        @media (max-width: 900px) {
            .pipeline-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .kpi-grid, .summary-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 600px) {
            .hero-title {
                font-size: 1.45rem;
            }
            .score-grid, .pipeline-grid, .kpi-grid, .summary-grid {
                grid-template-columns: 1fr;
            }
            .hero-card {
                padding: 1.15rem 1.1rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _score_color(pct):
    if pct >= 85:
        return "#10b981"
    if pct >= 65:
        return "#6366f1"
    return "#f59e0b"


def _classify_explanation(text):
    lower = (text or "").lower()
    if DISABLED_MARKER in lower:
        return "disabled", "AI Explanations Off"
    if any(marker in lower for marker in FALLBACK_MARKERS):
        return "fallback", "AI Explanation Fallback"
    return "ok", "AI Match Explanation"


def render_hero():
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">AI / ML Portfolio Project · Semantic Retrieval &amp; Reranking</div>
            <div class="hero-title">Semantic Profile Recommendation System</div>
            <div class="hero-subtitle">
                Discover compatible user profiles across 100,000 records using precomputed
                <strong>MiniLM sentence embeddings</strong>, exact cosine similarity search,
                <strong>Random Forest compatibility reranking</strong>, and natural-language explanations powered by <strong>Groq LLM</strong>.
            </div>
            <div class="kpi-grid">
                <div class="kpi-box">
                    <div class="kpi-val">100,000</div>
                    <div class="kpi-label">Indexed User Profiles</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-val">384-dim</div>
                    <div class="kpi-label">all-MiniLM-L6-v2 Vectors</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-val">38.3 MB</div>
                    <div class="kpi-label">Dedup Float16 Index (-75%)</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-val">RF + LLM</div>
                    <div class="kpi-label">Hybrid Ranker &amp; Explainer</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_selected_profile(user_row):
    uid = int(user_row["UserID"])
    age = int(user_row["Age"])
    gender = html.escape(str(user_row["Gender"]))
    city = html.escape(str(user_row["City"]))
    country = html.escape(str(user_row["Country"]))
    interests = parse_interest_list(user_row["Clean_Interests"])
    pills_html = "".join(
        f'<span class="pill pill-target">{html.escape(item)}</span>'
        for item in interests
    ) or '<span class="pill">No interests listed</span>'

    st.markdown(
        f"""
        <div class="profile-card">
            <div class="rec-header">
                <div class="rec-title-group">
                    <div class="avatar-circle">U{str(uid)[-2:]}</div>
                    <div>
                        <p class="card-heading">Selected Profile · User #{uid}</p>
                        <p class="card-meta">{gender} · {age} years old · {city}, {country}</p>
                    </div>
                </div>
                <div class="meta-chips">
                    <span class="meta-chip">{len(interests)} Interests</span>
                    <span class="meta-chip">{country}</span>
                </div>
            </div>
            <div class="pill-row">{pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendation_card(rank, rec, target_interest_set):
    uid = int(rec["UserID"])
    age = int(rec["Age"])
    gender = html.escape(str(rec["Gender"]))
    city = html.escape(str(rec["City"]))
    country = html.escape(str(rec["Country"]))
    match_pct = max(0.0, min(100.0, float(rec["Match_Probability"]) * 100.0))
    sim_pct = max(0.0, min(100.0, float(rec["Semantic_Similarity"]) * 100.0))
    overlap = int(rec["Interest_Overlap"])
    age_diff = int(rec["Age_Difference"])
    same_country = "Same Country" if int(rec["Same_Country"]) == 1 else "Different Country"

    cand_interests = parse_interest_list(rec["Clean_Interests"])
    # Display shared interests first for immediate scannability
    shared = [i for i in cand_interests if i in target_interest_set]
    other = [i for i in cand_interests if i not in target_interest_set]
    pills_html = "".join(
        f'<span class="pill pill-shared">✓ {html.escape(i)}</span>' for i in shared
    ) + "".join(
        f'<span class="pill">{html.escape(i)}</span>' for i in other
    )

    explanation_raw = rec.get("Explanation") or "AI explanation is temporarily unavailable for this recommendation."
    exp_kind, exp_title = _classify_explanation(explanation_raw)
    exp_cls = "explain-box"
    if exp_kind == "fallback":
        exp_cls += " explain-fallback"
    elif exp_kind == "disabled":
        exp_cls += " explain-disabled"

    st.markdown(
        f"""
        <div class="rec-card">
            <div class="rec-header">
                <div class="rec-title-group">
                    <div class="rank-badge">#{rank}</div>
                    <div>
                        <p class="card-heading">User #{uid}</p>
                        <p class="card-meta">{gender} · {age} years old · {city}, {country}</p>
                    </div>
                </div>
                <div class="meta-chips">
                    <span class="meta-chip">Shared: {overlap}</span>
                    <span class="meta-chip">Age Gap: {age_diff} yrs</span>
                    <span class="meta-chip">{same_country}</span>
                </div>
            </div>
            <div class="score-grid">
                <div class="score-block">
                    <div class="score-label-row">
                        <span>Match Probability</span>
                        <span>{match_pct:.1f}%</span>
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width:{match_pct:.1f}%; background:{_score_color(match_pct)};"></div>
                    </div>
                </div>
                <div class="score-block">
                    <div class="score-label-row">
                        <span>Semantic Similarity</span>
                        <span>{sim_pct:.1f}%</span>
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width:{sim_pct:.1f}%; background:{_score_color(sim_pct)};"></div>
                    </div>
                </div>
            </div>
            <div class="pill-row">{pills_html}</div>
            <div class="{exp_cls}">
                <div class="explain-title">{exp_title}</div>
                {html.escape(explanation_raw)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_about_tab():
    st.subheader("End-to-End Architecture")
    st.markdown(
        """
        <div class="pipeline-grid">
            <div class="arch-step">
                <div class="step-num">Step 1 · Data</div>
                <div class="step-name">Profile Cleaning</div>
                <div class="step-desc">100K social profiles cleaned &amp; deduplicated across 29 canonical interests; PII names &amp; raw DOB removed.</div>
            </div>
            <div class="arch-step">
                <div class="step-num">Step 2 · Embeddings</div>
                <div class="step-name">Sentence Transformers</div>
                <div class="step-desc">Offline <code>all-MiniLM-L6-v2</code> encodes interests into L2-normalized 384-dim dense vectors.</div>
            </div>
            <div class="arch-step">
                <div class="step-num">Step 3 · Retrieval</div>
                <div class="step-name">Cosine Similarity</div>
                <div class="step-desc">Fast dot-product retrieval over 49,343 unique deduplicated <code>float16</code> vectors (~10.6 ms/query).</div>
            </div>
            <div class="arch-step">
                <div class="step-num">Step 4 · Reranking</div>
                <div class="step-name">Random Forest</div>
                <div class="step-desc">Scores candidates on semantic similarity, exact interest overlap, age gap &amp; shared country (cutoff ≥ 0.5).</div>
            </div>
            <div class="arch-step">
                <div class="step-num">Step 5 · GenAI</div>
                <div class="step-name">Groq LLM Explainer</div>
                <div class="step-desc">Generates concise 2–3 sentence natural-language match rationales with automatic fallback resilience.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Engineering Highlights")
    st.markdown(
        """
        - **Artifact Optimization:** Deduplicated 100,000 `float32` embeddings (`153.6 MB`) into 49,343 unique `float16` vectors (`38.3 MB`) — a **75.1% storage reduction** with max similarity drift of `7.9 × 10⁻⁵`.
        - **Train/Serving Parity:** Canonical taxonomy interest parsing ensures zero mismatch across all 100,000 rows vs offline training logic.
        - **Latency Improvement:** Normalized BLAS dot-product retrieval cut end-to-end recommendation time from `~251 ms` to `~36 ms` (`6.9×` faster).
        - **Graceful Resilience:** Lazy LLM client initialization, per-item exception isolation, secret redaction, and SHA-256 verified artifact downloads.
        - **Two-Service Container:** FastAPI REST backend and Streamlit frontend run cleanly inside a single Hugging Face Spaces Docker container.
        """
    )

    st.markdown("#### Technology Stack")
    st.markdown(
        """
        <table class="stack-table">
            <thead>
                <tr><th>Layer</th><th>Technology</th><th>Role</th></tr>
            </thead>
            <tbody>
                <tr><td>Frontend</td><td><strong>Streamlit</strong></td><td>Interactive dashboard, filters &amp; architecture view</td></tr>
                <tr><td>Backend API</td><td><strong>FastAPI + Uvicorn</strong></td><td>REST endpoint, Pydantic validation &amp; Swagger docs</td></tr>
                <tr><td>Embeddings</td><td><strong>all-MiniLM-L6-v2</strong></td><td>Precomputed offline 384-dim semantic vectors</td></tr>
                <tr><td>Retrieval</td><td><strong>NumPy / Cosine Similarity</strong></td><td>Deduplicated float16 normalized dot-product search</td></tr>
                <tr><td>Reranking</td><td><strong>Scikit-learn Random Forest</strong></td><td>Match probability prediction (4 pairwise features)</td></tr>
                <tr><td>LLM Layer</td><td><strong>LangChain + Groq</strong></td><td>Natural-language match explanations (optional)</td></tr>
                <tr><td>Packaging</td><td><strong>Docker + HF Hub</strong></td><td>Reproducible image + checksum-verified artifacts</td></tr>
            </tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "**Model Transparency Note:** The Random Forest reranker was trained on pairwise "
        "features (`Semantic_Similarity`, `Interest_Overlap`, `Age_Difference`, `Same_Country`) "
        "using a synthetic heuristic compatibility label derived from the dataset rather than "
        "live user click/match logs. Replacing that target with real engagement data is the "
        "primary next step for production personalization."
    )


def fetch_recommendations(user_id, top_n, country, min_age, max_age, include_explanations):
    params = {
        "top_n": int(top_n),
        "include_explanations": bool(include_explanations),
    }
    if country:
        params["country"] = country
    if min_age is not None:
        params["min_age"] = int(min_age)
    if max_age is not None:
        params["max_age"] = int(max_age)

    return requests.get(
        f"{API_URL}/recommend/{int(user_id)}",
        params=params,
        timeout=REQUEST_TIMEOUT,
    )


def main():
    inject_styles()

    if not os.path.isfile(USERS_CSV_PATH):
        st.error(
            f"Required user dataset not found at `{USERS_CSV_PATH}`.\n\n"
            "Run `python scripts/download_artifacts.py` or configure `ARTIFACTS_DIR`."
        )
        st.stop()

    users_df = load_users(USERS_CSV_PATH)
    all_countries = get_country_options(users_df)
    age_min_data = int(users_df["Age"].min())
    age_max_data = int(users_df["Age"].max())
    valid_ids = users_df["UserID"].tolist()

    # Session state initialization
    if "selected_user_id" not in st.session_state:
        st.session_state["selected_user_id"] = 1
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "last_error" not in st.session_state:
        st.session_state["last_error"] = None
    if "last_query_meta" not in st.session_state:
        st.session_state["last_query_meta"] = None

    # // Sidebar Controls //
    with st.sidebar:
        st.markdown("### 🎛️ Profile & Filters")

        # Curated demo selector (tiny list, never 100k items!)
        demo_keys = list(CURATED_DEMO_USERS.keys())
        current_id = int(st.session_state["selected_user_id"])
        demo_default_idx = demo_keys.index(current_id) + 1 if current_id in demo_keys else 0
        demo_options = ["— Custom User ID —"] + [CURATED_DEMO_USERS[k] for k in demo_keys]

        def _on_demo_change():
            choice = st.session_state.get("demo_selector")
            for k, label in CURATED_DEMO_USERS.items():
                if label == choice:
                    st.session_state["selected_user_id"] = int(k)
                    st.session_state["user_id_input"] = int(k)
                    st.session_state["last_result"] = None
                    st.session_state["last_error"] = None
                    break

        st.selectbox(
            "Curated demo profiles",
            options=demo_options,
            index=demo_default_idx,
            key="demo_selector",
            on_change=_on_demo_change,
            help="Quickly explore diverse sample profiles with verified matches.",
        )

        # Lightweight numeric UserID input (supports testing invalid IDs like 0 or 999999)
        if "user_id_input" not in st.session_state:
            st.session_state["user_id_input"] = int(st.session_state["selected_user_id"])

        entered_id = st.number_input(
            "User ID",
            min_value=0,
            step=1,
            key="user_id_input",
            help="Valid User IDs range from 1 to 100,000. Enter an out-of-range ID to verify 404 handling.",
        )
        st.session_state["selected_user_id"] = int(entered_id)

        def _on_random_user():
            rand_id = int(random.choice(valid_ids))
            st.session_state["selected_user_id"] = rand_id
            st.session_state["user_id_input"] = rand_id
            st.session_state["demo_selector"] = (
                CURATED_DEMO_USERS[rand_id]
                if rand_id in CURATED_DEMO_USERS
                else "— Custom User ID —"
            )
            st.session_state["last_result"] = None
            st.session_state["last_error"] = None

        st.button("🎲 Random Demo User", width="stretch", on_click=_on_random_user)

        st.divider()
        st.markdown("#### Recommendation Filters")

        top_n = st.slider(
            "Top-N recommendations",
            min_value=1,
            max_value=15,
            value=5,
            step=1,
        )

        country_mode = st.selectbox(
            "Country filter",
            options=["All Countries", "Same Country Only"] + all_countries,
            index=0,
        )

        use_age_filter = st.checkbox("Filter by age range", value=False)
        selected_min_age = None
        selected_max_age = None
        if use_age_filter:
            selected_min_age, selected_max_age = st.slider(
                "Candidate age range",
                min_value=age_min_data,
                max_value=age_max_data,
                value=(max(age_min_data, 22), min(age_max_data, 50)),
            )

        include_explanations = st.toggle(
            "Generate AI explanations (Groq)",
            value=True,
            help="Turn off for instant vector + RF results without calling the LLM API.",
        )

        st.divider()
        api_online = check_api_health(API_URL)
        status_dot = "🟢" if api_online else "🔴"
        status_text = "Backend API online" if api_online else "Backend API unreachable"
        st.caption(f"{status_dot} {status_text}")

    # // Header //
    render_hero()

    tab_search, tab_about = st.tabs(["🔍 Find Matches", "🏗️ About & Architecture"])

    with tab_search:
        selected_user_id = int(st.session_state["selected_user_id"])
        matches = users_df[users_df["UserID"] == selected_user_id]
        user_exists_locally = len(matches) > 0

        if user_exists_locally:
            user_row = matches.iloc[0]
            render_selected_profile(user_row)
            target_interest_set = set(parse_interest_list(user_row["Clean_Interests"]))
            effective_country = None
            if country_mode == "Same Country Only":
                effective_country = str(user_row["Country"])
            elif country_mode != "All Countries":
                effective_country = country_mode
        else:
            user_row = None
            target_interest_set = set()
            effective_country = None if country_mode in ("All Countries", "Same Country Only") else country_mode
            st.warning(
                f"User ID **#{selected_user_id}** is not in the 100,000-profile dataset "
                f"(valid range: `1–100,000`). You can still click the button below to test "
                "the backend's HTTP 404 validation, or pick a curated demo profile from the sidebar."
            )

        btn_label = (
            "✨ Generate AI Recommendations"
            if include_explanations
            else "⚡ Find Matching Profiles"
        )
        run_clicked = st.button(btn_label, type="primary", width="stretch")

        if run_clicked:
            st.session_state["last_error"] = None
            st.session_state["last_result"] = None
            st.session_state["last_query_meta"] = {
                "user_id": selected_user_id,
                "top_n": top_n,
                "country": effective_country,
                "min_age": selected_min_age,
                "max_age": selected_max_age,
                "include_explanations": include_explanations,
            }

            spinner_text = (
                "Retrieving semantic matches, reranking, and drafting AI explanations..."
                if include_explanations
                else "Retrieving semantic matches and reranking with Random Forest..."
            )
            with st.spinner(spinner_text):
                try:
                    response = fetch_recommendations(
                        user_id=selected_user_id,
                        top_n=top_n,
                        country=effective_country,
                        min_age=selected_min_age,
                        max_age=selected_max_age,
                        include_explanations=include_explanations,
                    )

                    if response.status_code == 200:
                        try:
                            payload = response.json()
                        except ValueError:
                            st.session_state["last_error"] = (
                                "Received an invalid JSON response from the recommendation API."
                            )
                        else:
                            recs = payload.get("recommendations", []) if isinstance(payload, dict) else []
                            st.session_state["last_result"] = recs
                    elif response.status_code == 404:
                        detail = f"User ID {selected_user_id} was not found."
                        try:
                            detail = response.json().get("detail", detail)
                        except ValueError:
                            pass
                        st.session_state["last_error"] = f"User not found (HTTP 404): {detail}"
                    elif response.status_code == 422:
                        detail = "Invalid search parameters."
                        try:
                            detail = response.json().get("detail", detail)
                        except ValueError:
                            pass
                        st.session_state["last_error"] = f"Invalid request (HTTP 422): {detail}"
                    else:
                        detail = ""
                        try:
                            err_json = response.json()
                            if isinstance(err_json, dict) and err_json.get("detail"):
                                detail = f" Details: {err_json['detail']}"
                        except ValueError:
                            pass
                        st.session_state["last_error"] = f"API Error (HTTP {response.status_code}).{detail}"

                except requests.exceptions.Timeout:
                    st.session_state["last_error"] = (
                        f"The request timed out after {REQUEST_TIMEOUT} seconds. "
                        "Try again or turn off AI explanations for faster results."
                    )
                except requests.exceptions.ConnectionError:
                    st.session_state["last_error"] = (
                        f"Could not connect to the recommendation API at {API_URL}. "
                        "Make sure the FastAPI server is running."
                    )
                except requests.exceptions.RequestException as exc:
                    st.session_state["last_error"] = f"Network error while contacting the API: {exc}"
                except Exception as exc:
                    st.session_state["last_error"] = f"Unexpected error: {exc}"

        # Display error or results persisted for the current user ID
        if st.session_state["last_error"]:
            st.error(st.session_state["last_error"])

        last_meta = st.session_state.get("last_query_meta")
        last_recs = st.session_state.get("last_result")
        if last_recs is not None and last_meta and last_meta.get("user_id") == selected_user_id:
            if len(last_recs) == 0:
                st.info(
                    "**No matching profiles met the compatibility threshold (`≥ 50%`) for these filters.**\n\n"
                    "Try broadening the country or age range filter, increasing Top-N, or selecting a curated demo profile from the sidebar."
                )
            else:
                avg_prob = sum(float(r["Match_Probability"]) for r in last_recs) / len(last_recs) * 100.0
                avg_sim = sum(float(r["Semantic_Similarity"]) for r in last_recs) / len(last_recs) * 100.0
                max_overlap = max(int(r["Interest_Overlap"]) for r in last_recs)

                st.subheader(f"Top {len(last_recs)} Recommended Profiles")
                filter_summary = []
                if last_meta.get("country"):
                    filter_summary.append(f"Country: {last_meta['country']}")
                if last_meta.get("min_age") is not None:
                    filter_summary.append(f"Age: {last_meta['min_age']}–{last_meta['max_age']}")
                filter_summary.append(
                    "Explanations: On" if last_meta.get("include_explanations") else "Explanations: Off"
                )
                st.caption(" · ".join(filter_summary))

                st.markdown(
                    f"""
                    <div class="summary-grid">
                        <div class="summary-box">
                            <div class="summary-label">Matches Found</div>
                            <div class="summary-val">{len(last_recs)}</div>
                        </div>
                        <div class="summary-box">
                            <div class="summary-label">Avg Match Prob.</div>
                            <div class="summary-val">{avg_prob:.1f}%</div>
                        </div>
                        <div class="summary-box">
                            <div class="summary-label">Avg Similarity</div>
                            <div class="summary-val">{avg_sim:.1f}%</div>
                        </div>
                        <div class="summary-box">
                            <div class="summary-label">Best Overlap</div>
                            <div class="summary-val">{max_overlap}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.write("")
                for rank, rec in enumerate(last_recs, start=1):
                    render_recommendation_card(rank, rec, target_interest_set)

    with tab_about:
        render_about_tab()

    st.markdown(
        '<div class="app-footer">Semantic Profile Recommendation System · Built with Sentence Transformers, Scikit-learn, FastAPI, Streamlit &amp; Groq</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

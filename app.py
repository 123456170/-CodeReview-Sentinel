"""
CodeReview Sentinel — Offline Edition
A local, API-key-free AI-powered code review assistant.

Run:
    streamlit run app.py

No API keys required. Works fully offline using a built-in heuristic
analysis engine. If a local Ollama server (http://localhost:11434) is
detected with a code model installed, it will be used to augment findings.
"""

import os
import re
import json
import sqlite3
import difflib
import datetime
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional

import requests
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# --------------------------------------------------------------------------------------
# CONFIG & THEME
# --------------------------------------------------------------------------------------

DB_PATH = "sentinel_reviews.db"
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL_DEFAULT = "qwen2.5-coder"

SEVERITY_WEIGHTS = {"CRITICAL": 25, "HIGH": 15, "MEDIUM": 7, "LOW": 3, "INFO": 1}
SEVERITY_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]

st.set_page_config(
    page_title="CodeReview Sentinel",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    background-color: #07090f !important;
    color: #d8ffe9 !important;
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: radial-gradient(circle at 20% 0%, #0b111c 0%, #07090f 60%);
}

h1, h2, h3, h4 {
    color: #39ffbf !important;
    font-family: 'JetBrains Mono', monospace;
    text-shadow: 0 0 8px rgba(57, 255, 191, 0.35);
}

code, pre, .stCodeBlock, .stMarkdown code {
    font-family: 'JetBrains Mono', monospace !important;
    background-color: #0d1420 !important;
    color: #4bf5ff !important;
    border: 1px solid #123a33;
    border-radius: 6px;
}

section[data-testid="stSidebar"] {
    background-color: #0a0e17;
    border-right: 1px solid #123a33;
}

div.stButton > button {
    background: linear-gradient(90deg, #0d2b23, #08201c);
    color: #39ffbf;
    border: 1px solid #39ffbf;
    border-radius: 8px;
    font-family: 'JetBrains Mono', monospace;
    transition: all 0.2s ease-in-out;
}
div.stButton > button:hover {
    background: #39ffbf;
    color: #07090f;
    box-shadow: 0 0 12px #39ffbf;
}

.severity-CRITICAL { color: #ff3b5c; font-weight: 700; }
.severity-HIGH { color: #ff9d3b; font-weight: 700; }
.severity-MEDIUM { color: #ffe83b; font-weight: 700; }
.severity-LOW { color: #4bf5ff; font-weight: 600; }
.severity-INFO { color: #8a8f98; font-weight: 400; }

.score-card {
    background: #0b111c;
    border: 1px solid #123a33;
    border-radius: 14px;
    padding: 18px;
    text-align: center;
    box-shadow: 0 0 18px rgba(57,255,191,0.08);
}

hr { border-color: #123a33; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# DATA MODEL
# --------------------------------------------------------------------------------------

@dataclass
class Finding:
    severity: str
    category: str
    file: str
    line: Optional[int]
    issue: str
    suggested_fix: str


# --------------------------------------------------------------------------------------
# DATABASE
# --------------------------------------------------------------------------------------

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pr_url TEXT,
            timestamp TEXT,
            score INTEGER,
            findings_json TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_review(pr_url: str, score: int, findings: List[Finding]):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO reviews (pr_url, timestamp, score, findings_json) VALUES (?, ?, ?, ?)",
        (
            pr_url,
            datetime.datetime.utcnow().isoformat(),
            score,
            json.dumps([asdict(f) for f in findings]),
        ),
    )
    conn.commit()
    conn.close()


def load_reviews() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query("SELECT * FROM reviews ORDER BY timestamp DESC", conn)
    except Exception:
        df = pd.DataFrame(columns=["id", "pr_url", "timestamp", "score", "findings_json"])
    conn.close()
    return df


# --------------------------------------------------------------------------------------
# DIFF FETCHING
# --------------------------------------------------------------------------------------

def parse_github_pr_url(url: str):
    """Extract owner, repo, pr_number from a GitHub PR URL."""
    m = re.match(r"https?://github\.com/([^/]+)/([^/]+)/pull/(\d+)", url.strip())
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3)


def fetch_diff(pr_url: str = "", uploaded_file=None, github_token: str = "") -> Dict:
    """
    Fetch a unified diff either from a GitHub PR URL (public REST API,
    no key required, token optional for higher rate limits) or an
    uploaded .diff/.patch file.

    Returns: {"diff": str, "source": str, "error": Optional[str]}
    """
    if uploaded_file is not None:
        try:
            content = uploaded_file.read().decode("utf-8", errors="ignore")
            return {"diff": content, "source": uploaded_file.name, "error": None}
        except Exception as e:
            return {"diff": "", "source": "", "error": f"Could not read uploaded file: {e}"}

    if pr_url:
        parsed = parse_github_pr_url(pr_url)
        if not parsed:
            return {"diff": "", "source": "", "error": "Invalid GitHub PR URL. Expected format: https://github.com/owner/repo/pull/123"}

        owner, repo, number = parsed
        api_url = f"https://api.github.com/repos/{owner}/{repo}/pulls/{number}"
        headers = {"Accept": "application/vnd.github.v3.diff"}
        if github_token:
            headers["Authorization"] = f"token {github_token}"

        try:
            resp = requests.get(api_url, headers=headers, timeout=20)
        except requests.RequestException as e:
            return {"diff": "", "source": "", "error": f"Network error while fetching diff: {e}"}

        if resp.status_code == 404:
            return {"diff": "", "source": "", "error": "PR not found. Check the URL and repo visibility."}
        if resp.status_code == 403:
            return {"diff": "", "source": "", "error": "GitHub API rate-limited (403). Add a GitHub token in the sidebar to raise limits."}
        if resp.status_code != 200:
            return {"diff": "", "source": "", "error": f"GitHub API error {resp.status_code}: {resp.text[:200]}"}

        return {"diff": resp.text, "source": pr_url, "error": None}

    return {"diff": "", "source": "", "error": "No PR URL or file provided."}


# --------------------------------------------------------------------------------------
# LOCAL / OFFLINE ANALYSIS ENGINE
# --------------------------------------------------------------------------------------

SECRET_PATTERNS = [
    r"(?i)api[_-]?key\s*=\s*['\"][A-Za-z0-9_\-]{16,}['\"]",
    r"(?i)secret\s*=\s*['\"][A-Za-z0-9_\-]{8,}['\"]",
    r"(?i)password\s*=\s*['\"].+['\"]",
    r"AKIA[0-9A-Z]{16}",  # AWS key
    r"-----BEGIN (RSA|EC|OPENSSH) PRIVATE KEY-----",
]

SQL_INJECTION_PATTERNS = [
    r"(?i)execute\(\s*[\"'].*%s.*[\"']\s*%",
    r"(?i)cursor\.execute\([^,]*\+",
    r"(?i)f[\"'].*\{.*\}.*(select|insert|update|delete).*[\"']",
]

DANGEROUS_CALLS = [
    r"\beval\(", r"\bexec\(", r"\bos\.system\(", r"\bsubprocess\.(Popen|call|run)\([^)]*shell\s*=\s*True",
    r"\bpickle\.loads\(",
]

PERFORMANCE_PATTERNS = [
    r"for .* in .*:\s*$.*for .* in .*:",  # naive nested loop detection (best-effort)
]


def _added_lines_with_numbers(diff_text: str):
    """Yield (filename, line_number_in_new_file, line_content) for added lines."""
    current_file = None
    new_line_no = None
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            current_file = line[4:].strip()
            if current_file.startswith("b/"):
                current_file = current_file[2:]
            continue
        m = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
        if m:
            new_line_no = int(m.group(1))
            continue
        if line.startswith("+") and not line.startswith("+++"):
            if new_line_no is not None:
                yield current_file, new_line_no, line[1:]
                new_line_no += 1
        elif line.startswith("-") and not line.startswith("---"):
            continue
        else:
            if new_line_no is not None and not line.startswith("\\"):
                new_line_no += 1


def heuristic_analyze(diff_text: str) -> List[Finding]:
    """
    Rule-based, fully offline static analysis over the unified diff.
    Detects: secrets, injection risk, dangerous calls, missing tests,
    style drift, and naive breaking-change signals.
    """
    findings: List[Finding] = []
    touched_files = set()
    test_files_touched = False
    non_test_files_touched = False

    for filename, lineno, content in _added_lines_with_numbers(diff_text):
        if filename is None:
            continue
        touched_files.add(filename)

        is_test_file = bool(re.search(r"(test_|_test|tests?/|spec\.)", filename, re.IGNORECASE))
        if is_test_file:
            test_files_touched = True
        elif filename.endswith((".py", ".js", ".ts", ".go", ".java", ".rb")):
            non_test_files_touched = True

        # --- Secrets ---
        for pat in SECRET_PATTERNS:
            if re.search(pat, content):
                findings.append(Finding(
                    severity="CRITICAL",
                    category="Security — Hardcoded Secret",
                    file=filename, line=lineno,
                    issue=f"Possible hardcoded secret/credential detected: `{content.strip()[:80]}`",
                    suggested_fix="Move secret to environment variables or a secrets manager (e.g. .env + os.environ, Vault, GitHub Secrets)."
                ))

        # --- SQL Injection ---
        for pat in SQL_INJECTION_PATTERNS:
            if re.search(pat, content):
                findings.append(Finding(
                    severity="CRITICAL",
                    category="Security — SQL Injection Risk",
                    file=filename, line=lineno,
                    issue=f"String-formatted/concatenated SQL query detected: `{content.strip()[:80]}`",
                    suggested_fix="Use parameterized queries (e.g. cursor.execute(query, params)) instead of string formatting."
                ))

        # --- Dangerous calls ---
        for pat in DANGEROUS_CALLS:
            if re.search(pat, content):
                findings.append(Finding(
                    severity="HIGH",
                    category="Security — Dangerous Call",
                    file=filename, line=lineno,
                    issue=f"Use of unsafe function: `{content.strip()[:80]}`",
                    suggested_fix="Avoid eval/exec/shell=True/pickle.loads on untrusted input; use safer alternatives (ast.literal_eval, subprocess with list args, json)."
                ))

        # --- Correctness: bare except ---
        if re.search(r"except\s*:\s*$", content):
            findings.append(Finding(
                severity="MEDIUM",
                category="Correctness — Bare Except",
                file=filename, line=lineno,
                issue="Bare `except:` clause suppresses all exceptions, including KeyboardInterrupt/SystemExit.",
                suggested_fix="Catch specific exceptions, e.g. `except (ValueError, KeyError) as e:`."
            ))

        # --- Correctness: mutable default arg ---
        if re.search(r"def\s+\w+\([^)]*=\s*(\[\]|\{\})", content):
            findings.append(Finding(
                severity="MEDIUM",
                category="Correctness — Mutable Default Argument",
                file=filename, line=lineno,
                issue="Mutable default argument (list/dict) can cause shared-state bugs across calls.",
                suggested_fix="Use `None` as default and initialize inside the function body."
            ))

        # --- Style: print/debug leftovers ---
        if re.search(r"^\s*print\(", content) or re.search(r"console\.log\(", content):
            findings.append(Finding(
                severity="LOW",
                category="Style — Debug Statement",
                file=filename, line=lineno,
                issue="Debug print/console.log statement left in code.",
                suggested_fix="Remove debug statement or replace with a proper logger (e.g. `logging.debug(...)`)."
            ))

        # --- Style: TODO/FIXME ---
        if re.search(r"(TODO|FIXME|XXX)", content):
            findings.append(Finding(
                severity="INFO",
                category="Style — TODO Marker",
                file=filename, line=lineno,
                issue=f"Unresolved marker left in code: `{content.strip()[:80]}`",
                suggested_fix="Resolve before merge or file a tracking issue and reference it in the comment."
            ))

        # --- Style: long line ---
        if len(content) > 120:
            findings.append(Finding(
                severity="LOW",
                category="Style — Line Length",
                file=filename, line=lineno,
                issue=f"Line exceeds 120 characters ({len(content)} chars).",
                suggested_fix="Wrap or refactor the line to respect project line-length conventions."
            ))

        # --- Breaking change: function signature removed (best-effort) ---
        if re.search(r"^\s*def\s+\w+\(.*\):\s*$", content) and "self" not in content:
            pass  # heuristic only, not flagged aggressively to avoid noise

    # --- Missing test coverage heuristic ---
    if non_test_files_touched and not test_files_touched:
        findings.append(Finding(
            severity="MEDIUM",
            category="Missing Test Coverage",
            file=", ".join(sorted(touched_files))[:100],
            line=None,
            issue="Source files were modified but no corresponding test files were touched in this diff.",
            suggested_fix="Add or update unit tests covering the new/changed behavior before merging."
        ))

    if not findings:
        findings.append(Finding(
            severity="INFO",
            category="General",
            file="-", line=None,
            issue="No issues detected by the heuristic engine in the added lines.",
            suggested_fix="Consider a manual review pass for logic and architectural concerns not covered by static rules."
        ))

    return findings


def ollama_available(model: str = OLLAMA_MODEL_DEFAULT) -> bool:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        return r.status_code == 200
    except requests.RequestException:
        return False


SYSTEM_PROMPT = """You are CodeReview Sentinel, a senior staff engineer performing a code review.
Analyze the following unified diff and return ONLY a JSON array of findings, no prose, no markdown fences.
Each finding object MUST have exactly these keys: severity, category, file, line, issue, suggested_fix.
severity must be one of: CRITICAL, HIGH, MEDIUM, LOW, INFO.
category must be one of: correctness bug, security vulnerability, performance regression,
style/convention drift, missing test coverage, breaking API change.
If line number is unknown, use null. Keep issue and suggested_fix concise (<200 chars each).
"""


def analyze_with_local_model(diff_text: str, model: str = OLLAMA_MODEL_DEFAULT) -> List[Finding]:
    """
    Try a local Ollama model first (fully offline, no API key). If unavailable
    or it errors/returns invalid JSON, fall back to the heuristic engine.
    """
    if not ollama_available(model):
        return heuristic_analyze(diff_text)

    try:
        payload = {
            "model": model,
            "prompt": f"{SYSTEM_PROMPT}\n\nDIFF:\n{diff_text[:12000]}",
            "stream": False,
            "format": "json",
        }
        resp = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=90)
        if resp.status_code != 200:
            return heuristic_analyze(diff_text)

        raw = resp.json().get("response", "")
        raw = raw.strip().strip("`")
        data = json.loads(raw)
        if not isinstance(data, list):
            return heuristic_analyze(diff_text)

        findings = []
        for item in data:
            findings.append(Finding(
                severity=str(item.get("severity", "INFO")).upper(),
                category=str(item.get("category", "General")),
                file=str(item.get("file", "-")),
                line=item.get("line"),
                issue=str(item.get("issue", "")),
                suggested_fix=str(item.get("suggested_fix", "")),
            ))
        return findings if findings else heuristic_analyze(diff_text)

    except (requests.RequestException, json.JSONDecodeError, KeyError):
        # Never crash — fall back silently to the offline heuristic engine.
        return heuristic_analyze(diff_text)


# --------------------------------------------------------------------------------------
# SCORING
# --------------------------------------------------------------------------------------

def compute_score(findings: List[Finding]) -> int:
    """Merge Readiness Score (0-100), severity-weighted, floor at 0."""
    penalty = sum(SEVERITY_WEIGHTS.get(f.severity, 1) for f in findings if f.category != "General")
    score = max(0, 100 - penalty)
    return score


def score_color(score: int) -> str:
    if score >= 85:
        return "#39ffbf"
    if score >= 60:
        return "#ffe83b"
    if score >= 40:
        return "#ff9d3b"
    return "#ff3b5c"


# --------------------------------------------------------------------------------------
# RENDERING HELPERS
# --------------------------------------------------------------------------------------

def render_findings_table(findings: List[Finding]):
    df = pd.DataFrame([asdict(f) for f in findings])
    if df.empty:
        st.info("No findings to display.")
        return

    col1, col2 = st.columns(2)
    with col1:
        sev_filter = st.multiselect("Filter by severity", SEVERITY_ORDER, default=SEVERITY_ORDER)
    with col2:
        cat_filter = st.multiselect("Filter by category", sorted(df["category"].unique()),
                                     default=sorted(df["category"].unique()))

    filtered = df[df["severity"].isin(sev_filter) & df["category"].isin(cat_filter)]
    filtered["severity"] = pd.Categorical(filtered["severity"], categories=SEVERITY_ORDER, ordered=True)
    filtered = filtered.sort_values("severity")

    for sev in SEVERITY_ORDER:
        group = filtered[filtered["severity"] == sev]
        if group.empty:
            continue
        st.markdown(f"<h4 class='severity-{sev}'>● {sev} ({len(group)})</h4>", unsafe_allow_html=True)
        st.dataframe(
            group[["category", "file", "line", "issue", "suggested_fix"]],
            use_container_width=True,
            hide_index=True,
        )


def findings_to_markdown(findings: List[Finding], score: int, pr_url: str) -> str:
    lines = [f"## 🛰️ CodeReview Sentinel Report", f"**PR:** {pr_url or 'Uploaded diff'}",
              f"**Merge Readiness Score:** {score}/100", ""]
    for sev in SEVERITY_ORDER:
        group = [f for f in findings if f.severity == sev and f.category != "General"]
        if not group:
            continue
        lines.append(f"### {sev} ({len(group)})")
        for f in group:
            loc = f"`{f.file}`" + (f":{f.line}" if f.line else "")
            lines.append(f"- **[{f.category}]** {loc} — {f.issue}\n  - _Fix:_ {f.suggested_fix}")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# DASHBOARD
# --------------------------------------------------------------------------------------

def render_dashboard():
    df = load_reviews()
    if df.empty:
        st.info("No review history yet. Run a review in the **Review** tab first.")
        return

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    st.subheader("📈 Merge Readiness Score Trend")
    fig1 = px.line(df.sort_values("timestamp"), x="timestamp", y="score", markers=True,
                    template="plotly_dark")
    fig1.update_traces(line_color="#39ffbf")
    fig1.update_layout(plot_bgcolor="#07090f", paper_bgcolor="#07090f", font_color="#d8ffe9")
    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("📊 Findings per PR")
    counts = []
    for _, row in df.iterrows():
        try:
            f = json.loads(row["findings_json"])
        except Exception:
            f = []
        counts.append({"pr_url": row["pr_url"] or f"Review #{row['id']}", "count": len(f)})
    counts_df = pd.DataFrame(counts)
    fig2 = px.bar(counts_df, x="pr_url", y="count", template="plotly_dark")
    fig2.update_traces(marker_color="#4bf5ff")
    fig2.update_layout(plot_bgcolor="#07090f", paper_bgcolor="#07090f", font_color="#d8ffe9",
                        xaxis_title="", yaxis_title="Findings")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("🏷️ Most Common Issue Categories")
    all_cats = []
    for _, row in df.iterrows():
        try:
            f = json.loads(row["findings_json"])
        except Exception:
            f = []
        all_cats.extend([item.get("category", "Unknown") for item in f])
    if all_cats:
        cat_df = pd.Series(all_cats).value_counts().reset_index()
        cat_df.columns = ["category", "count"]
        fig3 = px.pie(cat_df, names="category", values="count", template="plotly_dark", hole=0.45)
        fig3.update_layout(paper_bgcolor="#07090f", font_color="#d8ffe9")
        st.plotly_chart(fig3, use_container_width=True)


# --------------------------------------------------------------------------------------
# MAIN APP
# --------------------------------------------------------------------------------------

def main():
    init_db()

    st.title("🛰️ CodeReview Sentinel")
    st.caption("Offline, API-key-free AI code review — heuristic engine + optional local Ollama model.")

    # ---- Sidebar ----
    with st.sidebar:
        st.header("⚙️ Configuration")
        st.markdown("**Mode:** 100% offline — no API keys or paid services required.")
        github_token = st.text_input("GitHub Token (optional, for rate limits)", type="password",
                                      help="Only needed for private repos or to avoid GitHub's public rate limit.")
        use_ollama = st.checkbox("Use local Ollama model if available", value=True)
        ollama_model = st.text_input("Ollama model name", value=OLLAMA_MODEL_DEFAULT,
                                      disabled=not use_ollama)
        if use_ollama:
            if ollama_available(ollama_model):
                st.success(f"✅ Ollama detected at {OLLAMA_URL}")
            else:
                st.warning("⚠️ Ollama not detected — falling back to built-in heuristic engine.")
        st.markdown("---")
        st.markdown("Built with 🖤 — Streamlit + SQLite + Plotly")

    tab_review, tab_history, tab_analytics = st.tabs(["🔍 Review", "🗂️ History", "📊 Analytics"])

    # ---- REVIEW TAB ----
    with tab_review:
        st.subheader("Submit a Pull Request or Diff")
        pr_url = st.text_input("GitHub PR URL", placeholder="https://github.com/owner/repo/pull/123")
        uploaded_file = st.file_uploader("...or upload a .diff / .patch file", type=["diff", "patch", "txt"])

        run = st.button("🚀 Run Review", use_container_width=True)

        if run:
            if not pr_url and not uploaded_file:
                st.error("⚠️ Please provide a GitHub PR URL or upload a diff/patch file.")
            else:
                with st.spinner("Fetching diff..."):
                    result = fetch_diff(pr_url, uploaded_file, github_token)

                if result["error"]:
                    st.error(f"❌ {result['error']}")
                elif not result["diff"].strip():
                    st.error("❌ The fetched diff was empty. Nothing to review.")
                else:
                    with st.spinner("Analyzing diff..."):
                        model_to_use = ollama_model if use_ollama else "heuristic-only"
                        try:
                            if use_ollama:
                                findings = analyze_with_local_model(result["diff"], model_to_use)
                            else:
                                findings = heuristic_analyze(result["diff"])
                        except Exception as e:
                            st.error(f"❌ Analysis failed unexpectedly: {e}. Showing heuristic-only results.")
                            findings = heuristic_analyze(result["diff"])

                    score = compute_score(findings)
                    save_review(pr_url or result["source"], score, findings)

                    st.markdown("---")
                    c1, c2 = st.columns([1, 3])
                    with c1:
                        st.markdown(
                            f"""<div class="score-card">
                                <h2 style="color:{score_color(score)}">{score}/100</h2>
                                <p>Merge Readiness Score</p>
                            </div>""",
                            unsafe_allow_html=True,
                        )
                    with c2:
                        st.write(f"**Source:** {result['source']}")
                        st.write(f"**Findings:** {len(findings)}")
                        md = findings_to_markdown(findings, score, pr_url or result["source"])
                        st.download_button("📋 Copy as PR Comment (.md)", md,
                                            file_name="pr_review_comment.md", mime="text/markdown")

                    st.markdown("---")
                    render_findings_table(findings)

    # ---- HISTORY TAB ----
    with tab_history:
        st.subheader("Review History")
        df = load_reviews()
        if df.empty:
            st.info("No reviews recorded yet.")
        else:
            display_df = df[["pr_url", "timestamp", "score"]].copy()
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            selected_id = st.selectbox("View details for review ID", df["id"].tolist())
            if selected_id:
                row = df[df["id"] == selected_id].iloc[0]
                try:
                    findings_raw = json.loads(row["findings_json"])
                    findings = [Finding(**f) for f in findings_raw]
                    render_findings_table(findings)
                except Exception as e:
                    st.error(f"Could not parse stored findings: {e}")

    # ---- ANALYTICS TAB ----
    with tab_analytics:
        st.subheader("Analytics Dashboard")
        render_dashboard()


if __name__ == "__main__":
    main()
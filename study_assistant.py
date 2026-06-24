import streamlit as st
import fitz
import faiss
import numpy as np
import ollama
import json
import hashlib
import os
import random
from datetime import datetime
from json_repair import repair_json
from sentence_transformers import SentenceTransformer

# Plotly is used for the progress chart — install with: pip install plotly
import plotly.graph_objects as go

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="AI Study Assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# CUSTOM CSS — warm academic aesthetic
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@400;600;700&family=Source+Sans+3:wght@300;400;600&display=swap');

html, body, [class*="css"] { font-family: 'Source Sans 3', sans-serif; }
h1, h2, h3, .stSubheader  { font-family: 'Lora', serif !important; }

.metric-card {
    background: linear-gradient(135deg, #0f3460, #533483);
    border-radius: 16px;
    padding: 1.4rem 1.2rem;
    text-align: center;
    box-shadow: 0 8px 24px rgba(0,0,0,0.25);
    border: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 1rem;
}
.metric-value {
    font-family: 'Lora', serif;
    font-size: 2.4rem;
    font-weight: 700;
    color: #f0c060;
    line-height: 1;
}
.metric-label {
    color: rgba(255,255,255,0.6);
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.3rem;
}
.motivation-emoji { font-size: 4rem; text-align: center; display: block; }
.motivation-title {
    font-family: 'Lora', serif;
    font-size: 1.6rem;
    font-weight: 700;
    text-align: center;
    margin: 0.5rem 0;
}
.motivation-msg {
    text-align: center;
    color: rgba(255,255,255,0.75);
    font-size: 1rem;
    line-height: 1.6;
}
.score-badge {
    background: linear-gradient(135deg, #f0c060, #e07b39);
    color: #1a1a2e;
    font-family: 'Lora', serif;
    font-size: 2rem;
    font-weight: 700;
    border-radius: 50px;
    padding: 0.4rem 1.8rem;
    display: inline-block;
    margin: 1rem auto;
}
.badge-row { text-align: center; }
</style>
""", unsafe_allow_html=True)

# ==================================================
# STORAGE HELPERS
# ==================================================

USERS_FILE    = "users.json"
PROGRESS_FILE = "progress.json"


def load_json(path):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def get_user_progress(username):
    return load_json(PROGRESS_FILE).get(username, [])


def save_quiz_result(username, score, total, difficulty):
    progress  = load_json(PROGRESS_FILE)
    user_data = progress.get(username, [])
    user_data.append({
        "quiz_number": len(user_data) + 1,
        "score":       score,
        "total":       total,
        "percentage":  round((score / total) * 100, 1),
        "difficulty":  difficulty,
        "date":        datetime.now().strftime("%d %b %Y, %H:%M"),
    })
    progress[username] = user_data
    save_json(PROGRESS_FILE, progress)

# ==================================================
# MOTIVATIONAL DIALOG
# ==================================================

MESSAGES = {
    "low":    [
        ("Don't Give Up! 💪",    "Every expert was once a beginner. Review the material and try again — you've got this!"),
        ("Keep Pushing! 🔥",     "Stumbling is part of learning. Each quiz makes you stronger. Come back and crush it!"),
    ],
    "mid":    [
        ("Good Work! ⭐",         "You're making real progress. A little more focus and you'll be acing these quizzes!"),
        ("Solid Effort! 📈",     "More than half right — that's momentum! Keep studying and watch your score climb."),
    ],
    "high":   [
        ("Great Job! 🎯",         "You're clearly mastering this material. Keep that streak alive!"),
        ("Impressive! 🏆",        "Almost perfect — your hard work is paying off. One more push and you'll own it!"),
    ],
    "perfect":[
        ("PERFECT SCORE! 🌟",    "You absolutely crushed it! You've fully mastered this topic — incredible work!"),
        ("Outstanding! 🥇",      "Flawless performance! You're at the top — now help others get here too!"),
    ],
}


@st.dialog("Quiz Complete!")
def show_motivation_popup(score, total, difficulty):
    percentage = (score / total) * 100
    st.balloons()

    if   percentage == 100: tier, emoji = "perfect", "🌟"
    elif percentage >= 70:  tier, emoji = "high",    "🎯"
    elif percentage >= 40:  tier, emoji = "mid",     "📈"
    else:                   tier, emoji = "low",     "💪"

    title, msg = random.choice(MESSAGES[tier])

    st.markdown(f"<span class='motivation-emoji'>{emoji}</span>",    unsafe_allow_html=True)
    st.markdown(f"<p class='motivation-title'>{title}</p>",          unsafe_allow_html=True)
    st.markdown(
        f"<div class='badge-row'><span class='score-badge'>{score}/{total}</span></div>",
        unsafe_allow_html=True
    )
    st.markdown(f"<p class='motivation-msg'>{msg}</p>",              unsafe_allow_html=True)
    st.progress(int(percentage))
    st.caption(f"Difficulty: **{difficulty}** · Score: **{percentage:.0f}%**")

    if st.button("Continue →", use_container_width=True, type="primary"):
        st.session_state.pop("show_popup", None)
        st.rerun()

# ==================================================
# LOGIN PAGE
# ==================================================

def show_login_page():
    st.markdown("<br><br>", unsafe_allow_html=True)
    col_l, col_c, col_r = st.columns([1, 1.4, 1])
    with col_c:
        st.markdown("## 📚 AI Study Assistant")
        st.markdown("*Track your learning journey — login or register to begin.*")
        st.divider()

        tab_login, tab_reg = st.tabs(["Login", "Register"])

        with tab_login:
            uname = st.text_input("Username", key="li_u", placeholder="your username")
            pwd   = st.text_input("Password", type="password", key="li_p", placeholder="••••••••")
            if st.button("Login", type="primary", use_container_width=True):
                users = load_json(USERS_FILE)
                if uname in users and users[uname] == hash_password(pwd):
                    st.session_state.logged_in = True
                    st.session_state.username  = uname
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

        with tab_reg:
            new_u  = st.text_input("Choose Username", key="reg_u", placeholder="pick a username")
            new_p  = st.text_input("Choose Password", type="password", key="reg_p", placeholder="••••••••")
            new_p2 = st.text_input("Confirm Password", type="password", key="reg_p2", placeholder="••••••••")
            if st.button("Create Account", type="primary", use_container_width=True):
                if not new_u or not new_p:
                    st.error("Username and password cannot be empty.")
                elif new_p != new_p2:
                    st.error("Passwords do not match.")
                else:
                    users = load_json(USERS_FILE)
                    if new_u in users:
                        st.error("Username already exists.")
                    else:
                        users[new_u] = hash_password(new_p)
                        save_json(USERS_FILE, users)
                        st.success("Account created! You can now login. ✅")

# ==================================================
# STUDENT DASHBOARD
# ==================================================

def show_dashboard(username):
    st.title(f"📊 Dashboard — {username}")
    records = get_user_progress(username)

    if not records:
        st.info("No quiz attempts yet. Complete a quiz to see your progress here!")
        return

    # ── Summary metrics ──────────────────────────────────────────────────────
    total_quizzes = len(records)
    avg_score     = sum(r["score"]      for r in records) / total_quizzes
    avg_pct       = sum(r["percentage"] for r in records) / total_quizzes
    best_pct      = max(r["percentage"] for r in records)

    c1, c2, c3, c4 = st.columns(4)
    for col, val, label in [
        (c1, str(total_quizzes),   "Quizzes Taken"),
        (c2, f"{avg_score:.1f}",   "Avg Correct Answers"),
        (c3, f"{avg_pct:.0f}%",    "Average Score"),
        (c4, f"{best_pct:.0f}%",   "Personal Best"),
    ]:
        col.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{val}</div>
            <div class='metric-label'>{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Progress graph ────────────────────────────────────────────────────────
    st.subheader("📈 Progress Over Time")

    quiz_nums    = [r["quiz_number"] for r in records]
    scores       = [r["score"]       for r in records]
    totals       = [r["total"]       for r in records]
    pcts         = [r["percentage"]  for r in records]
    difficulties = [r["difficulty"]  for r in records]
    dates        = [r["date"]        for r in records]

    hover_text = [
        f"Quiz #{n}<br>Score: {s}/{t} ({p}%)<br>{d}<br>Difficulty: {diff}"
        for n, s, t, p, d, diff in zip(quiz_nums, scores, totals, pcts, dates, difficulties)
    ]

    diff_colour  = {"Easy": "#0de286", "Medium": "#f6b737", "Hard": "#e92020"}
    point_colours = [diff_colour.get(d, "#a0a0ff") for d in difficulties]

    fig = go.Figure()

    # Shaded area under curve
    fig.add_trace(go.Scatter(
        x=quiz_nums, y=scores,
        fill="tozeroy", fillcolor="rgba(240,192,96,0.10)",
        line=dict(color="rgba(0,0,0,0)"),
        showlegend=False, hoverinfo="skip",
    ))

    # Main score line
    fig.add_trace(go.Scatter(
        x=quiz_nums, y=scores,
        mode="lines+markers",
        name="Correct Answers",
        line=dict(color="#f0c060", width=3, shape="spline"),
        marker=dict(size=12, color=point_colours, line=dict(color="#1a1a2e", width=2)),
        text=hover_text,
        hovertemplate="%{text}<extra></extra>",
    ))

    # 80 % target line
    target_scores = [round(t * 0.8, 1) for t in totals]
    fig.add_trace(go.Scatter(
        x=quiz_nums, y=target_scores,
        mode="lines", name="80% Target",
        line=dict(color="#60d0a0", width=1.5, dash="dot"),
        hoverinfo="skip",
    ))

    fig.update_layout(
        plot_bgcolor  ="rgba(15,52,96,0.15)",
        paper_bgcolor ="rgba(0,0,0,0)",
        font=dict(color="rgba(255,255,255,0.75)", family="Source Sans 3"),
        xaxis=dict(
            title="Quiz Number", tickmode="linear", dtick=1,
            gridcolor="rgba(255,255,255,0.06)", zeroline=False,
        ),
        yaxis=dict(
            title="Correct Answers",
            gridcolor="rgba(255,255,255,0.06)", zeroline=False,
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.05)",
            bordercolor="rgba(255,255,255,0.1)", borderwidth=1,
        ),
        margin=dict(l=10, r=10, t=20, b=10),
        height=380,
        hovermode="x unified",
    )

    st.plotly_chart(fig, use_container_width=True)
    st.caption("🟢 Easy  🟡 Medium  🔴 Hard — dot colours represent quiz difficulty · dashed line = 80% target")

    # ── History table ─────────────────────────────────────────────────────────
    st.subheader("📋 Quiz History")
    header_cols = st.columns([1, 2, 2, 2, 2, 2])
    for col, h in zip(header_cols, ["#", "Date", "Score", "%", "Difficulty", "Grade"]):
        col.markdown(f"**{h}**")
    st.divider()

    def grade(p):
        if p >= 90: return "🌟 A+"
        if p >= 80: return "✅ A"
        if p >= 70: return "👍 B"
        if p >= 60: return "📘 C"
        if p >= 50: return "⚠️ D"
        return "❌ F"

    for r in reversed(records):
        cols = st.columns([1, 2, 2, 2, 2, 2])
        cols[0].write(r["quiz_number"])
        cols[1].write(r["date"])
        cols[2].write(f"{r['score']}/{r['total']}")
        cols[3].write(f"{r['percentage']}%")
        cols[4].write(r["difficulty"])
        cols[5].write(grade(r["percentage"]))

# ==================================================
# EMBEDDING MODEL
# ==================================================

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embed_model = load_model()

# ==================================================
# PDF HELPERS
# ==================================================

def extract_text(pdf):
    try:
        doc  = fitz.open(stream=pdf.read(), filetype="pdf")
        return "".join(page.get_text() for page in doc)
    except:
        return ""


def chunk_text(text, chunk_size=200):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]


def create_embeddings(chunks):
    return np.array(embed_model.encode(chunks)).astype("float32")


def create_index(embeddings):
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index


def search(query, index, chunks, k=3):
    q_emb = np.array(embed_model.encode([query])).astype("float32")
    _, I  = index.search(q_emb, k)
    return [chunks[i] for i in I[0]]


def ask_llm(prompt):
    response = ollama.chat(
        model="qwen3:14b",
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"]

# ==================================================
# ANSWER MATCHING
# ==================================================

def strip_prefix(s):
    s = s.strip()
    for p in ["a. ", "b. ", "c. ", "d. ", "a) ", "b) ", "c) ", "d) ",
              "a.", "b.", "c.", "d.", "a)", "b)", "c)", "d)"]:
        if s.lower().startswith(p):
            return s[len(p):].strip()
    return s


def answers_match(selected, correct, options):
    selected, correct = selected.strip(), correct.strip()
    if selected.lower() == correct.lower():
        return True
    letter_map = {"a": 0, "b": 1, "c": 2, "d": 3}
    if correct.lower() in letter_map and options:
        idx = letter_map[correct.lower()]
        if idx < len(options) and selected.lower() == options[idx].lower():
            return True
    s_norm = strip_prefix(selected).lower()
    c_norm = strip_prefix(correct).lower()
    if s_norm == c_norm:
        return True
    if c_norm and (c_norm in s_norm or s_norm in c_norm):
        return True
    return False

# ==================================================
# GATE: REQUIRE LOGIN
# ==================================================

if not st.session_state.get("logged_in"):
    show_login_page()
    st.stop()

# ==================================================
# SIDEBAR (authenticated)
# ==================================================

username = st.session_state.username

with st.sidebar:
    st.markdown(f"### 👋 Hello, **{username}**")
    records = get_user_progress(username)
    if records:
        last_pct = records[-1]["percentage"]
        total_q  = len(records)
        st.caption(f"Quizzes taken: **{total_q}** · Last score: **{last_pct}%**")
    else:
        st.caption("No quizzes completed yet.")
    st.divider()

    mode = st.selectbox(
        "Choose Feature",
        ["Ask Questions", "Summarize PDF", "Generate Quiz", "📊 My Dashboard"]
    )
    st.divider()

    if st.button("Logout", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# ==================================================
# DASHBOARD MODE
# ==================================================

if mode == "📊 My Dashboard":
    show_dashboard(username)
    st.stop()

# ==================================================
# MAIN APP TITLE
# ==================================================

st.title("📚 AI Study Assistant")

# ==================================================
# PDF UPLOAD
# ==================================================

uploaded = st.file_uploader("Upload PDF", type="pdf")

if uploaded:
    new_file = uploaded.name
    if st.session_state.get("processed_file") != new_file:
        with st.spinner("Processing PDF..."):
            text = extract_text(uploaded)
            if text == "":
                st.error("Could not read PDF")
                st.stop()
            chunks     = chunk_text(text)
            embeddings = create_embeddings(chunks)
            index      = create_index(embeddings)

            st.session_state.text           = text
            st.session_state.chunks         = chunks
            st.session_state.index          = index
            st.session_state.processed      = True
            st.session_state.processed_file = new_file
            st.session_state.pop("quiz", None)
        st.success("PDF loaded successfully ✅")

# ==================================================
# ASK QUESTIONS
# ==================================================

if mode == "Ask Questions" and "processed" in st.session_state:
    question = st.text_input("Ask a Question")
    if question:
        context = search(question, st.session_state.index, st.session_state.chunks)
        prompt  = f"Answer ONLY using this context:\n\n{''.join(context)}\n\nQuestion:\n{question}"
        answer  = ask_llm(prompt)
        st.subheader("Answer")
        st.write(answer)

# ==================================================
# SUMMARIZE
# ==================================================

if mode == "Summarize PDF" and "processed" in st.session_state:
    if st.button("Generate Summary"):
        prompt  = f"Summarize clearly:\n\n{st.session_state.text[:8000]}"
        summary = ask_llm(prompt)
        st.subheader("Summary")
        st.write(summary)

# ==================================================
# GENERATE QUIZ
# ==================================================

if mode == "Generate Quiz" and "processed" in st.session_state:
    difficulty    = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
    num_questions = st.slider("Number of Questions", 5, 15, 10)

    if st.button("Generate Quiz"):
        with st.spinner("Generating Quiz..."):
            prompt = f"""
Generate {num_questions} {difficulty} multiple choice questions.

Return ONLY valid JSON, no extra text.

Format:
[
  {{
    "question": "Question text here",
    "options": ["A. option1", "B. option2", "C. option3", "D. option4"],
    "answer": "A. option1",
    "explanation": "Explanation here"
  }}
]

IMPORTANT: The "answer" field must exactly match one of the strings in "options".

Material:
{st.session_state.text[:8000]}
"""
            response = ask_llm(prompt)
            try:
                start      = response.find("[")
                end        = response.rfind("]") + 1
                fixed_json = repair_json(response[start:end])
                quiz       = json.loads(fixed_json)
                for key in list(st.session_state.keys()):
                    if key.startswith("question"):
                        del st.session_state[key]
                st.session_state.quiz       = quiz
                st.session_state.difficulty = difficulty
                st.session_state.pop("show_popup", None)
            except Exception as e:
                st.error(f"Quiz parsing error: {e}")
                st.code(response)

# ==================================================
# DISPLAY QUIZ
# ==================================================

if mode == "Generate Quiz" and "quiz" in st.session_state:
    st.subheader("Quiz")
    quiz = st.session_state.quiz

    for i, q in enumerate(quiz):
        st.write(f"### Q{i+1}. {q.get('question', f'Question {i+1}')}")
        st.radio(
            "Select Answer",
            q.get("options", []),
            key=f"question{i}",
            index=None,
        )

    if st.button("Submit Quiz", type="primary"):
        score = 0
        st.subheader("Results")

        for i, q in enumerate(quiz):
            selected    = st.session_state.get(f"question{i}", "") or ""
            correct     = q.get("answer", "")
            options     = q.get("options", [])
            explanation = q.get("explanation", "No explanation available")

            if answers_match(selected, correct, options):
                score += 1
                st.success(f"Q{i+1}: ✅ Correct")
            else:
                st.error(
                    f"Q{i+1}: ❌ Incorrect\n\n"
                    f"**Your answer:** {selected}\n\n"
                    f"**Correct answer:** {correct}"
                )
            st.info(explanation)
            st.write("---")

        difficulty = st.session_state.get("difficulty", "Medium")
        total      = len(quiz)
        percentage = (score / total) * 100

        st.header(f"Final Score: {score}/{total} ({percentage:.0f}%)")
        st.progress(int(percentage))

        # Persist result
        save_quiz_result(username, score, total, difficulty)

        # Queue motivational popup
        st.session_state.show_popup  = True
        st.session_state.popup_score = score
        st.session_state.popup_total = total
        st.session_state.popup_diff  = difficulty

# Fire motivational dialog (must live outside button block to survive reruns)
if st.session_state.get("show_popup"):
    show_motivation_popup(
        st.session_state.popup_score,
        st.session_state.popup_total,
        st.session_state.popup_diff,
    )

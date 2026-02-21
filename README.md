# 🎓 Intent Drift Detector

> An NLP-powered system that tracks how a student's **conversational intent shifts** during placement discussions — from initial excitement all the way to a final decision.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?logo=streamlit)](https://streamlit.io)
[![Model](https://img.shields.io/badge/Model-all--MiniLM--L6--v2-orange)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

---

## 📌 What It Does

Students go through distinct emotional and cognitive phases during the college placement season. This system monitors their messages in real-time and detects when their **intent drifts** from one phase to another — for example:

```
INTEREST → COMPARISON → COMPLAINT → DECISION
```

When a drift is detected, the UI flags it instantly with an alert.

---

## 🧠 How It Works

The system is built on **semantic similarity** using pre-trained sentence embeddings — no model training or labeled data required.

### Pipeline

```
User Message
     │
     ▼
Sentence-BERT Embedding        ← embeddings.py
     │
     ▼
Cosine Similarity vs Anchors   ← similarity.py
     │
     ▼
Intent Classification          ← anchors.py (reference data)
     │
     ▼
Drift Persistence Check        ← drift_detector.py
     │
     ▼
Streamlit UI Response          ← main.py
```

### Step-by-Step

1. **Anchor Embeddings** — At startup, each intent's example sentences are encoded and averaged into a single representative vector.
2. **Message Encoding** — Each user message is converted into a dense vector using Sentence-BERT (`all-MiniLM-L6-v2`).
3. **Cosine Similarity** — The message vector is compared against every intent anchor vector. The closest match wins.
4. **Confidence Check** — If the best similarity score is below the threshold (0.30), the message is classified as `unknown` and the current intent state is preserved.
5. **Drift Persistence** — A new intent must appear for `drift_persistence` consecutive turns before drift is confirmed, preventing false positives from single-turn noise.

---

## 🗂️ Project Structure

```
intent_drift_detector_/
├── src/
│   ├── anchors.py        # Intent anchor sentences — pure data, no logic
│   ├── embeddings.py     # Sentence-BERT wrapper: text → embedding tensor
│   ├── similarity.py     # cosine_similarity(a, b) → float
│   └── drift_detector.py # Core logic: classify intent, detect drift
├── main.py               # Streamlit chat UI
├── requirements.txt      # Dependencies
└── README.md
```

Each file has a **single responsibility** — making the codebase easy to navigate and explain.

---

## 🎯 Intent Classes

| Intent | What it represents |
|---|---|
| 🔵 **INTEREST** | Motivation, excitement, career aspirations |
| 🟣 **INFORMATION** | Questions about process, eligibility, salary |
| 🟤 **COMPARISON** | Evaluating options — company, role, path |
| 🔴 **COMPLAINT** | Stress, rejection, frustration, anxiety |
| 🟢 **DECISION** | Final commitment or exit from the process |

---

## ⚙️ Tech Stack

| Component | Technology |
|---|---|
| Sentence Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Similarity Metric | Cosine Similarity |
| UI | Streamlit |
| Language | Python 3.8+ |

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/intent-drift-detector.git
cd intent-drift-detector
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run main.py
```

The app will open at `http://localhost:8501`.

---

## 💬 Example Session

| Turn | User Message | Intent | Drift? |
|---|---|---|---|
| 1 | "I am really excited about placements this year" | INTEREST | — |
| 2 | "Which is better — startup or MNC?" | COMPARISON | ✅ Drift |
| 3 | "I keep getting rejected, it's exhausting" | COMPLAINT | ✅ Drift |
| 4 | "I have decided to go for higher studies" | DECISION | ✅ Drift |

---

## 🔑 Key Design Decisions

- **No training required** — Uses a pre-trained Sentence-BERT model out of the box.
- **Unknown-safe** — Messages that don't match any intent confidently are labelled `unknown` and the conversation state is preserved (no false drift).
- **Persistence guard** — Intent must change for N consecutive turns before drift is confirmed.
- **Modular codebase** — Anchors, embeddings, similarity, and drift logic are in separate files for clarity and extensibility.

---

## 📄 License

MIT License — free to use and modify.

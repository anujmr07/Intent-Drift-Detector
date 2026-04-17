# CogniGuide: Intent-Aware RAG Placement Agent

## Overview
CogniGuide is a highly advanced, intent-aware conversational agent designed to guide students through the university placement system. Unlike standard chatbots that simply answer questions, this system actively monitors the student's emotional and cognitive state (their "Intent") in real-time. It uses that intent to dynamically govern how it retrieves information from a Vector Database and heavily shapes the empathetic tone of the Large Language Model's (LLM) responses.

## Architecture Pipeline

The system is built on a modular, pipeline-driven architecture consisting of three core specialists working in sync:
1. **The Analyst (Intent Drift Detector)**: Evaluates the student's mindset.
2. **The Librarian (RAG Manager)**: Selectively searches for placement context.
3. **The Speaker (LLM Generator)**: Constructs the final response using the context and intent.

---

## 1. The Analyst: Anchor-Based Intent Drift Detection

At the heart of the system is the **Intent Drift Detector**, a locally-hosted NLP engine that requires zero internet access and zero API costs to understand user emotions. 

### Anchor-Based Classification
Instead of using massive AI models for simple classification, the system uses an efficient **Anchor-Based Semantic Router**.
* **Intent Anchors**: The system holds predefined buckets of intents (e.g., *Interest*, *Information*, *Comparison*, *Complaint*, *Decision*). Each bucket contains several "Anchor Sentences" and "Keywords" acting as a reference baseline (e.g., "I feel stressed", "ctc", "eligibility").
* **Semantic Embedding**: When a user types a message, the system utilizes the `Sentence-BERT` model (`all-MiniLM-L6-v2`) to encode the message into a high-dimensional mathematical vector.
* **Cosine Similarity Math**: The system compares the user's vector against the individual Anchor vectors and Keyword vectors. Because it relies on Semantic Mathematics rather than strict string matching, it natively understands synonyms (e.g., mapping the student's word "salary" perfectly to the anchor keyword "ctc").
* **Drift Detection**: The Analyst doesn't just classify the current message; it tracks the conversation history. If the student shifts from *Information* to *Complaint*, the system flags an official **Intent Drift**.

---

## 2. The Librarian: Intent-Routed RAG (Retrieval-Augmented Generation)

Once the Analyst determines the student's intent, that intent is passed to the RAG database wrapper. 

### Dynamic Metadata Filtering
In standard RAG applications, the system searches the entire database blindly. CogniGuide uses **Intent-Routed Retrieval**:
* The system utilizes a local **ChromaDB** vector database filled with university policy documents, placement statistics, and alumni advice. 
* Documents are tagged with `Intent Metadata` upon ingestion.
* If the student is classified under the *Complaint* intent, the database restricts its search strictly to documents tagged with support, mental health, and rejection-recovery advice. It avoids fetching useless statistical data when a student needs empathy.

This ensures the LLM is fed the exact right *type* of context material for the student's current psychological state.

---

## 3. The Speaker: Context-Aware LLM Generation

The final generation happens extremely fast using the **Groq API** running Meta's **Llama-3** open weights. 

The LLM receives a highly structured prompt containing:
1. The student's raw message.
2. The specific chunk of context retrieved by the Librarian.
3. **The Detected Intent** determined by the Analyst.

By passing the Intent to the LLM, the model knows exactly what "persona" to adopt. If the intent is *Information*, it acts like a factual registrar. If the intent is *Complaint*, it acts like an empathetic counselor. 

---

## 4. The Scribe: Persistent Student Journey Analytics

Because the system tracks "Intent Drift" continuously over a conversational session, it acts as a data pipeline for university administrators.

Whenever a drift occurs (e.g., *Interest* ➡️ *Complaint*), a modular `SessionLogger` records the event, Timestamp, and the specific message that triggered the emotional shift into a persistent JSON storage array. This enables placement cells to analyze aggregate data and visually map the "emotional journeys" of their students to identify pain points in the placement semester.

---

## Tech Stack Summary

* **NLP & Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
* **Vector Database:** `chromadb`
* **Orchestration & LLM:** `langchain`, `langchain-groq` (Llama-3 model)
* **Frontend UI:** `streamlit`
* **Core Language:** Python 3.8+

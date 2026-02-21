# drift_detector.py
# ---------------------------------------------------------------------------
# Intent Drift Detector
# Uses embeddings + cosine similarity to classify user intent each turn,
# then detects when that intent persistently changes (drift).
# ---------------------------------------------------------------------------

from src.anchors import INTENT_ANCHORS
from src.embeddings import EmbeddingModel
from src.similarity import cosine_similarity


class IntentDriftDetector:
    def __init__(
        self,
        confidence_threshold: float = 0.30,
        drift_persistence: int = 1,
    ):
        """
        confidence_threshold:
            Minimum cosine similarity to assign a known intent.
            Below this the utterance is labelled 'unknown'.

        drift_persistence:
            How many consecutive turns the new intent must appear
            before drift is confirmed (prevents noise from single-turn spikes).
        """
        self.confidence_threshold = confidence_threshold
        self.drift_persistence = drift_persistence

        # Load embedding model and pre-compute one mean vector per intent
        self.embedder = EmbeddingModel()
        self.anchor_embeddings = self._build_anchor_embeddings()

        # Conversation state
        self.intent_history = []      # confirmed intents so far
        self.candidate_intent = None  # intent being tested for persistence
        self.candidate_count = 0      # how many turns it has appeared

    # ------------------------------------------------------------------

    def _build_anchor_embeddings(self) -> dict:
        """
        Encode each intent's anchor sentences and average them into
        a single representative embedding vector per intent.
        """
        anchor_embeddings = {}
        for intent, sentences in INTENT_ANCHORS.items():
            vecs = self.embedder.encode(sentences)   # shape: (N, D)
            anchor_embeddings[intent] = vecs.mean(dim=0)  # shape: (D,)
        return anchor_embeddings

    # ------------------------------------------------------------------

    def _classify_intent(self, utterance: str):
        """
        Find the closest intent for an utterance using cosine similarity.
        Returns (intent_label, score). Label is 'unknown' if score is too low.
        """
        vec = self.embedder.encode(utterance)

        best_intent, best_score = None, -1.0
        for intent, anchor_vec in self.anchor_embeddings.items():
            score = cosine_similarity(vec, anchor_vec)
            if score > best_score:
                best_score = score
                best_intent = intent

        if best_score < self.confidence_threshold:
            return "unknown", best_score

        return best_intent, best_score

    # ------------------------------------------------------------------

    def update(self, utterance: str) -> dict:
        """
        Process one user utterance.
        Returns a structured result dict with intent info and drift flag.
        """
        detected_intent, confidence = self._classify_intent(utterance)

        result = {
            "utterance": utterance,
            "detected_intent": detected_intent,
            "confidence": round(confidence, 3),
            "intent_drift": False,
            "previous_intent": None,
            "current_intent": None,
            "explanation": None,
        }

        # ── First turn ──────────────────────────────────────────────
        if not self.intent_history:
            if detected_intent == "unknown":
                result["current_intent"] = "unknown"
                result["explanation"] = "Intent unclear on first turn."
                return result

            self.intent_history.append(detected_intent)
            result["current_intent"] = detected_intent
            result["explanation"] = "Initial intent established."
            return result

        last_intent = self.intent_history[-1]
        result["previous_intent"] = last_intent

        # ── Unknown input — keep current state, do not drift ────────
        if detected_intent == "unknown":
            result["current_intent"] = last_intent
            result["explanation"] = "Input unclear. Intent state unchanged."
            return result

        # ── Previous was unknown — now we have a valid intent ────────
        if last_intent == "unknown":
            self.intent_history.append(detected_intent)
            result["current_intent"] = detected_intent
            result["explanation"] = f"Intent identified: '{detected_intent}'."
            return result

        # ── Same intent as before — stable, no drift ─────────────────
        if detected_intent == last_intent:
            self.candidate_intent = None
            self.candidate_count = 0
            result["current_intent"] = detected_intent
            result["explanation"] = "Intent remains stable."
            return result

        # ── Different intent — check persistence before confirming ────
        if detected_intent == self.candidate_intent:
            self.candidate_count += 1
        else:
            self.candidate_intent = detected_intent
            self.candidate_count = 1

        if self.candidate_count >= self.drift_persistence:
            # Drift confirmed
            self.intent_history.append(detected_intent)
            self.candidate_intent = None
            self.candidate_count = 0

            result["intent_drift"] = True
            result["current_intent"] = detected_intent
            result["explanation"] = (
                f"Intent drift detected: '{last_intent}' → '{detected_intent}'."
            )
            return result

        # Drift candidate seen but persistence not reached yet
        result["current_intent"] = last_intent
        result["explanation"] = "Possible intent change — not yet stable."
        return result

    # ------------------------------------------------------------------

    def reset(self):
        """Clear all session state (start a fresh conversation)."""
        self.intent_history = []
        self.candidate_intent = None
        self.candidate_count = 0

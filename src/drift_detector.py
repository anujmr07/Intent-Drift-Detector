# drift_detector.py
# ---------------------------------------------------------------------------
# Intent Drift Detector
# Uses embeddings + cosine similarity to classify user intent each turn,
# then detects when that intent persistently changes (drift).
# ---------------------------------------------------------------------------

from src.anchors import INTENT_ANCHORS, INTENT_KEYWORDS
from src.embeddings import EmbeddingModel
from src.similarity import cosine_similarity
import re


class IntentDriftDetector:
    def __init__(
        self,
        confidence_threshold: float = 0.20,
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
        Encode each intent's anchor sentences AND keywords individually into 
        a list of embedding vectors. No averaging (KNN max-similarity approach).
        """
        anchor_embeddings = {}
        for intent in INTENT_ANCHORS.keys():
            sentences = INTENT_ANCHORS.get(intent, [])
            keywords = INTENT_KEYWORDS.get(intent, [])
            all_references = sentences + keywords
            
            # encode all references individually
            vecs = self.embedder.encode(all_references)   # shape: (N, D)
            # Store as a list of independent tensor vectors
            anchor_embeddings[intent] = [vec for vec in vecs]
        return anchor_embeddings

    # ------------------------------------------------------------------

    def _classify_intent(self, utterance: str):
        """
        Find the closest intent using an Offline Semantic Keyword Router:
        Tests the utterance against every individual anchor and keyword,
        returning the absolute highest match. (Max Similarity KNN).
        """
        vec = self.embedder.encode(utterance)

        best_intent, best_score = None, -1.0
        
        for intent, ref_vecs in self.anchor_embeddings.items():
            max_sim_for_intent = -1.0
            
            for ref_vec in ref_vecs:
                sim = cosine_similarity(vec, ref_vec)
                if sim > max_sim_for_intent:
                    max_sim_for_intent = sim
                    
            if max_sim_for_intent > best_score:
                best_score = max_sim_for_intent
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

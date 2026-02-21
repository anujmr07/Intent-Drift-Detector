# embeddings.py
# ---------------------------------------------------------------------------
# Embedding Model
# Wraps Sentence-BERT to convert any text string into a dense vector (tensor).
# ---------------------------------------------------------------------------

from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def encode(self, text):
        """
        Encode a single string or a list of strings into embedding tensor(s).

        Args:
            text (str | list[str]): Input text.

        Returns:
            torch.Tensor: Embedding tensor of shape (D,) for a string,
                          or (N, D) for a list of N strings.
        """
        return self.model.encode(text, convert_to_tensor=True)

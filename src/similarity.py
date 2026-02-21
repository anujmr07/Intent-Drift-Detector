# similarity.py
# ---------------------------------------------------------------------------
# Cosine Similarity
# Measures how semantically close two embedding vectors are.
# Returns a float between 0.0 (unrelated) and 1.0 (identical meaning).
# ---------------------------------------------------------------------------

from sentence_transformers import util


def cosine_similarity(vec_a, vec_b) -> float:
    """
    Compute cosine similarity between two embedding tensors.

    Args:
        vec_a: Embedding tensor for text A.
        vec_b: Embedding tensor for text B.

    Returns:
        float: Similarity score in range [0.0, 1.0].
    """
    return util.cos_sim(vec_a, vec_b).item()

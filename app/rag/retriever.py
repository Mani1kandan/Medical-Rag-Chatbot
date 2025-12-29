from sentence_transformers import SentenceTransformer, util
from app.db.mongo import load_documents_from_mongo

# 🔹 Load once at import time
_docs, _embeddings = load_documents_from_mongo()

_model = SentenceTransformer("thenlper/gte-base")


def get_relevant_chunks(query: str, top_k: int = 5):
    """
    Returns top-k relevant chunks from MongoDB-loaded documents
    """
    query_embedding = _model.encode(query, convert_to_tensor=True)

    scores = util.cos_sim(query_embedding, _embeddings)[0]
    top_results = scores.topk(k=top_k)

    results = []
    for score, idx in zip(top_results.values, top_results.indices):
        doc = _docs[int(idx)]
        results.append({
            "text": doc["text"],
            "pdf": doc["pdf"],
            "page": doc["page"],
            "images": doc.get("images", []),
            "score": float(score)
        })

    return results

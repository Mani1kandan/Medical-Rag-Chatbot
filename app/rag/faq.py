from sentence_transformers import util
import torch
from app.core.embeddings import embedder

def recommend_faqs(question, faqs, top_k=5):
    q_emb = embedder.encode(question)
    faq_embs = embedder.encode([f["question"] for f in faqs])
    scores = util.cos_sim(q_emb, faq_embs)[0]
    return [faqs[i] for i in scores.topk(top_k).indices]

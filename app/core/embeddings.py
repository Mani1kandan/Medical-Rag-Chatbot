from sentence_transformers import SentenceTransformer, CrossEncoder

embedder = SentenceTransformer("thenlper/gte-base")
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

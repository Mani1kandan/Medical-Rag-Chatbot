from pymongo import MongoClient
import torch
from app.core.config import MONGO_URL, DB_NAME, COLLECTION_NAME


def load_documents_from_mongo():
    client = MongoClient(MONGO_URL)
    collection = client[DB_NAME][COLLECTION_NAME]

    docs = list(collection.find({}, {"_id": 0}))

    embeddings = torch.tensor([doc["embedding"] for doc in docs])

    return docs, embeddings

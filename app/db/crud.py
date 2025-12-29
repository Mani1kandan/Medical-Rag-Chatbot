from datetime import datetime
from app.db.mongo import db

def load_documents():
    return list(db.documents.find())

def save_chat(question, answer, images):
    db.conversations.insert_one({
        "question": question,
        "answer": answer,
        "images": images,
        "timestamp": datetime.utcnow()
    })

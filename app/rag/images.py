from fuzzywuzzy import fuzz
from app.db.mongo import db

def find_images(answer, threshold=70):
    best = None
    score = 0
    for doc in db.documents.find():
        s = fuzz.partial_ratio(answer, doc.get("text", ""))
        if s > score and s >= threshold:
            best = doc
            score = s
    return best.get("images", []) if best else []

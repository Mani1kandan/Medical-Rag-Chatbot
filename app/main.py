from fastapi import FastAPI
from app.api.chat import router

app = FastAPI(title="Medical RAG Chatbot")
app.include_router(router)

@app.get("/")
def health():
    return {"status": "ok"}

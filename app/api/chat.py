from fastapi import APIRouter, BackgroundTasks
from app.schemas.chat import QuestionRequest
from app.agents.medbot import agent_executor

router = APIRouter()

@router.post("/ask")
def ask(req: QuestionRequest, bg: BackgroundTasks):
    response = agent_executor.invoke({"question": req.question})
    return {
        "question": req.question,
        "answer": response["output"]
    }

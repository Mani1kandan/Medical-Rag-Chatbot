# 🩺 Medical RAG Chatbot (Agentic RAG with FastAPI)

An **agent-based Retrieval-Augmented Generation (RAG) chatbot** for medical device manuals.  
The system ingests multiple PDF manuals, stores embeddings in MongoDB, and uses an **LLM agent** to dynamically decide between **internal document retrieval** and **external web search** (Tavily).

This project demonstrates **production-style architecture**, **tool-calling agents**, and **secure environment configuration**.

---

## ✨ Key Features

- PDF ingestion & chunking  
- SentenceTransformer embeddings  
- MongoDB vector storage  
- Agent-based reasoning with tool calls  
- Internal retriever tool (PDF knowledge)  
- External web search tool (Tavily)  
- Google Gemini LLM  
- FastAPI backend  
- Secure environment variable usage  

---

## 📁 Project Structure


Medical-Rag-Chatbot/
├── app/
│ ├── main.py
│ ├── core/config.py
│ ├── db/mongo.py
│ ├── rag/retriever.py
│ ├── agents/
│ │ ├── prompt.py
│ │ ├── tools.py
│ │ └── medbot.py
│ └── api/chat.py
│
├── ingest/
│ └── ingest_pdfs.py
│
├── .env.example
├── requirements.txt
└── README.md


---

## 🔐 Environment Variables Setup

### Create a `.env` file (DO NOT commit)

Create a `.env` file at the project root:

```env
# MongoDB
MONGO_URL=your mongodb url
DB_NAME=any name you want to given
COLLECTION_NAME=any name you want to given

# LLM
GOOGLE_API_KEY=your_google_gemini_api_key

# Web Search
TAVILY_API_KEY=your_tavily_api_key


### Installation
Create and activate virtual environment

###
Install dependencies
pip install -r requirements.txt


### Data Ingestion

Run ingestion only once or whenever new PDFs are added.

Place PDF manuals in a folder

Example:

data/pdfs/
├── manual1.pdf
├── manual2.pdf


### Run ingestion script

python ingest/ingest_pdfs.py \
  --pdf_dir ./data/pdfs \
  --mongo_url "<your_mongodb_url>" \
  --db_name medical_devices_github_project \
  --collection_name github_project_documents


### Running the Application

Start the FastAPI server:

uvicorn app.main:app --reload


Application will be available at:

http://127.0.0.1:8000


### Endpoint URL
http://127.0.0.1:8000/ask
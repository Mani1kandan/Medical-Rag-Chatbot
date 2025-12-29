import os
from dotenv import load_dotenv

load_dotenv()

MONGO_URL = os.getenv("MONGO_URL")
DB_NAME = os.getenv("DB_NAME", "medical_devices_github_project")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "github_project_documents")

PDF_URL_PREFIX = os.getenv("PDF_URL_PREFIX")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("OPENAI_API_BASE_URL"),  
    api_key=os.getenv("OPENAI_API_KEY")
)

embed_model = os.getenv("EMBED_MODEL", "text-embedding-3-small")
KB_FOLDER = os.getenv("KB_FOLDER", "knowledge_base")

def load_document(folder=KB_FOLDER):
    documents = []
    for filename in os.listdir(folder):
        if filename.endswith(".txt"):
            with open(os.path.join(folder, filename), "r", encoding="utf-8") as f:
                documents.append(f.read())
    return documents
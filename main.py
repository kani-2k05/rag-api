from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import io, os
from pypdf import PdfReader
import chromadb
from google import genai

# .env file ah padikkalam
if os.path.exists(".env"):
    for line in open(".env"):
        if "=" in line and not line.startswith("#"):
            k, v = line.strip().split("=", 1)
            os.environ[k.strip()] = v.strip()

app = FastAPI(title="RAG API")

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="my_docs")

class Question(BaseModel):
    question: str

@app.get("/")
def home():
    return {"message": "RAG API running", "docs": collection.count()}

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    reader = PdfReader(io.BytesIO(await file.read()))
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    chunks = [text[i:i+500] for i in range(0, len(text), 500)]
    if chunks:
        ids = [f"doc_{collection.count() + i}" for i in range(len(chunks))]
        collection.add(documents=chunks, ids=ids)
    return {"message": "PDF added", "chunks": len(chunks), "total": collection.count()}

@app.post("/ask")
def ask(q: Question):
    if collection.count() == 0:
        return {"answer": "First PDF upload pannunga"}
    results = collection.query(query_texts=[q.question], n_results=min(3,collection.count()))
    context = "\n".join(results["documents"][0])
    prompt = f"Answer only from this context:\n{context}\n\nQuestion: {q.question}"
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    return {"answer": resp.text}
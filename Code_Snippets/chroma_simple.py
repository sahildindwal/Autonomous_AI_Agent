import os
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("EMBED_MODEL")

# get the embedding of a text using embedding model
def get_embedding(text):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return response.data[0].embedding

chunks = {
    "c0": "Leave Policy - Maternity Leave\nMaternity leave is 26 weeks of paid leave for the first two children.",
    "c1": "Medical Policy - Maternity Cover\nHospitalization for childbirth is covered up to 75,000 rupees.",
    "c2": "Travel Expense - Reimbursement\nSubmit expense claims within 30 days of the trip. Approved claims are reimbursed within 15 days.",
    "c3": "Tech Docs - Deployment Windows\nProduction deployments are allowed on Tuesdays and Thursdays between 11 AM and 4 PM. Emergency deployments require approval from the CTO."
}

ids = list(chunks.keys())
documents = list(chunks.values())

embeddings = []
for doc in documents:
    embedding = get_embedding(doc)
    embeddings.append(embedding)


# Initialize Chroma client and create a collection

chroma = chromadb.PersistentClient(path="./chroma_db")

zorvex_collection = chroma.get_or_create_collection(
    name="zorvex_technology",
    configuration={
        "hnsw": {
            "space": "cosine",
        }
    }
)

zorvex_collection.upsert(  # upsert means to update or insert the documents in the collection
    ids=ids,
    documents=documents,
    embeddings=embeddings
)

query = "What is the maternity leave policy?"
query_embedding = get_embedding(query)

results = zorvex_collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)

print(results["documents"][0])
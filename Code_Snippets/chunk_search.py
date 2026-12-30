import os, numpy as np, json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")

# get embedding of a text from embedding model
def get_embedding(text):
    response = client.embeddings.create(
        model="nomic-embed-text",
        input=text
    )
    return response.data[0].embedding

# get cosine similarity b/w two vectors
def cosine_sim(emb1, emb2):
    dot_prod = np.dot(emb1, emb2)
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)

    return dot_prod/(norm1*norm2)

# Load the document
def load_doc(folder=KB_FOLDER):
    documents = []

    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)
        with open(path, "r", encoding="utf-8") as f:
            documents.append(
                {
                    "source" : filename,
                    "text" : f.read(),
                }
            )
    return documents

# adding embedding in chunks
def add_embeddings(chunks):
    for chunk in chunks:
        vector = get_embedding(chunk["text"])
        chunk["vector"] = vector

    return chunks

# Search method to search for top_k chunks similar to user_query
def search(query, chunks, top_k=3):
    query_vector = get_embedding(query)

    results = []
    for chunk in chunks:
        score = cosine_sim(query_vector, chunk["vector"])
        results.append(
            {
                "score" : float(score),
                "source" : chunk["source"],
                "chunk_id" : chunk["chunk_id"],
                "text" : chunk["text"],
                "size" : len(chunk["text"])
            }
        )

    results.sort(key=lambda rec: rec["score"], reverse=True)
    return results[:top_k]


def chunk_document(doc):
    chunks = []

    chunk_id = 0
    for part in doc["text"].split("\n\n"):  # parting on base of paragraphs in doc
        part = part.strip()
        if part:
            chunks.append(
                {
                    "source" : doc["source"],
                    "chunk_id" : chunk_id,
                    "text" : part
                }
            )
        chunk_id += 1
    return chunks

def create_chunks():
    documents = load_doc()
    chunks = []

    for doc in documents:
        chunks.extend(chunk_document(doc))

    return chunks

# testing method
def test(user_query, chunks, top_k=3):
    print(f"\nUser Query: {user_query}\n")

    results = search(user_query, chunks, top_k)

    for r in results:
        print(f"{r['score']:.2f} - {r['source']} - {r['size']} characters")
        print(f"text: {r['text']}\n")

def save_vector_store(chunks):
    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)

def load_vector_store():
    with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)   # return the list of chunks with embeddings


# lets start testing
chunks = []

if os.path.exists(VECTOR_STORE_FILE):
    chunks = load_vector_store()
    print(f"{len(chunks)} chunks have been loaded from vector store.\n")
else:
    chunks = create_chunks()
    chunks = add_embeddings(chunks)
    save_vector_store(chunks)
    print(f"Vector store has been created and saved to {VECTOR_STORE_FILE}.\n")



print(f"{len(chunks)} chunks have been embedded.\n")

user_query = "What things will I get on joining"
test(user_query, chunks, 3)
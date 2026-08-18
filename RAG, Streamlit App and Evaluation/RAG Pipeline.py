# RAG PIPELINE


import os
import pickle
import numpy as np
import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import requests
from typing import List, Dict

# SETTING UP PATHS FOR EMBEDDING MODEL, FAISS INDEX PATH, CHUNK PATH AND BEST MATCH INDEX PATH IN PICKLES 
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATA_PATH = "2.5k_dataset.jsonl"   
FAISS_INDEX_PATH = "faiss_index.bin"
CHUNKS_PATH = "text_chunks.pkl"
EMBEDDINGS_PATH = "embeddings.pkl"
BM25_INDEX_PATH = "bm25_index.pkl"


model = SentenceTransformer(EMBEDDING_MODEL_NAME)

OPENAI_API_KEY = os.getenv("****")


# DATA LOADING IN DATA FRAME AND CLEANING BY DROPPING NULL VALUES, DUPLICATES AND RESETTING INDEX AFTER CELANING 
def load_and_clean_data(file_path: str) -> pd.DataFrame:
    try:
        df = pd.read_json(file_path, lines=True)
    except Exception as e:
        print(f"Error loading data: {e}")
        return pd.DataFrame()

    if 'prompt' in df.columns and 'openscad_code' in df.columns:
        df['text'] = "Prompt: " + df['prompt'] + "\nCode: " + df['openscad_code']
    elif 'prompt' in df.columns and 'completion' in df.columns:
        df['text'] = "Prompt: " + df['prompt'] + "\nCompletion: " + df['completion']
    elif 'text' not in df.columns:
        print("Invalid dataset format.")
        return pd.DataFrame()

    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# DEFINING A FUNCTION TO GENERATE CHUNKS 
def generate_chunks(df: pd.DataFrame) -> List[Dict]:

    chunks = []
    for index, row in df.iterrows():
        chunks.append({
            "id": f"chunk_{index}",
            "contents": row['text']
        })
    return chunks


# DEFINING A FUNCTION TO CREATE INDEXES 
def create_indexes(df: pd.DataFrame, model: SentenceTransformer):
    all_chunks = generate_chunks(df)

    with open(CHUNKS_PATH, 'wb') as f:
        pickle.dump(all_chunks, f)

    # GET BM25 DATA
    chunk_contents = [chunk['contents'] for chunk in all_chunks]
    tokenized_corpus = [doc.split(" ") for doc in chunk_contents]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(BM25_INDEX_PATH, 'wb') as f:
        pickle.dump(bm25, f)

    # START EMBEDDING
    embeddings = model.encode(chunk_contents, convert_to_tensor=False)
    with open(EMBEDDINGS_PATH, 'wb') as f:
        pickle.dump(embeddings, f)

    # GET FAISS DATA 
    embeddings = np.array(embeddings).astype('float32')
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    faiss.write_index(index, FAISS_INDEX_PATH)
    print("Indexes created.")


# NOW THE RETRIEVAL PROCESS STARTS 
def hybrid_retrieval(query: str, model: SentenceTransformer, top_k: int = 5) -> List[str]:
    if not os.path.exists(FAISS_INDEX_PATH) or not os.path.exists(BM25_INDEX_PATH) or not os.path.exists(CHUNKS_PATH):
        print("Indexes missing. Run create_indexes() first.")
        return []

    faiss_index = faiss.read_index(FAISS_INDEX_PATH)
    with open(BM25_INDEX_PATH, 'rb') as f:
        bm25_index = pickle.load(f)
    with open(CHUNKS_PATH, 'rb') as f:
        all_chunks = pickle.load(f)


    query_embedding = model.encode([query]).astype('float32')            #FIASS INDEXING 
    faiss_distances, faiss_indices = faiss_index.search(query_embedding, top_k * 2)


    tokenized_query = query.split(" ")
    bm25_scores = bm25_index.get_scores(tokenized_query)              # SPARSE 
    bm25_indices = np.argsort(bm25_scores)[::-1][:top_k * 2]

    faiss_scores = 1 / (1 + faiss_distances[0])                  # NORMALIZING SCORES 

    max_bm25_score = np.max(bm25_scores) if np.max(bm25_scores) > 0 else 1
    normalized_bm25_scores = bm25_scores / max_bm25_score

    combined_scores = {}
    for i, idx in enumerate(faiss_indices[0]):
        combined_scores[all_chunks[idx]['id']] = faiss_scores[i]
    for idx in bm25_indices:
        combined_scores[all_chunks[idx]['id']] = combined_scores.get(all_chunks[idx]['id'], 0) + normalized_bm25_scores[idx]

    sorted_chunks = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    retrieved_chunks = [next(c for c in all_chunks if c['id'] == cid) for cid, _ in sorted_chunks]

    return [chunk['contents'] for chunk in retrieved_chunks]


#  GENERATION STARTS HERE, GPT 4 MINI MODEL IS SELECTED FOR GENERATION AND FEEDBACK 
def generate_response(query: str, retrieved_context: List[str]):
    if not OPENAI_API_KEY:
        return "API key missing."

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {OPENAI_API_KEY}"}
    context_text = "\n\n".join(retrieved_context)
    prompt = f"""
    You are an OpenSCAD assistant. Use examples below to generate OpenSCAD code.

    Examples:
    {context_text}

    Request: {query}
    """

    payload = {
        "model": "gpt-4o-mini",  
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.5,
    }

    try:
        resp = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Error: {e}"
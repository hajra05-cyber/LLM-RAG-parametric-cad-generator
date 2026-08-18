import os
import time
import pickle
import numpy as np
import pandas as pd

from Pipeline import hybrid_retrieval, model, CHUNKS_PATH, BM25_INDEX_PATH, FAISS_INDEX_PATH, EMBEDDINGS_PATH


EVAL_CSV = "rag_eval.csv"            
MAPPED_CSV = "rag_eval_mapped.csv"
RESULTS_CSV = "rag_eval_results.csv"
TOP_K = 5


# LOADING CHUNKS, BM25 INDEXES 
def load_chunks():
    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(f"Chunks file not found: {CHUNKS_PATH}")
    with open(CHUNKS_PATH, "rb") as f:
        all_chunks = pickle.load(f)
    # all_chunks: list of {"id":  , "contents":  }
    contents = [c["contents"] for c in all_chunks]
    content_to_id = {c["contents"]: c["id"] for c in all_chunks}
    id_to_index = {c["id"]: idx for idx, c in enumerate(all_chunks)}
    return all_chunks, contents, content_to_id, id_to_index

def load_bm25():
    if os.path.exists(BM25_INDEX_PATH):
        with open(BM25_INDEX_PATH, "rb") as f:
            bm25 = pickle.load(f)
        return bm25
    return None

def load_embeddings_or_none():
    if os.path.exists(EMBEDDINGS_PATH):
        with open(EMBEDDINGS_PATH, "rb") as f:
            embs = pickle.load(f)
        embs = np.array(embs).astype("float32")
        return embs
    return None

def cos_sim_vec(a, b):                  # COSINE SIMILARITY FUNCTION ANF FORMULA 
    denom = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return float(np.dot(a, b) / denom)



def auto_map_ground_truth(df, embeddings, all_chunks, contents):          # MAPPING OF GROUND TRUTH 
    if embeddings is None:
        print("Embeddings file not found. Computing embeddings for all chunks...")
        embeddings = model.encode(contents, convert_to_tensor=False)
        embeddings = np.array(embeddings).astype("float32")

    for i, row in df.iterrows():
        gt = str(row.get("ground_truth_id", "")).strip()
        # If blank or nan, assign automatically
        if not gt or gt.lower() == "nan" or gt.upper() == "NA":
            q = str(row["query"])
            q_emb = model.encode([q])[0].astype("float32")

            sims = embeddings @ q_emb
            norms = np.linalg.norm(embeddings, axis=1) * (np.linalg.norm(q_emb) + 1e-12)
            sims = sims / norms

            best_idx = int(np.argmax(sims))
            df.at[i, "ground_truth_id"] = all_chunks[best_idx]["id"]

    df.to_csv(MAPPED_CSV, index=False)
    print(f"Saved auto-mapped file -> {MAPPED_CSV}")
    return df



# EVALUATION FUNCTION 

def evaluate():
    if not os.path.exists(EVAL_CSV):
        print(f"Create {EVAL_CSV} with columns: query,ground_truth_id  (ground_truth_id may be blank).")
        return

    all_chunks, contents, content_to_id, id_to_index = load_chunks()
    bm25 = load_bm25()
    embeddings = load_embeddings_or_none()

    df = pd.read_csv(EVAL_CSV)
    if "ground_truth_id" not in df.columns:
        df["ground_truth_id"] = ""

    # AUTO-MAPPING BLANK GT IDs
    df = auto_map_ground_truth(df, embeddings, all_chunks, contents)

    results = []
    for idx, row in df.iterrows():
        query = str(row["query"])
        gt_id = str(row["ground_truth_id"]).strip()

    
        t0 = time.time()                                                 #  # TIME AND CALL FOR RETIRVAL 
        retrieved_contents = hybrid_retrieval(query, model, top_k=TOP_K)
        t1 = time.time()
        retrieval_time = round(t1 - t0, 4)

        retrieved_ids = []
        for rc in retrieved_contents:
            if rc in content_to_id:                   # EXACT MATCH CHECKING 
                retrieved_ids.append(content_to_id[rc])
            else:
                found = False
                for c, cid in content_to_id.items():
                    if rc.strip() == c.strip():
                        retrieved_ids.append(cid)
                        found = True
                        break
                if not found:
                    # last resort: see if rc appears inside any chunk
                    matched = None
                    rc_short = rc.strip()[:150]
                    for c, cid in content_to_id.items():
                        if rc_short in c:
                            matched = cid
                            break
                    retrieved_ids.append(matched if matched else "UNMAPPED")

        recall = 1 if gt_id in retrieved_ids else 0




# COSINE SIMILARITY CHECKING 
        cosine_with_gt = None
        if gt_id in id_to_index:
            gt_index = id_to_index[gt_id]
            gt_content = all_chunks[gt_index]["contents"]
            q_emb = model.encode([query])[0].astype("float32")
            if embeddings is not None:
                gt_emb = embeddings[gt_index]
            else:
                gt_emb = model.encode([gt_content])[0].astype("float32")
            cosine_with_gt = round(cos_sim_vec(gt_emb, q_emb), 4)



# BM25 SCORE CHECK
        bm25_score = None
        if bm25 is not None and gt_id in id_to_index:
            tokenized_query = query.split()
            bm25_scores = bm25.get_scores(tokenized_query)
            bm25_score = round(float(bm25_scores[gt_index]), 4)

        results.append({
            "query": query,
            "ground_truth_id": gt_id,
            "retrieved_ids": "|".join(map(str, retrieved_ids)),
            f"recall@{TOP_K}": recall,
            "cosine_with_gt": cosine_with_gt,
            "bm25_score": bm25_score,
            "retrieval_time_s": retrieval_time
        })

        print(f"[{idx+1}/{len(df)}] q='{query[:40]} ' recall={recall} time={retrieval_time}s")

    outdf = pd.DataFrame(results)
    outdf.to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved results -> {RESULTS_CSV}")
    # print summary
    recall_col = f"recall@{TOP_K}"
    print(" Summary ")
    print(f"Recall@{TOP_K}: {outdf[recall_col].mean():.3f}")
    print(f"Avg retrieval time: {outdf['retrieval_time_s'].mean():.3f}s")
    return outdf

if __name__ == "__main__":
    evaluate()

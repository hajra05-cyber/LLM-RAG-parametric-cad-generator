import time
import os
from Pipeline import (
    hybrid_retrieval,
    generate_response,
    model,
    load_and_clean_data,
    create_indexes,
    DATA_PATH,
    FAISS_INDEX_PATH,
    BM25_INDEX_PATH,
    CHUNKS_PATH
)

if not (os.path.exists(FAISS_INDEX_PATH) and os.path.exists(BM25_INDEX_PATH) and os.path.exists(CHUNKS_PATH)):
    print("Indexes not found. Creating indexes...")
    df = load_and_clean_data(DATA_PATH)
    if not df.empty:
        create_indexes(df, model)
        print("Indexes created successfully.")
    else:
        print("Dataset not found or empty!")
        exit()




test_queries = [
  "Create a parametric mechanical gear with 24 teeth, an outer diameter of 80mm, an inner hole of 10mm for a shaft, and a thickness of 8mm. The gear should be grey, with evenly distributed teeth generated using a for-loop, and include a fillet (rounded edge) on the outer rim"
  ]

results = []

for query in test_queries:
    print(f"\n Query: {query} ")

    start = time.time()                # KEEP TRACK OF RETRIEVAL TIME IN TEST QUERY 
    docs = hybrid_retrieval(query, model)
    retrieval_time = time.time() - start



    start = time.time()                    #TRACK GENERATION TIME 
    code = generate_response(query, docs)
    generation_time = time.time() - start

    total_time = retrieval_time + generation_time


# RESULTING SCORE PRINT AND PRINT A SUMMARY TABLE 
    print(f"Retrieval: {retrieval_time:.2f}s | Generation: {generation_time:.2f}s | Total: {total_time:.2f}s")
    results.append((query, retrieval_time, generation_time, total_time))

print("\n Summary Table")
print(f"{'Query':60} | {'Retrieval (s)':>12} | {'Generation (s)':>14} | {'Total (s)':>9}")
print("-"*100)
for query, r, g, t in results:
    print(f"{query:60} | {r:12.2f} | {g:14.2f} | {t:9.2f}")

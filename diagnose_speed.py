
import time

from helpdesk.retrieval import retrieve_documents
from helpdesk.answer_generator import generate_answer

question = "What is the minimum attendance required in each course?"

print("Starting retrieval...", flush=True)
start = time.perf_counter()

chunks = retrieve_documents(question, top_k=6)

retrieval_time = time.perf_counter() - start
print(f"Retrieval completed in {retrieval_time:.2f} seconds", flush=True)
print(f"Retrieved chunks: {len(chunks)}", flush=True)

if not chunks:
    print("No documents retrieved. Stopping.")
    raise SystemExit(1)

print("\nStarting Gemini generation...", flush=True)
start = time.perf_counter()

result = generate_answer(question, chunks)

generation_time = time.perf_counter() - start

print(f"Gemini generation completed in {generation_time:.2f} seconds")
print("\nAnswer:")
print(result.get("answer"))
print("\nDont know:", result.get("dont_know"))

print("\n========== TIMING SUMMARY ==========")
print(f"Retrieval: {retrieval_time:.2f} seconds")
print(f"Generation: {generation_time:.2f} seconds")
print(f"Total: {retrieval_time + generation_time:.2f} seconds")

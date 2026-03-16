"""
Performance Test Script untuk FTI RAG
Test speed dengan berbagai konfigurasi
"""
import time
import fti_rag as rag
import rag_config as cfg

# Test queries
TEST_QUERIES = [
    "Apa visi misi FTI UKSW?",
    "Berapa program studi di FTI?",
    "Apa itu KUKM?",
    "Siapa dekan FTI?",
    "Bagaimana sistem pembelajaran di FTI?",
]

def test_performance():
    """Run performance tests"""
    print("=" * 70)
    print("PERFORMANCE TEST - FTI RAG SYSTEM")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Model: {cfg.OLLAMA_MODEL}")
    print(f"  Context: {cfg.OLLAMA_NUM_CTX} tokens")
    print(f"  Max Predict: {cfg.OLLAMA_NUM_PREDICT} tokens")
    print(f"  Top-K: {cfg.TOPK_RERANK}")
    print(f"  Max Context Chars: {cfg.MAX_CONTEXT_CHARS}")
    print()
    
    # Initialize
    print("Initializing system...")
    start = time.time()
    rag.initialize()
    init_time = time.time() - start
    print(f"Initialization: {init_time:.2f}s\n")
    
    # Run tests
    print("Running test queries...")
    print("=" * 70)
    
    times = []
    retrieval_times = []
    llm_times = []
    
    for i, query in enumerate(TEST_QUERIES, 1):
        print(f"\n[{i}/{len(TEST_QUERIES)}] {query}")
        
        try:
            result = rag.answer_query(query, use_cache=False)  # No cache for fair test
            
            total = result['time_ms']
            ret_time = result.get('retrieval_ms', 0)
            llm_time = result.get('llm_ms', 0)
            
            times.append(total)
            retrieval_times.append(ret_time)
            llm_times.append(llm_time)
            
            print(f"  Time: {total}ms (retrieval: {ret_time}ms, LLM: {llm_time}ms)")
            print(f"  Docs: {len(result['retrieved_docs'])}")
            
            # Show answer preview
            answer_preview = result['answer'][:100].replace('\n', ' ')
            print(f"  Answer: {answer_preview}...")
            
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    if times:
        avg_total = sum(times) / len(times)
        avg_retrieval = sum(retrieval_times) / len(retrieval_times)
        avg_llm = sum(llm_times) / len(llm_times)
        
        print(f"\nAverage Times:")
        print(f"  Total: {avg_total:.0f}ms ({avg_total/1000:.2f}s)")
        print(f"  Retrieval: {avg_retrieval:.0f}ms ({avg_retrieval/1000:.2f}s)")
        print(f"  LLM: {avg_llm:.0f}ms ({avg_llm/1000:.2f}s)")
        
        print(f"\nMin/Max:")
        print(f"  Fastest: {min(times)}ms ({min(times)/1000:.2f}s)")
        print(f"  Slowest: {max(times)}ms ({max(times)/1000:.2f}s)")
        
        # Performance rating
        print(f"\nPerformance Rating:")
        if avg_total < 2000:
            rating = "EXCELLENT"
            emoji = "[OK]"
        elif avg_total < 5000:
            rating = "GOOD"
            emoji = "[OK]"
        elif avg_total < 10000:
            rating = "ACCEPTABLE"
            emoji = "[~]"
        elif avg_total < 30000:
            rating = "SLOW"
            emoji = "[!]"
        else:
            rating = "VERY SLOW"
            emoji = "[!!]"
        
        print(f"  {emoji} {rating} ({avg_total/1000:.2f}s average)")
        
        # Recommendations
        if avg_total > 5000:
            print(f"\n[!] Recommendations for better performance:")
            if avg_llm > avg_total * 0.8:
                print(f"  - LLM is the bottleneck ({avg_llm/1000:.1f}s)")
                print(f"  - Try smaller model: qwen2.5:1.5b or phi3:mini")
                print(f"  - Or pre-load model: ollama run {cfg.OLLAMA_MODEL}")
                print(f"  - Or switch to Gemini for speed")
            if cfg.MAX_CONTEXT_CHARS > 2000:
                print(f"  - Reduce MAX_CONTEXT_CHARS (currently {cfg.MAX_CONTEXT_CHARS})")
            if cfg.OLLAMA_NUM_PREDICT > 256:
                print(f"  - Reduce OLLAMA_NUM_PREDICT (currently {cfg.OLLAMA_NUM_PREDICT})")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    test_performance()


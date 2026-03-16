"""
CLI Interface untuk FTI RAG System
Simple interactive chat untuk testing
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import core as rag
from rag import config as cfg

def print_banner():
    print("\n" + "=" * 70)
    print(" "*20 + "FTI RAG CHATBOT")
    print("=" * 70)
    print("Ketik pertanyaan Anda, atau:")
    print("  'exit' / 'quit' - keluar")
    print("  'reload' - reload index")
    print("  'config' - tampilkan konfigurasi")
    print("  'stats' - tampilkan statistik")
    print("=" * 70 + "\n")

def print_stats():
    """Print system statistics"""
    corpus = rag.get_corpus_snapshot()
    print("\n[STATS] Statistik Sistem:")
    print(f"  Total dokumen: {len(corpus)}")
    
    if corpus:
        # Count by source
        sources = {}
        sections = {}
        for doc in corpus:
            src = doc.get("source", "unknown")
            sec = doc.get("section", "unknown")
            sources[src] = sources.get(src, 0) + 1
            sections[sec] = sections.get(sec, 0) + 1
        
        print(f"\n  By source:")
        for src, count in sorted(sources.items(), key=lambda x: -x[1]):
            print(f"    - {src}: {count}")
        
        print(f"\n  Top sections:")
        for sec, count in sorted(sections.items(), key=lambda x: -x[1])[:10]:
            if sec:
                print(f"    - {sec}: {count}")
    
    print()

def main():
    """Main CLI loop"""
    try:
        # Initialize
        print("Initializing RAG system...")
        rag.initialize()
        
        print_banner()
        
        # Interactive loop
        while True:
            try:
                # Get query
                query = input("\n[Anda]: ").strip()
                
                if not query:
                    continue
                
                # Commands
                ql = query.lower()
                if ql in ['exit', 'quit', 'q']:
                    print("\nTerima kasih!")
                    break
                
                if ql == 'reload':
                    print("\nReloading index...")
                    rag.build_index(force_rebuild=True)
                    print("[OK] Index reloaded!")
                    continue
                
                if ql == 'config':
                    cfg.print_config()
                    continue
                
                if ql in ['stats', 'stat', 'statistics']:
                    print_stats()
                    continue
                
                # Process query
                print("\n[Bot]: ", end="", flush=True)
                result = rag.answer_query(query)
                
                # Print answer
                print(result['answer'])
                
                # Print sources
                if result['sources']:
                    print(f"\n{result['sources']}")
                
                # Print performance metrics
                total_time = result['time_ms']
                retrieval_time = result.get('retrieval_ms', 0)
                llm_time = result.get('llm_ms', 0)
                cache_hit = result.get('cache_hit', False)
                
                if cache_hit:
                    print(f"\n[Time]: {total_time}ms [CACHED] | Docs: {len(result['retrieved_docs'])}")
                else:
                    print(f"\n[Time]: {total_time}ms (retrieval: {retrieval_time}ms, LLM: {llm_time}ms) | Docs: {len(result['retrieved_docs'])}")                
            except KeyboardInterrupt:
                print("\n\nTerima kasih!")
                break
            
            except Exception as e:
                print(f"\n[ERROR] {e}")
                if cfg.ENABLE_PERFORMANCE_LOG:
                    import traceback
                    traceback.print_exc()
    
    except KeyboardInterrupt:
        print("\n\nTerima kasih!")
        sys.exit(0)
    
    except Exception as e:
        print(f"\n[FATAL ERROR] {e}")
        if cfg.ENABLE_PERFORMANCE_LOG:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

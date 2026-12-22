# Load these two first. On Windows with Python 3.14, Python crashed at startup
# (error 0xc0000374) when they were loaded after the machine learning packages.
import zoneinfo
import pandas

import os
from src.data_pipeline.data_cleaner import LegalDataCleaner
from src.data_pipeline.chunker import HierarchicalLegalChunker
from src.retrieval.hybrid_retriever import CrossLingualRetriever
from src.rag_engine.generator import ExplainableRAGGenerator
from config import PROCESSED_DATA_PATH, CHUNKS_OUTPUT_PATH

def main():
    print("=== Nepali Legal RAG Framework ===")
    
    # 1. Run Data Pipeline if not already processed
    if not PROCESSED_DATA_PATH.exists():
        print("\n--- Phase 1: Cleaning Data ---")
        cleaner = LegalDataCleaner()
        cleaner.run()
        
    if not CHUNKS_OUTPUT_PATH.exists():
        print("\n--- Phase 2: Hierarchical Chunking ---")
        chunker = HierarchicalLegalChunker()
        chunker.process_all()
        
    # 2. Initialize Retriever & DB
    print("\n--- Phase 3: Initializing Retriever ---")
    retriever = CrossLingualRetriever()
    retriever.setup_databases()
    
    # 3. Initialize LLM Generator
    generator = ExplainableRAGGenerator()
    
    # 4. Interactive English Query Loop
    print("\n=== System Ready ===")
    while True:
        query = input("\nEnter your legal query in English (or 'exit'): ")
        if query.lower() == 'exit':
            break
            
        print("\nSearching Nepali Precedents...")
        contexts = retriever.retrieve(query, top_k=3, keywords=generator.nepali_keywords(query))
        
        if not contexts:
            print("No relevant precedents found.")
            continue
            
        print(f"Found {len(contexts)} relevant case chunks. Generating Explainable Brief...")
        
        try:
            brief = generator.generate_legal_brief(query, contexts)
            print("\n" + brief)
        except Exception as e:
            print(f"\nLLM Error (Ensure API key is set): {e}")

if __name__ == "__main__":
    main()
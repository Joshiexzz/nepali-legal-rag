import json
import os
import numpy as np
from typing import List, Dict, Any
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from rank_bm25 import BM25Okapi
from config import CHUNKS_OUTPUT_PATH, EMBEDDING_MODEL_NAME, COLLECTION_NAME, QDRANT_DB_PATH

# Checkpoint file path
CHECKPOINT_PATH = os.path.join(os.path.dirname(CHUNKS_OUTPUT_PATH), "indexing_checkpoint.json")

class CrossLingualRetriever:
    def __init__(self):
        print("Loading Cross-Lingual Embedding Model...")
        self.embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.qdrant = QdrantClient(path=str(QDRANT_DB_PATH))
        self.collection_name = COLLECTION_NAME
        self.bm25 = None
        self.chunk_metadata = []
        
    def setup_databases(self):
        collections = [c.name for c in self.qdrant.get_collections().collections]
        if self.collection_name not in collections:
            dim = getattr(self.embed_model, "get_embedding_dimension", self.embed_model.get_sentence_embedding_dimension)()
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=dim, 
                    distance=Distance.COSINE
                ),
            )
            
        # Call indexing which automatically handles new indexing or resuming checkpoints
        self._index_data()

    def _index_data(self):
        print("Indexing into Qdrant & BM25...")
        corpus_tokens = []
        
        # 1. Check for existing checkpoint
        start_line_idx = 0
        point_id_counter = 1
        
        if os.path.exists(CHECKPOINT_PATH):
            try:
                with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
                    ckpt = json.load(f)
                    start_line_idx = ckpt.get("last_processed_line_idx", 0)
                    point_id_counter = ckpt.get("next_point_id", 1)
                print(f"🔄 Checkpoint found! Resuming from Parent Document {start_line_idx}...")
            except Exception as e:
                print(f"⚠️ Could not read checkpoint ({e}), starting from beginning...")
                start_line_idx = 0
                point_id_counter = 1

        # 2. Read input chunks
        print("Reading processed chunks...")
        with open(CHUNKS_OUTPUT_PATH, "r", encoding="utf-8") as f:
            lines = f.readlines()
            
        total_parents = len(lines)
        print(f"Total Parent Documents: {total_parents}")

        # 3. Fast-load metadata & BM25 tokens for already-indexed documents (No GPU overhead)
        if start_line_idx > 0:
            print(f"⚡ Fast-loading metadata for documents 0 to {start_line_idx}...")
            for line in lines[:start_line_idx]:
                parent_data = json.loads(line)
                for child in parent_data["children"]:
                    corpus_tokens.append(child["text"].split())
                    self.chunk_metadata.append({
                        "case_id": parent_data["case_id"],
                        "parent_id": parent_data["parent_id"],
                        "parent_text": parent_data["parent_text"],
                        "metadata": parent_data["metadata"]
                    })

        # 4. If all documents are already indexed, build BM25 and finish
        if start_line_idx >= total_parents:
            print("✅ All documents are already fully indexed in Qdrant!")
            print("Building BM25 keyword index...")
            self.bm25 = BM25Okapi(corpus_tokens)
            print("✅ Indexing Complete.")
            return

        # 5. Main embedding & indexing loop starting from checkpoint
        points = []
        batch_size = 500

        with tqdm(total=total_parents, initial=start_line_idx, desc="Indexing into Qdrant", unit="doc") as pbar:
            for current_line_idx in range(start_line_idx, total_parents):
                line = lines[current_line_idx]
                parent_data = json.loads(line)
                
                for child in parent_data["children"]:
                    corpus_tokens.append(child["text"].split())
                    self.chunk_metadata.append({
                        "case_id": parent_data["case_id"],
                        "parent_id": parent_data["parent_id"],
                        "parent_text": parent_data["parent_text"],
                        "metadata": parent_data["metadata"]
                    })
                    
                    vector = self.embed_model.encode(
                        f"passage: {child['text']}", 
                        show_progress_bar=False
                    ).tolist()
                    
                    points.append(PointStruct(
                        id=point_id_counter, 
                        vector=vector,
                        payload={"parent_id": parent_data["parent_id"]}
                    ))
                    point_id_counter += 1
                    
                    if len(points) >= batch_size:
                        self.qdrant.upsert(collection_name=self.collection_name, points=points)
                        points = []
                        
                        # Save checkpoint file after successful database write
                        with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
                            json.dump({
                                "last_processed_line_idx": current_line_idx,
                                "next_point_id": point_id_counter
                            }, f)

                pbar.update(1)

        # Upsert remaining points & save final completed checkpoint
        if points:
            self.qdrant.upsert(collection_name=self.collection_name, points=points)
            
        with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "last_processed_line_idx": total_parents,
                "next_point_id": point_id_counter
            }, f)

        if not corpus_tokens:
            raise ValueError("❌ No text chunks found in hierarchical_chunks.jsonl!")
            
        print("Building BM25 keyword index...")
        self.bm25 = BM25Okapi(corpus_tokens)
        print("✅ Indexing Complete.")

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        query_vector = self.embed_model.encode(f"query: {query}").tolist()
        
        # Support both newer (1.10+) and older qdrant-client API versions
        if hasattr(self.qdrant, "query_points"):
            response = self.qdrant.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k
            )
            dense_results = response.points
        else:
            dense_results = self.qdrant.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k
            )
        
        unique_parents = {}
        for hit in dense_results:
            idx = hit.id - 1
            if idx < len(self.chunk_metadata):
                meta = self.chunk_metadata[idx]
                if meta["parent_id"] not in unique_parents:
                    unique_parents[meta["parent_id"]] = {
                        "case_id": meta["case_id"],
                        "year": meta["metadata"]["bs_year"],
                        "bench": meta["metadata"]["bench_type"],
                        "text": meta["parent_text"]
                    }
                
        return list(unique_parents.values())[:top_k]
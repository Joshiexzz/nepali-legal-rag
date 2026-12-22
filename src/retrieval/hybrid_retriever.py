import json
import os
import re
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

# How many small chunks each search returns before the two lists are combined
CANDIDATES = 20
# Standard constant for reciprocal rank fusion
RRF_K = 60

def tokenize(text: str) -> List[str]:
    """Splits text into lowercase words, without punctuation such as । and ,"""
    return re.findall(r"[\w\u0900-\u0963\u0966-\u097F]+", text.lower())

class CrossLingualRetriever:
    def __init__(self):
        print("Loading Cross-Lingual Embedding Model...")
        self.embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.qdrant = QdrantClient(path=str(QDRANT_DB_PATH))
        self.collection_name = COLLECTION_NAME
        self.bm25 = None
        self.chunk_metadata = []
        self.parents = {}  # parent_id -> metadata of that large chunk
        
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
        self.parents = {meta["parent_id"]: meta for meta in self.chunk_metadata}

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
                    corpus_tokens.append(tokenize(child["text"]))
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
                    corpus_tokens.append(tokenize(child["text"]))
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

    def _passage_text(self, parent_id: str) -> str:
        """Returns the text of a large chunk without the cut words at its ends.

        Chunks are cut by number of characters, so they can start or end in the
        middle of a word. "…" shows that the judgment goes on there.
        """
        text = self.parents[parent_id]["parent_text"]
        case_id, number = parent_id.rsplit("_P", 1)
        if int(number) > 0:
            text = "… " + text.split(maxsplit=1)[-1]
        if f"{case_id}_P{int(number) + 1}" in self.parents:
            text = text.rsplit(maxsplit=1)[0] + " …"
        return text

    def _dense_search(self, query: str) -> List[str]:
        """Searches by meaning. Returns parent ids, best first."""
        query_vector = self.embed_model.encode(f"query: {query}").tolist()
        
        # Support both newer (1.10+) and older qdrant-client API versions
        if hasattr(self.qdrant, "query_points"):
            response = self.qdrant.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=CANDIDATES
            )
            hits = response.points
        else:
            hits = self.qdrant.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=CANDIDATES
            )
        
        # Each point stores the id of its own parent. Point numbers can't be used
        # for this, because they shift when indexing is stopped and resumed.
        parent_ids = [hit.payload["parent_id"] for hit in hits]
        return list(dict.fromkeys(p for p in parent_ids if p in self.parents))

    def _keyword_search(self, text: str) -> List[str]:
        """Searches by exact Nepali words with BM25. Returns parent ids, best first."""
        # English words are skipped, because they only match Nepali text by accident
        tokens = [t for t in tokenize(text) if re.search(r"[\u0900-\u097F]", t)]
        if not tokens or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokens)
        best = np.argsort(scores)[::-1][:CANDIDATES]
        parent_ids = [self.chunk_metadata[i]["parent_id"] for i in best if scores[i] > 0]
        return list(dict.fromkeys(parent_ids))

    def retrieve(self, query: str, top_k: int = 3, keywords: str = "") -> List[Dict[str, Any]]:
        """Finds the best large chunks for a question.

        The judgments are in Nepali, so an English question shares almost no words
        with them. `keywords` holds Nepali search words for the BM25 search.
        """
        rankings = [self._dense_search(query), self._keyword_search(f"{query} {keywords}")]
        
        # Reciprocal rank fusion: a chunk scores higher the nearer it is to the top
        # of each list, and chunks found by both searches add up both scores.
        scores = {}
        for ranking in rankings:
            for rank, parent_id in enumerate(ranking, 1):
                scores[parent_id] = scores.get(parent_id, 0) + 1 / (RRF_K + rank)
        best = sorted(scores, key=scores.get, reverse=True)[:top_k]
        
        return [{
            "case_id": self.parents[p]["case_id"],
            "year": self.parents[p]["metadata"]["bs_year"],
            "bench": self.parents[p]["metadata"]["bench_type"],
            "text": self._passage_text(p)
        } for p in best]

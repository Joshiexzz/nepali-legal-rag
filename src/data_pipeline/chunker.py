import json
from typing import List, Dict, Any
from config import PROCESSED_DATA_PATH, CHUNKS_OUTPUT_PATH, MAX_PARENT_CHUNK_SIZE, CHILD_CHUNK_SIZE, CHUNK_OVERLAP

class HierarchicalLegalChunker:
    def __init__(self):
        self.parent_size = MAX_PARENT_CHUNK_SIZE
        self.child_size = CHILD_CHUNK_SIZE
        self.overlap = CHUNK_OVERLAP

    def _create_overlapping_chunks(self, text: str, chunk_size: int) -> List[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += (chunk_size - self.overlap)
        return chunks

    def chunk_case(self, case_record: Dict[str, Any]) -> List[Dict[str, Any]]:
        case_id = case_record["case_id"]
        full_text = case_record["full_text"]
        metadata = case_record["metadata"]
        hierarchical_records = []
        
        parent_texts = self._create_overlapping_chunks(full_text, self.parent_size)
        for p_idx, parent_text in enumerate(parent_texts):
            parent_id = f"{case_id}_P{p_idx}"
            child_texts = self._create_overlapping_chunks(parent_text, self.child_size)
            
            child_records = [{"child_id": f"{parent_id}_C{c_idx}", "text": c_text} 
                             for c_idx, c_text in enumerate(child_texts)]
            
            hierarchical_records.append({
                "parent_id": parent_id,
                "case_id": case_id,
                "parent_text": parent_text,
                "metadata": metadata,
                "children": child_records
            })
        return hierarchical_records

    def process_all(self):
        print("Starting Hierarchical Chunking...")
        with open(PROCESSED_DATA_PATH, "r", encoding="utf-8") as infile, \
             open(CHUNKS_OUTPUT_PATH, "w", encoding="utf-8") as outfile:
            for line in infile:
                for parent in self.chunk_case(json.loads(line)):
                    outfile.write(json.dumps(parent, ensure_ascii=False) + "\n")
        print("✅ Chunking Complete!")
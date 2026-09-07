import json
import re
import ijson
from typing import Dict, Any, Generator
from config import RAW_DATA_PATH, PROCESSED_DATA_PATH

class LegalDataCleaner:
    def __init__(self):
        self.bs_year_pattern = re.compile(r"२०[0-9]{2}")
        self.bench_pattern = re.compile(r"(संयुक्त इजलास|पूर्ण इजलास|विशेष इजलास|एकल इजलास|बृहत् पूर्ण इजलास)")

    def extract_metadata(self, case_text: str) -> Dict[str, Any]:
        header_sample = case_text[:1500]
        bench_match = self.bench_pattern.search(header_sample)
        year_match = self.bs_year_pattern.search(header_sample)
        
        return {
            "bench_type": bench_match.group(0) if bench_match else "Unspecified",
            "bs_year": year_match.group(0) if year_match else "Unknown"
        }

    def process_raw_dataset(self) -> Generator[Dict[str, Any], None, None]:
        print(f"Streaming cases from {RAW_DATA_PATH}...")
        with open(RAW_DATA_PATH, "r", encoding="utf-8") as f:
            for item in ijson.items(f, "item"):
                case_id = item.get("case_id")
                case_text = item.get("case", "")
                label = item.get("label", "")
                
                if not case_text or len(case_text.strip()) < 100 or label == ".":
                    continue
                
                metadata = self.extract_metadata(case_text)
                yield {
                    "case_id": str(case_id),
                    "full_text": case_text.strip(),
                    "headnote_summary": label.strip(),
                    "metadata": metadata
                }

    def run(self):
        PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with open(PROCESSED_DATA_PATH, "w", encoding="utf-8") as out_file:
            for clean_case in self.process_raw_dataset():
                out_file.write(json.dumps(clean_case, ensure_ascii=False) + "\n")
                count += 1
        print(f"✅ Cleaned and stored {count} legal cases.")
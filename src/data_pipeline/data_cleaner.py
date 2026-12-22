import json
import re
import ijson
from typing import Dict, Any, Generator
from config import RAW_DATA_PATH, PROCESSED_DATA_PATH

class LegalDataCleaner:
    def __init__(self):
        # Years are written in Nepali digits, like २०५३, or shortened, like ०५३.
        # In Python, \d matches Nepali digits too.
        year = r"([२2]?[०0]\d{2})(?!\d)"
        # The decision date near the top, like "फैसला मिति : २०५३।४।५"
        self.decision_date_pattern = re.compile(
            r"(?:फैसला|आदेश|निर्णय)\s*(?:भएको\s*)?(?:को\s*)?मिति\s*[:ः;\-–\s]*" + year)
        # The closing line, like "इति सम्वत् २०५३ साल"
        self.closing_date_pattern = re.compile(
            r"[इई]ति\s*(?:स[म्ंव]*[वब]त्?\s*)?" + year)
        self.bench_pattern = re.compile(r"(संयुक्त इजलास|पूर्ण इजलास|विशेष इजलास|एकल इजलास|बृहत् पूर्ण इजलास)")

    def extract_metadata(self, case_text: str) -> Dict[str, Any]:
        header_sample = case_text[:1500]
        bench_match = self.bench_pattern.search(header_sample)
        
        return {
            "bench_type": bench_match.group(0) if bench_match else "Unspecified",
            "bs_year": self.extract_year(case_text)
        }

    def extract_year(self, case_text: str) -> str:
        """Returns the year of the decision, like "2053", or "Unknown".

        The first year in the text is often the year the case was filed, so
        this looks for the decision date, then for the date in the closing line.
        """
        match = self.decision_date_pattern.search(case_text[:1500])
        if not match:
            closing_dates = list(self.closing_date_pattern.finditer(case_text))
            match = closing_dates[-1] if closing_dates else None
        if not match:
            return "Unknown"
        # int() reads Nepali digits. A short year like ०५३ means २०५३.
        return str(2000 + int(match.group(1)) % 100)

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
import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from google import genai

# Force environment variables to load from .env
load_dotenv(override=True)

class ExplainableRAGGenerator:
    def __init__(self):
        # Fetch directly from environment variables (identical to test_key.py)
        raw_key = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        self.api_key = raw_key.strip().strip("'").strip('"')

        if not self.api_key or "your_" in self.api_key.lower():
            raise ValueError(
                "❌ Invalid Gemini API key!\n"
                "Please verify that GEMINI_API_KEY is set in your .env file."
            )

        # Initialize official Google GenAI Client
        self.client = genai.Client(api_key=self.api_key)

    def generate_legal_brief(self, english_query: str, retrieved_contexts: List[Dict[str, Any]]) -> str:
        context_block = ""
        for i, ctx in enumerate(retrieved_contexts):
            context_block += f"\n--- Precedent [Case ID: {ctx['case_id']}, Year: {ctx['year']}, Bench: {ctx['bench']}] ---\n"
            context_block += f"{ctx['text'][:2000]}... (truncated)\n"
            
        prompt = f"""
You are an expert in Nepali Law. The user is asking a legal question in English.
Below are translated/original context snippets from actual Nepal Supreme Court precedents.

User Query: "{english_query}"

Contexts:
{context_block}

Task: Provide a structured legal research summary answering the user's query IN ENGLISH. 
You MUST ground your response strictly in the provided contexts. DO NOT hallucinate laws.
Every factual claim must cite the specific Case ID provided in brackets, e.g., [Case ID: 1234].

Output format:
LEGAL RESEARCH SUMMARY
────────────────────────────────
Key Legal Principles:
- Principle 1 [Case ID: X]
- Principle 2 [Case ID: Y]

Relevant Precedents:
- Case ID X (Year): Summary of how this case applies.

Evidence/Rationale:
- Quote or paraphrase the exact reasoning from the cases.
"""
        try:
            response = self.client.models.generate_content(
                model='gemini-flash-latest',
                contents=prompt
            )
            return response.text
        except Exception as e:
            return f"❌ API Error during generation: {e}"
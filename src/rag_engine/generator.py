import os
import time
from typing import List, Dict, Any
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# Force environment variables to load from .env
load_dotenv(override=True)

# Tried in this order. If one is busy, the next one answers instead.
GEMINI_MODELS = [
    "gemini-flash-latest",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]
# 503 means the model is busy, 429 means too many requests, 500 and 502 are errors
# on Google's side. They often pass quickly.
TEMPORARY_ERRORS = (429, 500, 502, 503)
WAIT_SECONDS = 4

# The longest wait for one model. A full brief takes much longer than a few keywords.
KEYWORDS_TIMEOUT = 20
BRIEF_TIMEOUT = 90
# No new model is asked after this many seconds
MAX_TOTAL_SECONDS = 240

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
        self.models = list(GEMINI_MODELS)
        self.answered_by = None  # the model that answered last

    def _ask_gemini(self, prompt: str, rounds: int, timeout: int, first_model: str = None) -> str:
        """Sends a prompt to the first Gemini model that can answer.

        Goes through the list of models once per round, with a short wait
        between rounds. `timeout` is the longest wait for one model, in seconds.
        `first_model` moves one model to the front of the list.
        Raises the last error if no model answers.
        """
        start = time.time()
        timed_out = set()
        last_error = None
        for round_number in range(rounds):
            models = [m for m in self.models if m not in timed_out]
            if first_model in models:
                models.remove(first_model)
                models.insert(0, first_model)
            if not models:
                break
            if round_number > 0:
                print(f"⏳ No Gemini model could answer. Trying again in {WAIT_SECONDS} seconds...", flush=True)
                time.sleep(WAIT_SECONDS)
            for model in models:
                if time.time() - start > MAX_TOTAL_SECONDS:
                    raise last_error
                print(f"📨 Asking {model} (waiting up to {timeout} seconds)...", flush=True)
                try:
                    response = self.client.models.generate_content(
                        model=model,
                        contents=prompt,
                        # The library counts in milliseconds
                        config=types.GenerateContentConfig(
                            http_options=types.HttpOptions(timeout=timeout * 1000)
                        )
                    )
                    print(f"🤖 Answered by {model}", flush=True)
                    self.answered_by = model
                    return response.text or ""
                except Exception as e:
                    code = getattr(e, "code", None) if isinstance(e, errors.APIError) else None
                    if code == 404:
                        # This key can't use the model, so don't try it again
                        print(f"⏭️ {model} is not available, trying the next model", flush=True)
                        self.models.remove(model)
                    elif code == 504 or "Timeout" in type(e).__name__:
                        # Not an APIError when our own time limit runs out. The library
                        # uses httpx or httpx2, so the name is checked, not the class.
                        print(f"⌛ {model} took too long, trying the next model", flush=True)
                        timed_out.add(model)
                    elif code in TEMPORARY_ERRORS:
                        print(f"⏳ {model} is busy (error {code}), trying the next model", flush=True)
                    else:
                        raise
                    # A busy or slow model matters more to the user than a missing one
                    if last_error is None or code != 404:
                        last_error = e
        raise last_error or RuntimeError("No Gemini model is available for this API key.")

    def nepali_keywords(self, english_query: str) -> str:
        """Asks Gemini for Nepali search words, for the keyword search."""
        prompt = (
            "List 3 to 6 Nepali legal terms that a Supreme Court of Nepal judgment "
            "about this question would contain. Write only the terms, in Devanagari, "
            f"separated by spaces.\n\nQuestion: {english_query}"
        )
        try:
            self.answered_by = None
            return self._ask_gemini(prompt, rounds=1, timeout=KEYWORDS_TIMEOUT)
        except Exception as e:
            print(f"⚠️ No Nepali keywords, searching by meaning only: {e}")
            return ""

    def generate_legal_brief(self, english_query: str, retrieved_contexts: List[Dict[str, Any]]) -> str:
        context_block = ""
        for i, ctx in enumerate(retrieved_contexts):
            context_block += f"\n--- Precedent [Case ID: {ctx['case_id']}, Year: {ctx['year']}, Bench: {ctx['bench']}] ---\n"
            # The whole passage, because the part that matched can be anywhere in it
            context_block += f"{ctx['text']}\n"
            
        prompt = f"""
You are an expert in Nepali Law. The user is asking a legal question in English.
Below are translated/original context snippets from actual Nepal Supreme Court precedents.

User Query: "{english_query}"

Contexts:
{context_block}

Task: Provide a structured legal research summary answering the user's query IN ENGLISH. 
You MUST ground your response strictly in the provided contexts. DO NOT hallucinate laws.
Every factual claim must cite the specific Case ID provided in brackets, e.g., [Case ID: 1234].

Before you write, decide for each passage who is speaking. A judgment first repeats what each side argued, and only later gives the court's own reasoning. One passage can hold more than one speaker:
- Petitioner or plaintiff: words like निवेदक, हामी निवेदक, वादी, पुनरावेदक, माग गर्दछौं, निवेदन गर्दछौं, भन्ने समेतको निवेदन.
- Respondent or defendant: words like विपक्षी, प्रत्यर्थी, प्रतिवादी, लिखित जवाफ, रिट खारेज गरिपाऊँ.
- Court: words like यस अदालत, यस इजलास, देखिन आयो, ठहर्छ, आदेश जारी हुने, and numbered paragraphs of reasoning. Lines that start with § are headnotes, which summarize what the court decided.
Write "The Court held" only when the passage shows the court's own reasoning. Otherwise write "The petitioner argued" or "The respondent argued". If it is not clear, write "The passage says" and add that the speaker is unclear.
Rules for Key Legal Principles:
- Use only what the court itself says. A principle that only a petitioner or respondent states does not belong there, even if they say that the court or the constitution supports it.
- Next to each principle, cite only the cases where the court itself says it. Never add a Case ID whose passage is a party's argument.
- If the court states no principle in these passages, write that instead of a list.
What a party argued goes under Arguments by the Parties. Leave that section out if there are no such arguments.
Before you finish, check every Case ID under Key Legal Principles against these rules.
Do not make a statement stronger than the passage does.

Output format (Markdown, start directly with the first heading):
### Key Legal Principles
- Principle 1 [Case ID: X]
- Principle 2 [Case ID: Y]

### Relevant Precedents
- Case ID X (Year): Summary of how this case applies, and who is speaking in the passage (court, petitioner or respondent).

### Arguments by the Parties
- The petitioner argued that ... [Case ID: X]

### Evidence and Rationale
- Quote or paraphrase the court's exact reasoning from the cases.
"""
        try:
            # The model that just suggested the keywords is not busy, so try it first
            return self._ask_gemini(prompt, rounds=2, timeout=BRIEF_TIMEOUT, first_model=self.answered_by) or "❌ Gemini returned an empty answer. Please ask again."
        except errors.APIError as e:
            if e.code in (500, 502, 503, 504):
                return "❌ All Gemini models are too busy right now. Your search worked, only the brief is missing. Please ask again in a few minutes."
            if e.code == 404:
                return "❌ None of the Gemini models in generator.py are available for your API key. Please update GEMINI_MODELS."
            if e.code == 429:
                return "❌ The request limit of your Gemini API key is reached. Please wait a minute and ask again. If it keeps failing, the daily limit may be used up."
            return f"❌ API Error during generation: {e}"
        except Exception as e:
            if "Timeout" in type(e).__name__:
                return "❌ Gemini took too long to answer. Your search worked, only the brief is missing. Please ask again in a few minutes."
            return f"❌ API Error during generation: {e}"
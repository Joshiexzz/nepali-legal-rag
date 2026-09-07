import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY")

print("Connecting using google-genai SDK...")
client = genai.Client(api_key=api_key.strip())

try:
    response = client.models.generate_content(
        model='gemini-flash-latest',
        contents='Say hello in one word.'
    )
    print("\n✅ SUCCESS! Response from Gemini:", response.text.strip())
except Exception as e:
    print("\n❌ API ERROR:", e)
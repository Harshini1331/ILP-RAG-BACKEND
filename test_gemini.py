import os
import sys
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    print("Error: GEMINI_API_KEY is not set. Add it to your environment or a .env file.")
    sys.exit(1)

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = "models/gemini-2.0-flash"
model = genai.GenerativeModel(MODEL_NAME)

response = model.generate_content("Hello Gemini! Summarize what you are in one sentence.")
prompt = "Hello Gemini! Summarize what you are in one sentence."
response = model.generate_content(prompt)

# Print a safe inspection of the returned object and common fields
print("--- Raw response repr ---")
print(repr(response))

print("\n--- Common response fields (if present) ---")
for attr in ("text", "output", "candidates", "content", "result", "outputs"):
    val = getattr(response, attr, None)
    if val:
        print(f"{attr}: {val}")

# If the SDK returns a nested structure, try to extract probable text
try:
    # some SDKs put content in response.output[0].content
    out = getattr(response, "output", None)
    if out and isinstance(out, (list, tuple)) and len(out) > 0:
        first = out[0]
        if hasattr(first, "content"):
            print("\nExtracted content:", first.content)
        elif isinstance(first, dict) and "content" in first:
            print("\nExtracted content:", first["content"])
except Exception:
    pass

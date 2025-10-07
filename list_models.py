import os
import sys
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("GEMINI_API_KEY not found; set the environment variable or create a .env file.")
    sys.exit(1)

genai.configure(api_key=api_key)

print("Calling list_models()...")
models = genai.list_models()

print(f"Found {len(models) if hasattr(models, '__len__') else 'N/A'} models (raw output):")
for i, m in enumerate(models):
    print("\n---- MODEL #{} ----".format(i+1))
    print("Type:", type(m))
    # Try common ways to inspect the object
    try:
        # many SDK objects provide to_dict()
        d = m.to_dict()
        print("to_dict():")
        for k, v in d.items():
            print(f"  {k}: {v}")
    except Exception:
        try:
            d = dict(m)
            print("as dict:")
            for k, v in d.items():
                print(f"  {k}: {v}")
        except Exception:
            try:
                d = vars(m)
                print("vars():")
                for k, v in d.items():
                    print(f"  {k}: {v}")
            except Exception:
                print("Raw object repr:", repr(m))

    # Try to extract a name if present
    name = None
    if isinstance(m, dict):
        name = m.get("name")
    else:
        name = getattr(m, "name", None)
    print("Model name (extracted):", name)

print("\nDone.")

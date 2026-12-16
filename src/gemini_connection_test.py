
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Locate project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

def test_gemini_connection():

    if not API_KEY:
        print("ERROR: Gemini API key not found.")
        print("Please check your .env file.")
        return

    client = None

    try:
        print("=" * 55)
        print("AI PERSONAL FINANCE ASSISTANT")
        print("GEMINI API CONNECTION TEST")
        print("=" * 55)

        client = genai.Client(api_key=API_KEY)

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=(
                "You are the AI assistant of a Personal Finance "
                "Assistant project. Introduce yourself in two sentences."
            )
        )

        print("\nGemini API Response:")
        print("-" * 55)
        print(response.text)

        print("\nSUCCESS: Gemini API connected successfully!")

    except Exception as error:
        print("\nGEMINI CONNECTION FAILED")
        print(f"Error type: {type(error).__name__}")

    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    test_gemini_connection()

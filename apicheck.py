
from google import genai
import os

# Get API key from environment
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not set in environment")

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model="models/gemini-3-flash-preview",
    contents="Explain how ml works in a few words",
)

print(response.text)
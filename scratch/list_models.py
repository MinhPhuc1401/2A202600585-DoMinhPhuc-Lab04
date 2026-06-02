import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://api.fireworks.ai/inference/v1",
    api_key=os.getenv("FIREWORKS_API_KEY"),
)

try:
    models = client.models.list()
    for model in sorted([m.id for m in models.data]):
        if "llama" in model or "qwen" in model or "deepseek" in model:
            print(model)
except Exception as e:
    print("Error:", e)

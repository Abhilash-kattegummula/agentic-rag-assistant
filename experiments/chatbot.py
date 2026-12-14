import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

client = Groq(api_key=api_key)
MODEL = "openai/gpt-oss-120b"

messages = [
    {"role": "system", "content": "You are a helpful, concise AI assistant. Reply in plain text only. no markdown, no headlings, no"}
]

print("AI Assistant ready. Type 'exit' to quit.\n")

while True:
    user_input = input("You: ").strip()

    if not user_input:
        continue
    if user_input.lower() in ("exit", "quit"):
        print("Goodbye!")
        break

    messages.append({"role": "user", "content": user_input})

    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            stream=True,
        )

        reply = ""
        print("\nAssistant: ", end="")
        for chunk in stream:
            piece = chunk.choices[0].delta.content or ""
            print(piece, end="", flush=True)
            reply += piece
        print("\n")

        messages.append({"role": "assistant", "content": reply})
    except Exception as e:
        print(f"\nError: {e}\n")
        messages.pop()
        
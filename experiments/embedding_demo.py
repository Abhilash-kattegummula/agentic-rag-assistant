import math

# Pretend embeddings: [about coding, about food]
chunks = {
    "I love Python programming": [0.9, 0.1],
    "Coding in Python is fun": [0.85, 0.15],
    "I like eating mangoes": [0.1, 0.9],
}
question = [0.9, 0.2]  # "Which language do I study?"


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


ranked = sorted(chunks, key=lambda c: cosine(question, chunks[c]), reverse=True)
for text in ranked:
    print(round(cosine(question, chunks[text]), 3), text)
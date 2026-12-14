import chromadb

client = chromadb.Client()
collection = client.create_collection("notes")

collection.add(
    documents=[
        "My project's secret code name is Blue Mango.",
        "I am learning AI using Python and Groq.",
        "My chatbot has three levels.",
        "The team mascot is a green parrot named Pico.",
        "I like eating mangoes.",
    ],
    ids=["1", "2", "3", "4", "5"],
)

question = "Which language am I studying with?"
results = collection.query(query_texts=[question], n_results=2)

print("Question:", question)
for text in results["documents"][0]:
    print("-", text)
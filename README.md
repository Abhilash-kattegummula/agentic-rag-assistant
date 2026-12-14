# Agentic RAG Assistant

A Retrieval-Augmented Generation (RAG) and tool-using AI assistant built with **Streamlit**, **ChromaDB**, and **Groq**. It ingests PDF documents into a local vector store and answers questions using semantic search and multi-step tool execution.

## Project Structure

    agentic-rag-assistant/
    ├── app.py               # Main Streamlit application
    ├── data/                # Local data and chat history JSON files
    ├── prompts/             # System and tool prompt templates
    ├── experiments/         # Standalone demos and CLI scripts
    ├── .env.example         # Environment variable template
    ├── .gitignore           # Excludes venv, .env, and cache files
    ├── requirements.txt     # Python dependencies
    └── README.md            # Project documentation

## Setup & Run

1. Create and activate a virtual environment:

       python -m venv venv
       venv\Scripts\activate

2. Install dependencies:

       pip install -r requirements.txt

3. Configure environment variables by copying `.env.example` to `.env` and adding your Groq API key:

       GROQ_API_KEY=your_groq_api_key_here

4. Launch the app:

       streamlit run app.py

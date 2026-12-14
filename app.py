import ast
import hashlib
import io
import json
import operator
import os
from datetime import datetime
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"
BASE = Path(__file__).parent
MAX_TOOL_ROUNDS = 5  # the agent can use tools at most 5 times per question

TOOL_RULES = """

You are an agent with three tools:
- calculator: use it for ANY arithmetic, never calculate in your head.
- get_current_time: use it when the user asks about today's date or the time.
- search_documents: use it when the question may be answered by the user's
  document (resume, notes, PDF). Search before answering, and answer only from
  what it returns. If it finds nothing relevant, say the document does not
  mention it.
For greetings and general knowledge questions, answer directly without tools."""


# ---------- Tool 1: calculator ----------
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def evaluate(node):
    """Safely work out a maths expression (no eval, so no harmful code)."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e100):
            raise ValueError("Number too large")
        return OPERATORS[type(node.op)](left, right)
    raise ValueError("Only numbers and + - * / // % ** ( ) are allowed")


def calculator(expression):
    try:
        return str(evaluate(ast.parse(expression, mode="eval").body))
    except Exception as error:
        return f"Error: {error}"


# ---------- Tool 2: current time ----------
def get_current_time():
    return datetime.now().astimezone().strftime("%A, %d %B %Y, %I:%M %p %Z")


# ---------- Reading and searching the PDF ----------
def pdf_chunks(source, size):
    chunks, current = [], ""
    for page in PdfReader(source).pages:
        for line in (page.extract_text() or "").splitlines():
            current += line.strip() + " "
            if len(current) >= size:
                chunks.append(current.strip())
                current = ""
    if current.strip():
        chunks.append(current.strip())
    return chunks


def get_chunks(file_bytes, size):
    if file_bytes is not None:  # a PDF the user uploaded
        return pdf_chunks(io.BytesIO(file_bytes), size)
    chunks = []  # otherwise use the default notes files
    txt = BASE / "notes.txt"
    if txt.exists():
        text = txt.read_text(encoding="utf-8")
        chunks += [p.strip() for p in text.split("\n\n") if p.strip()]
    pdf = BASE / "notes.pdf"
    if pdf.exists():
        chunks += pdf_chunks(pdf, size)
    return chunks


@st.cache_resource
def build_collection(file_bytes, size):
    key = hashlib.sha1((file_bytes or b"default") + str(size).encode()).hexdigest()
    chroma = chromadb.Client()
    collection = chroma.get_or_create_collection("doc_" + key[:20])
    chunks = get_chunks(file_bytes, size)
    if chunks and collection.count() == 0:
        collection.add(
            documents=chunks,
            ids=[str(i) for i in range(len(chunks))],
        )
    return collection


# ---------- Tool 3: search the document ----------
def search_documents(collection, query, max_distance):
    if collection.count() == 0:
        return "No document is loaded."
    result = collection.query(
        query_texts=[query],
        n_results=min(3, collection.count()),
    )
    found = [
        text
        for text, dist in zip(result["documents"][0], result["distances"][0])
        if dist <= max_distance
    ]
    if not found:
        return "Nothing relevant found in the document."
    return "\n---\n".join(found)


# This list tells the model which tools exist and what they need
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Calculate a maths expression exactly.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "For example: (25 * 4) + 10 / 2",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search the user's uploaded document or notes for "
            "information. Returns the most relevant passages.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look for, in a few words",
                    }
                },
                "required": ["query"],
            },
        },
    },
]


def run_tool(name, arguments, collection, max_distance):
    try:
        args = json.loads(arguments) if arguments else {}
    except json.JSONDecodeError:
        return "Error: bad arguments"
    if name == "calculator":
        return calculator(str(args.get("expression", "")))
    if name == "get_current_time":
        return get_current_time()
    if name == "search_documents":
        return search_documents(collection, str(args.get("query", "")), max_distance)
    return f"Error: unknown tool {name}"


# ---------- Prompts and history ----------
def load_prompt(name):
    return (BASE / "prompts" / f"{name}.txt").read_text(encoding="utf-8").strip()


def history_path(mode):
    return BASE / "data" / f"chat_{mode}.json"


def load_history(mode, system_prompt):
    messages = []
    path = history_path(mode)
    if path.exists():
        messages = json.loads(path.read_text(encoding="utf-8"))
    messages = [m for m in messages if m["role"] in ("user", "assistant")]
    return [{"role": "system", "content": system_prompt}] + messages


def save_history():
    history_path(mode).write_text(
        json.dumps(st.session_state.messages, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ---------- The agent loop ----------
def run_agent(history, placeholder, collection, max_distance, log):
    messages = [{"role": "system", "content": SYSTEM_PROMPT + TOOL_RULES}] + history
    answer = ""

    for _ in range(MAX_TOOL_ROUNDS):
        stream = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, stream=True
        )
        text = ""
        calls = {}

        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                text += delta.content
                placeholder.markdown(answer + text + "▌")
            # A tool request can arrive in pieces, so join them
            for part in delta.tool_calls or []:
                call = calls.setdefault(
                    part.index,
                    {"id": "", "type": "function",
                     "function": {"name": "", "arguments": ""}},
                )
                if part.id:
                    call["id"] = part.id
                if part.function and part.function.name:
                    call["function"]["name"] = part.function.name
                if part.function and part.function.arguments:
                    call["function"]["arguments"] += part.function.arguments

        answer += text
        if not calls:  # no tool needed, so this is the final answer
            placeholder.markdown(answer)
            return answer

        # The model asked for tools: run them and send the results back
        messages.append(
            {
                "role": "assistant",
                "content": text or None,
                "tool_calls": list(calls.values()),
            }
        )
        for call in calls.values():
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            placeholder.markdown(answer + f"\n\n*🔧 Using {name}...*")
            result = run_tool(name, arguments, collection, max_distance)
            log.append((name, arguments, result))
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result}
            )

    placeholder.markdown(answer)
    return answer or "I could not finish within the tool limit."


# ---------- Page ----------
st.title("My AI Agent")

prompt_files = sorted(p.stem for p in (BASE / "prompts").glob("*.txt"))
mode = st.sidebar.selectbox("Mode", prompt_files)
SYSTEM_PROMPT = load_prompt(mode)

# Upload and settings
uploaded = st.sidebar.file_uploader("Upload a PDF", type="pdf")
chunk_size = st.sidebar.select_slider(
    "Chunk size (characters)",
    options=[1, 100, 200, 300, 500, 800],
    value=300,
    help="Use 1 for lists of short facts. Use 100 to 300 for normal documents.",
)
max_distance = st.sidebar.slider(
    "Max distance (lower = stricter)", 0.5, 2.0, 1.5, 0.1
)

file_bytes = uploaded.getvalue() if uploaded else None
collection = build_collection(file_bytes, chunk_size)

if uploaded:
    st.sidebar.success(f"Reading: {uploaded.name} ({collection.count()} chunks)")
elif collection.count() > 0:
    st.sidebar.info(f"Using notes.pdf ({collection.count()} chunks)")
else:
    st.sidebar.warning(
        "No text found. If your PDF is a scanned image, it has no text to read."
    )

if st.session_state.get("mode") != mode or "messages" not in st.session_state:
    st.session_state.mode = mode
    st.session_state.messages = load_history(mode, SYSTEM_PROMPT)

if st.sidebar.button("Clear chat"):
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    save_history()
    st.rerun()

for m in st.session_state.messages:
    if m["role"] != "system":
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

# ---------- Chat ----------
if prompt := st.chat_input("Type your message"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        log = []  # remembers which tools the agent used
        try:
            history = [m for m in st.session_state.messages if m["role"] != "system"]
            reply = run_agent(history, placeholder, collection, max_distance, log)
            st.session_state.messages.append({"role": "assistant", "content": reply})
            save_history()
        except Exception as e:
            st.session_state.messages.pop()
            placeholder.error(f"Error: {e}")

    # Show what the agent did, in the sidebar
    st.sidebar.write("Tools used:")
    if log:
        for name, arguments, result in log:
            st.sidebar.code(f"{name}({arguments})\n→ {result[:300]}")
    else:
        st.sidebar.write("None")
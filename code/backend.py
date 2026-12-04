import os
import time
import math
import functools
import json
import uuid
import shutil
from pathlib import Path
from typing import TypedDict,List,Optional
from dotenv import load_dotenv

from litellm import Router
from langchain_litellm import ChatLiteLLMRouter
from langchain_huggingface import HuggingFaceEmbeddings
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph,START,END

from datasets import Dataset
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import AnswerRelevancy,ContextPrecision,Faithfulness

load_dotenv()

faithfulness = Faithfulness()
answer_relevancy = AnswerRelevancy(strictness = 1)
context_precision = ContextPrecision()

# --------------------------------------------------
# API KEYS
# --------------------------------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
DEEPINFRA_API_KEY = os.getenv("DEEPINFRA_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing from .env")


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

model_list = [
    # PRIMARY GENERATOR: Groq GPT-OSS 20B
    {
        "model_name": "generator",
        "litellm_params": {
            "model": "groq/openai/gpt-oss-20b",
            "api_key": GROQ_API_KEY,
            "temperature": 0,
            "max_tokens": 4096
        }
    },

    # GROQ GENERATOR FALLBACK: GPT-OSS 120B
    {
        "model_name": "generator_groq_120b",
        "litellm_params": {
            "model": "groq/openai/gpt-oss-120b",
            "api_key": GROQ_API_KEY,
            "temperature": 0,
            "max_tokens": 4096
        }
    },

    # PRIMARY RAGAS JUDGE: Groq GPT-OSS 20B
    {
        "model_name": "judge",
        "litellm_params": {
            "model": "groq/openai/gpt-oss-20b",
            "api_key": GROQ_API_KEY,
            "temperature": 0,
            "max_tokens": 8000
        }
    }
]


# --------------------------------------------------
# OPENROUTER QWEN JUDGE
# --------------------------------------------------

if OPENROUTER_API_KEY:
    model_list.append({
        "model_name": "judge_qwen",
        "litellm_params": {
            "model": "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
            "api_key": OPENROUTER_API_KEY,
            "temperature": 0,
            "max_tokens": 8000
        }
    })


# --------------------------------------------------
# DEEPINFRA GENERATOR AND JUDGE
# --------------------------------------------------

if DEEPINFRA_API_KEY:

    model_list.append({
        "model_name": "generator_deepinfra",
        "litellm_params": {
            "model": "deepinfra/meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "api_key": DEEPINFRA_API_KEY,
            "temperature": 0,
            "max_tokens": 4096
        }
    })

    model_list.append({
        "model_name": "judge_deepinfra",
        "litellm_params": {
            "model": "deepinfra/meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "api_key": DEEPINFRA_API_KEY,
            "temperature": 0,
            "max_tokens": 8000
        }
    })


# --------------------------------------------------
# FALLBACK CONFIGURATION
# --------------------------------------------------

fallbacks = []

# Generator: Groq 20B -> Groq 120B -> DeepInfra
generator_fallbacks = ["generator_groq_120b"]

if DEEPINFRA_API_KEY:
    generator_fallbacks.append("generator_deepinfra")

fallbacks.append({
    "generator": generator_fallbacks
})


# Judge: Groq -> Qwen -> DeepInfra
judge_fallbacks = []

if OPENROUTER_API_KEY:
    judge_fallbacks.append("judge_qwen")

if DEEPINFRA_API_KEY:
    judge_fallbacks.append("judge_deepinfra")

if judge_fallbacks:
    fallbacks.append({
        "judge": judge_fallbacks
    })


# --------------------------------------------------
# LITELLM ROUTER
# --------------------------------------------------

router = Router(
    model_list=model_list,
    fallbacks=fallbacks,
    num_retries=1
)
# Generator
model = ChatLiteLLMRouter(
    router=router,
    model_name="generator",
    temperature=0
)

# RAGAS judge
llm2forRAGAS = ChatLiteLLMRouter(
    router=router,
    model_name="judge",
    temperature=0
)


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

embeddings = load_embeddings()


ragas_llm = LangchainLLMWrapper(llm2forRAGAS)
ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

CONFIG = {
    "chunk_size": 800,
    "chunk_overlap": 100,
    "top_k": 3,
    "eval_threshold": 0.6,
    "max_retries": 2,
    "index_path": "faiss_index_2"
}


class RAGState(TypedDict):
    original_query: str
    query: str
    retrieved_docs: List[str]
    answer: str
    ground_truth: Optional[str]
    eval_score: dict
    retry_count: int
    latency_log: dict


# 
# Latency instrumentation 
def track_latency(node_name:str):
    """Decorator that logs wall - clock time for a node into state['latency_log']. """
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(state:RAGState) -> RAGState:
            start = time.perf_counter()
            result = fn(state)
            elapsed = time.perf_counter() - start
            log = dict(result.get("latency_log",state.get("latency_log",{})))
            log.setdefault(node_name,[]).append(round(elapsed, 4))
            result["latency_log"] = log
            return result
        return wrapper
    return decorator


# 
# Ingestion (run once, offline - not a graph node) 
def load_documents(file_paths:List[str]) -> List:
    docs = []
    for path in file_paths:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(path)
        elif ext in (".txt",".md"):
            loader = TextLoader(path,encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type:{ext}")
        docs.extend(loader.load())
    return docs

def build_index(
    file_paths: List[str],
    index_path: str = CONFIG["index_path"]
) -> FAISS:

    raw_docs = load_documents(file_paths)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CONFIG["chunk_size"],
        chunk_overlap=CONFIG["chunk_overlap"],
    )

    chunks = splitter.split_documents(raw_docs)

    if not chunks:
        raise ValueError("No extractable text found.")

    BATCH_SIZE = 10
    vectorstore = None

    total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"Total chunks: {len(chunks)}")
    print(f"Using local MiniLM embeddings")
    print(f"Embedding in {total_batches} batches...")

    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]
        batch_number = start // BATCH_SIZE + 1

        print(f"Embedding batch {batch_number}/{total_batches}")

        if vectorstore is None:
            vectorstore = FAISS.from_documents(batch, embeddings)
        else:
            vectorstore.add_documents(batch)

    vectorstore.save_local(index_path)

    print("FAISS index successfully created using MiniLM!")

    return vectorstore

def load_index(index_path:str = CONFIG["index_path"]) -> FAISS:
    """ Load a FAISS index from disk. """
    return FAISS.load_local(index_path, embeddings,allow_dangerous_deserialization=True)


# 
#Nodes

_vectorstore:Optional[FAISS]

def init_pipeline(index_path:str = CONFIG["index_path"]):
    """ Call once before invoking the graph - loads the FAISS index into memory. """
    global _vectorstore
    _vectorstore = load_index(index_path)

@track_latency("retrieve")
def retrieve_node(state: RAGState) -> RAGState:

    if _vectorstore is None:
        raise RuntimeError(
            "Call init_pipeline() before running the graph."
        )

    question = state["query"]

    retrieved_docs = _vectorstore.similarity_search(
        question,
        k=CONFIG["top_k"]
    )

    return {
        **state,
        "retrieved_docs": [
            doc.page_content for doc in retrieved_docs
        ]
    }

def extract_response_text(response):
    content = response.content

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("text"):
                parts.append(block["text"])

        return "\n".join(parts).strip()

    return ""

@track_latency("generate")
def generate_node(state: RAGState) -> RAGState:

    context = "\n\n".join(
        f"Passage {i+1}:\n{doc}"
        for i, doc in enumerate(state["retrieved_docs"])
    )

    prompt = f"""
You are a precise and helpful question-answering assistant
for a Retrieval-Augmented Generation (RAG) system.

Your task is to answer the user's question accurately
using the provided context.

INSTRUCTIONS:

1. Answer the exact question asked. Do not answer a different
   or broader question.

2. Use only information explicitly available in the context.
   Never introduce external knowledge, assumptions, or guesses.

3. Provide a complete answer containing the important details
   needed to address the question.

4. Include relevant names, dates, numbers, locations,
   explanations, and facts when they are present in the context.

5. Keep the answer focused and directly relevant.
   Do not include unrelated information or unnecessary explanations.

6. Do not simply copy large portions of the context.
   Formulate a clear, natural answer in your own words.

7. If the context contains only partial information,
   answer the supported part without inventing missing details.

8. If the answer cannot be found in the context, respond:
   "The answer is not available in the provided context."

9. Do not mention the retrieval process, passages,
   or that you are an AI assistant.

CONTEXT:
{context}

QUESTION:
{state["original_query"]}

ANSWER:
"""

    for attempt in range(3):

        try:
            response = model.invoke(prompt)
            answer = extract_response_text(response)

            if answer:
                return {
                    **state,
                    "answer": answer
                }

            print(
                f"[Generation warning] Empty response. "
                f"Attempt {attempt + 1}/3"
            )

            print(
                "Response metadata:",
                getattr(response, "response_metadata", {})
            )

        except Exception as e:
            print(
                f"[Generation error] Attempt "
                f"{attempt + 1}/3: {e}"
            )

    raise RuntimeError(
        "Generator returned an empty answer after 3 attempts. "
        "Question was not saved."
    )

@track_latency("evaluate")
def evaluate_node(state: RAGState) -> RAGState:
    row = {
        "question": [state["original_query"]],
        "answer": [state["answer"]],
        "contexts": [state["retrieved_docs"]],
    }

    try:
        ds = Dataset.from_dict(row)

        result = evaluate(
            ds,
            metrics=[faithfulness],
            llm=ragas_llm,
            embeddings=ragas_embeddings,
        )

        scores = {
            k: (
                round(float(v), 3)
                if v is not None and math.isfinite(float(v))
                else None
            )
            for k, v in result.scores[0].items()
        }

        return {**state, "eval_score": scores}

    except Exception as e:
        print(f"[Gate evaluation warning] {e}")
        return {
            **state,
            "eval_score": {"faithfulness": None},
        }

def rewrite_query_node(state:RAGState) -> RAGState:
    """ Ask the LLM to reformulate the query for better retrieval using the 
    weak answer as a signal of what information was missing.  """
    prompt = (
        f"The original question was : '{state['original_query']}'\n"
        f"The retrieved context was insufficient to answer it well.\n"
        f"Rewrite the question to be more specific and likely to retrieve"
        f"the right passage. Return ONLY the written question."
    )
    response = model.invoke(prompt)
    new_query = response.content.strip()

    if not new_query:
        new_query = state["original_query"] 
    return {**state,"query":new_query,"retry_count":state["retry_count"] + 1}

# Conditional edge logic 
def should_retry(state: RAGState) -> str:
    score = state["eval_score"].get("faithfulness")

    if score is None:
        return "finalize"

    try:
        score = float(score)
    except (TypeError, ValueError):
        return "finalize"

    if not math.isfinite(score):
        return "finalize"

    if (
        score < CONFIG["eval_threshold"]
        and state["retry_count"] < CONFIG["max_retries"]
    ):
        return "retry"

    return "finalize"

# 
# graph assembly

def build_graph():
    graph = StateGraph(RAGState)

    graph.add_node("retrieve",retrieve_node)
    graph.add_node("generate",generate_node)
    graph.add_node("evaluate",evaluate_node)
    graph.add_node("rewrite_query",rewrite_query_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve","generate")
    graph.add_edge("generate","evaluate")

    graph.add_conditional_edges("evaluate",should_retry,{"retry":"rewrite_query","finalize":END})
    graph.add_edge("rewrite_query","retrieve")
    
    return graph.compile()

# 
# single query entry point

def run_query(question:str,ground_truth:Optional[str] = None) -> RAGState:
    app = build_graph()
    initial_state: RAGState = {
        "original_query":question,
        "query":question,
        "retrieved_docs":[],
        "answer":"",
        "ground_truth":ground_truth,
        "eval_score":{},
        "retry_count":0,
        "latency_log":{},
    }
    return app.invoke(initial_state)

# Only use below block when run from python backend.py 

# if __name__ == "__main__":
#     # quick manual smoke test - replace with your own doc path before runnning 
#     init_pipeline()
#     result = run_query("what was the company's revenue last year?")
#     print("Answer: ", result["answer"])
#     print("Eval scores: ", result["eval_score"])
#     print("Retries: ", result["retry_count"])
#     print("Latency: ", result["latency_log"])


# ---------------------------------------------------------------------------
# Session management (append-only addition — do not modify code above this line)
# ---------------------------------------------------------------------------

SESSIONS_DIR = Path("sessions")
SESSIONS_DIR.mkdir(exist_ok=True)
SESSIONS_INDEX_FILE = SESSIONS_DIR / "sessions.json"
_vectorstore_cache: dict[str, FAISS] = {}


def _load_sessions_meta() -> dict:
    if SESSIONS_INDEX_FILE.exists():
        return json.loads(SESSIONS_INDEX_FILE.read_text())
    return {}


def _save_sessions_meta(meta: dict):
    SESSIONS_INDEX_FILE.write_text(json.dumps(meta, indent=2))


def create_session(title: str = "New chat") -> str:
    session_id = str(uuid.uuid4())[:8]
    meta = _load_sessions_meta()
    meta[session_id] = {"title": title, "has_document": False, "created_at": time.time()}
    _save_sessions_meta(meta)
    _save_messages(session_id, [])
    return session_id


def list_sessions() -> list[dict]:
    meta = _load_sessions_meta()
    return [{"session_id": sid, **info} for sid, info in
            sorted(meta.items(), key=lambda x: x[1]["created_at"], reverse=True)]


def _messages_path(session_id: str) -> Path:
    return SESSIONS_DIR / f"{session_id}_messages.json"


def _save_messages(session_id: str, messages: list[dict]):
    _messages_path(session_id).write_text(json.dumps(messages, indent=2))


def load_messages(session_id: str) -> list[dict]:
    path = _messages_path(session_id)
    return json.loads(path.read_text()) if path.exists() else []


def append_message(session_id: str, role: str, content: str):
    messages = load_messages(session_id)
    messages.append({"role": role, "content": content})
    _save_messages(session_id, messages)


def rename_session(session_id: str, title: str):
    meta = _load_sessions_meta()
    if session_id in meta:
        meta[session_id]["title"] = title
        _save_sessions_meta(meta)


def delete_session(session_id: str):
    meta = _load_sessions_meta()
    meta.pop(session_id, None)
    _save_sessions_meta(meta)
    _messages_path(session_id).unlink(missing_ok=True)
    idx_path = SESSIONS_DIR / f"{session_id}_faiss"
    if idx_path.exists():
        shutil.rmtree(idx_path)
    _vectorstore_cache.pop(session_id, None)


def attach_document_to_session(session_id: str, file_bytes: bytes, filename: str):
    import tempfile
    suffix = ".pdf" if filename.lower().endswith(".pdf") else ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    idx_path = str(SESSIONS_DIR / f"{session_id}_faiss")
    vectorstore = build_index([tmp_path], index_path=idx_path)
    os.remove(tmp_path)
    _vectorstore_cache[session_id] = vectorstore

    meta = _load_sessions_meta()
    if session_id in meta:
        meta[session_id]["has_document"] = True
        _save_sessions_meta(meta)


def _get_session_vectorstore(session_id: str):
    if session_id in _vectorstore_cache:
        return _vectorstore_cache[session_id]
    idx_path = SESSIONS_DIR / f"{session_id}_faiss"
    if idx_path.exists():
        vs = load_index(str(idx_path))
        _vectorstore_cache[session_id] = vs
        return vs
    return None


def send_message(session_id: str, question: str) -> dict:
    """RAG-only — requires a document to be attached to this session first."""
    global _vectorstore
    vs = _get_session_vectorstore(session_id)
    if vs is None:
        raise ValueError("No document attached to this session yet.")

    append_message(session_id, "user", question)
    _vectorstore = vs
    result = run_query(question)
    answer = result["answer"]
    append_message(session_id, "assistant", answer)

    return {
        "answer": answer,
        "faithfulness": result["eval_score"].get("faithfulness"),
        "retries": result["retry_count"],
    }
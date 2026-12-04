# 🚀 Self-Correcting RAG Chatbot | Evaluation-Driven Document Question Answering

An AI-powered document question-answering system built using **Retrieval-Augmented Generation (RAG)**, **LangGraph**, and **LiteLLM**. The chatbot allows users to upload PDF or TXT documents and ask questions based on their content.

Unlike a basic RAG pipeline, this project includes a self-correction mechanism that evaluates generated answers for faithfulness and retries generation when the answer does not sufficiently match the retrieved context.

The project also includes an evaluation pipeline using **RAGAS** to measure answer quality through Faithfulness, Answer Relevancy, and Context Precision.

---

## Key Features

- **Document Upload:** Upload PDF and TXT documents through a Streamlit interface.
- **Retrieval-Augmented Generation:** Retrieve relevant document chunks using FAISS vector search.
- **Local Embeddings:** Uses the `sentence-transformers/all-MiniLM-L6-v2` embedding model.
- **LLM Routing:** Uses LiteLLM Router to manage model selection and fallback providers.
- **Self-Correction:** Evaluates answer faithfulness and retries generation when the score is below the configured threshold.
- **Query Rewriting:** Rewrites questions when the generated answer does not meet the faithfulness requirement.
- **Retry Limiting:** Limits correction attempts to avoid unnecessary model calls.
- **Evaluation Pipeline:** Evaluates generated answers using RAGAS metrics.
- **Performance Tracking:** Records token usage, latency, generation retries, and estimated API costs.
- **Multi-Session Chat:** Supports separate chat sessions with stored conversation history.

---

## Architecture

The application follows a document-grounded RAG workflow with an additional verification and correction loop.

```mermaid
flowchart TD
    A[Upload PDF or TXT] --> B[Document Loading]
    B --> C[Text Chunking]
    C --> D[Embedding Model]
    D --> E[FAISS Vector Store]
    F[User Question] --> G[Question Processing]
    G --> H[Retrieve Relevant Chunks]
    E --> H
    H --> I[LLM Generation]
    I --> J[Faithfulness Evaluation]
    J --> K{Score >= 0.6?}
    K -->|Yes| L[Return Answer]
    K -->|No| M[Rewrite Query]
    M --> N{Retry Limit Reached?}
    N -->|No| H
    N -->|Yes| L
```

### How It Works

1. The user uploads a PDF or TXT document.
2. The document is loaded and divided into smaller text chunks.
3. Each chunk is converted into an embedding using the Hugging Face embedding model.
4. The embeddings are stored in a FAISS vector database.
5. When a user asks a question, the system retrieves the most relevant chunks.
6. The retrieved context is passed to the LLM to generate an answer.
7. The generated answer is evaluated for faithfulness against the retrieved context.
8. If the faithfulness score is below the configured threshold, the system rewrites the query and attempts generation again.
9. The final answer and performance information are returned to the user.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| LLM Orchestration | LangGraph |
| LLM Routing | LiteLLM Router |
| LLM Integration | LangChain |
| Primary LLM | GPT-OSS 20B through Groq |
| Fallback LLM | GPT-OSS 120B through Groq |
| Additional Providers | OpenRouter, DeepInfra (optional fallbacks) |
| Embeddings | Hugging Face Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Evaluation | RAGAS |
| Dataset | SQuAD 2.0 |
| Document Processing | LangChain Document Loaders |

---

## Evaluation Results

The system was evaluated using a dataset of **100 questions** based on SQuAD 2.0.

Three RAGAS metrics were used to measure the quality of the generated answers and retrieved context.

| Metric | Score |
|---|---:|
| Faithfulness | **0.827** |
| Answer Relevancy | **0.769** |
| Context Precision | **0.789** |

### Evaluation Coverage

| Measurement | Result |
|---|---:|
| Valid Faithfulness Scores | 100/100 |
| Valid Answer Relevancy Scores | 100/100 |
| Valid Context Precision Scores | 80/80 |
| Average Generation Retries | 0.45 |
| Generated but Not Evaluated | 0 |

**Note:** Context Precision is evaluated on the 80 answerable questions. The dataset also contains 20 unanswerable questions to test how the system handles questions without supporting information.

### Understanding the Metrics

- **Faithfulness:** Measures whether the generated answer is supported by the retrieved context.
- **Answer Relevancy:** Measures how relevant the generated answer is to the user's question.
- **Context Precision:** Measures whether the retrieved context contains relevant information for answering the question.

---

## Dataset Generation

The evaluation dataset was created using **SQuAD 2.0**.

The dataset generation process includes:

- Sampling 80 answerable questions.
- Sampling 20 unanswerable questions.
- Using a fixed random seed (`42`) for reproducibility.
- Creating a JSON evaluation dataset.
- Preparing a text corpus from the selected source passages.

The generated files are:

- `golden_squad_100.json`
- `corpus.txt`

The dataset is used to evaluate the system's ability to answer questions from relevant context and handle questions that cannot be answered from the available documents.

---

## Project Structure

```text
Self-Correcting-RAG/
│
├── faiss_index_2/          # FAISS vector index
├── results_2/              # Evaluation results
├── sessions/               # Session and chat history data
│
├── app.py                  # Streamlit application
├── backend.py              # RAG pipeline and LangGraph workflow
├── run.py                  # Dataset generation and evaluation runner
│
├── golden_squad_100.json   # Evaluation dataset
├── corpus.txt              # Document corpus
│
├── .env                    # API keys and environment variables
├── requirements.txt        # Python dependencies
└── README.md
```

*Adjust filenames and generated folders above if your repository uses different names.*

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/vivek-yadav-creator/RAG-Evaluation-Pipeline.git
cd RAG-eval
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root and add the API keys required by your configured LLM providers.

```env
GROQ_API_KEY=your_groq_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
DEEPINFRA_API_KEY=your_deepinfra_api_key
```

Only configure the providers you intend to use. Keep your API keys private and never commit your `.env` file to GitHub.

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to use the chatbot.

---

## Running the Evaluation

The project includes an evaluation runner that supports generation in batches and resumable execution.

Generate a small batch:

```bash
python run.py --max-new 5 --generate-only
```

Evaluate already generated results:

```bash
python run.py --max-new 0
```

Generate and evaluate additional questions:

```bash
python run.py --max-new 20
```

The evaluation process records generated answers, evaluation metrics, and performance information. Its resumable workflow helps avoid repeating completed work unnecessarily.

---

## Self-Correction Mechanism

One of the main components of this project is the faithfulness-based correction loop.

The system checks whether the generated answer is supported by the retrieved document context.

- If the faithfulness score meets the configured threshold, the answer is returned.
- If the score is below the threshold, the question is rewritten.
- The system retrieves relevant context again and regenerates the answer.
- The process continues until the answer passes the threshold or the maximum retry limit is reached.

The configured faithfulness threshold is **0.6**, with a maximum of **2 retries**.

This mechanism is designed to reduce unsupported answers and improve the reliability of document-based question answering.

---

## What I Learned

Through this project, I gained practical experience with:

- Building Retrieval-Augmented Generation applications.
- Implementing multi-step workflows using LangGraph.
- Integrating and routing between LLM providers using LiteLLM.
- Working with Hugging Face embedding models.
- Building vector search systems using FAISS.
- Implementing query rewriting and self-correction workflows.
- Evaluating RAG systems using RAGAS.
- Tracking LLM latency, token usage, retries, and estimated costs.
- Building interactive AI applications using Streamlit.
- Working with structured evaluation datasets and resumable evaluation pipelines.

---

## Future Improvements

- Improve retrieval quality through advanced chunking and reranking.
- Experiment with additional embedding models.
- Add support for more document formats.
- Improve conversation-aware retrieval.
- Add more evaluation metrics and larger test datasets.
- Deploy the application for public access.

---

## Project Objective

The objective of this project was to build a practical RAG-based chatbot that goes beyond basic document retrieval by incorporating answer verification, query rewriting, controlled retries, and systematic evaluation.

This project demonstrates my practical understanding of LLM application development, RAG architectures, agent workflows, and evaluation-driven AI systems.

---

**Built with Python, LangGraph, LiteLLM, FAISS, Hugging Face, RAGAS, and Streamlit.**
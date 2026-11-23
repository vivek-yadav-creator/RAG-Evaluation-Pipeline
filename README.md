🚀 RAG Chatbot with Self-Correcting Evaluation Pipeline

A document question-answering system built with LangGraph that doesn't just retrieve and generate — it evaluates its own answers for faithfulness, automatically retries when faithfulness is low, and includes a RAGAS-based evaluation pipeline to measure answer quality.

Built as a portfolio project for AI/GenAI Engineer roles, focusing on automated evaluation, self-correction, and measurable RAG performance.

---

💡 WHY THIS PROJECT IS DIFFERENT

Most RAG chatbot projects stop at retrieval and generation. This project goes further by addressing an important question:

"How do you know your RAG system is generating trustworthy answers?"

🔹 Self-correcting retrieval loop — Every generated answer is evaluated for faithfulness against its retrieved context. If the score falls below a configured threshold, the system rewrites the query and retries, with a maximum of 2 retries.

🔹 Formal evaluation pipeline — A 100-question golden dataset evaluated using RAGAS across Faithfulness, Answer Relevancy, and Context Precision.

🔹 Checkpoint-based evaluation — Generated answers and evaluation scores are saved incrementally, allowing interrupted evaluation runs to resume without repeating completed work.

🔹 Multi-provider LLM support — Uses LiteLLM Router to configure LLM providers and fallback models.

🔹 Local embeddings — Uses a Hugging Face sentence-transformer embedding model for document embeddings.

---

📊 EVALUATION RESULTS

The following results were obtained from the 100-question golden evaluation dataset, before applying additional retrieval or prompt optimization techniques.

Baseline RAGAS Scores

Metric| Score| Valid Scores
Faithfulness| 0.782| 84/100
Answer Relevancy| 0.522| 100/100
Context Precision| 0.779| 80/80

Additional Evaluation Statistics

Measurement| Result
Questions generated| 100/100
Average generation retries| 0.29
Generated but not fully evaluated| 16

Understanding the Results

- Faithfulness (0.782): Measures whether generated answers are supported by the retrieved context.
- Answer Relevancy (0.522): Measures how relevant generated answers are to the original questions.
- Context Precision (0.779): Measures whether relevant information is prioritized in the retrieved context.

The valid-score counts show that not every generated question received a valid score for every metric. In particular, 84 faithfulness scores and 80 context precision scores were valid.

These results represent the current baseline performance of the RAG pipeline.

---

⚙️ ARCHITECTURE

             User Query
                  |
                  ▼
          [ FAISS Retrieve ]
                  |
                  ▼
          [ Generate Answer ]
                  |
                  ▼
          [ Faithfulness Check ]
                  |
          Score < Threshold?
             /          \
           YES           NO
            |             |
            ▼             ▼
     [ Rewrite Query ]   Done
            |
            ▼
       Back to Retrieve
       (Maximum 2 retries)

Built using LangGraph's "StateGraph" with conditional edges controlling the retry loop.

The graph state carries the query, retrieved documents, generated answer, evaluation scores, retry count, and latency information through the pipeline.

Two-Tier Evaluation Design

1. In-graph evaluation ("evaluate_node")

- Evaluates faithfulness after answer generation.
- Checks whether the answer is supported by the retrieved context.
- Triggers query rewriting and another retrieval attempt when the score falls below the configured threshold.
- Limits retries to avoid endless generation loops.

2. Full evaluation ("run.py")

- Evaluates Faithfulness.
- Evaluates Answer Relevancy.
- Evaluates Context Precision.
- Uses incremental checkpointing to save results and resume incomplete evaluations.

Separating the faithfulness gate from the full evaluation avoids calculating all three metrics during every generation attempt.

---

🛠️ TECH STACK

Component| Technology
Orchestration| LangGraph ("StateGraph")
LLM integration| LiteLLM Router
LLM providers| Groq, OpenRouter, DeepInfra
Embeddings| Hugging Face "sentence-transformers/all-MiniLM-L6-v2"
Vector Store| FAISS
Evaluation| RAGAS
Dataset| SQuAD-based 100-question golden dataset
UI| Streamlit
Document Parsing| PyPDFLoader / TextLoader
Language| Python

---

✨ FEATURES

- Multi-session chat: Create new chats, switch between past sessions, and maintain conversation history.
- Per-session RAG: Upload PDF/TXT documents to ground answers in document content.
- RAG-only gating: Prevents ungrounded answers when no document context is available.
- Self-correction: Rewrites retrieval queries when faithfulness falls below the configured threshold.
- Transparent scoring: Tracks faithfulness and retry information.
- Checkpoint-based evaluation: Saves generated answers and evaluation scores incrementally.
- Evaluation resumption: Skips completed work when restarting an interrupted evaluation.
- Latency tracking: Measures execution time across pipeline nodes.

---

📁 PROJECT STRUCTURE

code/
│
├── app.py                  # Streamlit chatbot UI
├── backend.py              # LangGraph pipeline and session management
├── run.py                  # Golden dataset evaluation runner
├── golden_squad_100.json   # 100-question evaluation dataset
├── corpus.txt              # Source corpus
├── requirements.txt        # Python dependencies
├── .env                    # API keys and provider configuration
│
├── faiss_index/             # FAISS vector index
│
└── results/                 # Evaluation checkpoints and results
    ├── generation.jsonl
    └── eval.jsonl

---

🚀 SETUP & RUN

1. Install dependencies

pip install -r requirements.txt

2. Create a ".env" file

Add the API keys for the providers configured in your LiteLLM Router:

GROQ_API_KEY=your_groq_key
OPENROUTER_API_KEY=your_openrouter_key
DEEPINFRA_API_KEY=your_deepinfra_key

Keep your API keys private. Never upload your ".env" file to GitHub.

3. Run the chatbot

streamlit run app.py

4. Run the evaluation pipeline

python run.py

The evaluation runner generates answers, calculates RAGAS metrics, and saves results using JSONL checkpoints.

Useful Evaluation Commands

Generate only five new answers:

python run.py --max-new 5 --generate-only

Evaluate pending generated answers without generating new ones:

python run.py --max-new 0

Completed generation and evaluation checkpoints are reused when resuming.

---

⚠️ KNOWN LIMITATIONS

- Vectorstore concurrency: The current implementation uses a module-level vectorstore reference. This is suitable for the current workflow but needs refactoring for concurrent multi-user production workloads.
- Session storage: Conversation history and indexes are stored locally. A production deployment would benefit from persistent database storage and managed infrastructure.
- Model provider limits: API quotas and rate limits can affect generation and evaluation.
- Evaluation variability: LLM-as-judge scores can vary depending on the judge model and evaluation configuration.
- Incomplete metric coverage: Some generated questions did not receive valid scores for all evaluation metrics in the reported run.

---

🎯 PROJECT GOAL

The goal is not just to build another RAG chatbot, but to develop an evaluation-driven RAG system where answer quality can be measured rather than assumed.

The project focuses on:

- Reducing unsupported answers.
- Improving retrieval relevance.
- Measuring answer quality with RAGAS.
- Implementing automatic query rewriting and retry logic.
- Using checkpoint-based evaluation for reproducibility.

A RAG system should not only generate answers — it should provide a measurable way to evaluate whether those answers are trustworthy.
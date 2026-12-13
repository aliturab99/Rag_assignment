# HTTPX Documentation RAG: Design and Evaluation

## How to Use:
For Data Collection need to run Step 0 file that will automatically load all files for HTTPX.
(NOTE: In Future when md files of any new library will br provided to this code this will work for that properly.)

For creating Chunks, embaddings and Vector DB need to run Run Step_1_baseline_RAG.
For Test Retrieving data from vector Database use Step_1_baseline_RAG_retrieve.

Step_2_agentic_RAG is used for Agentic RAG Follow.

Step_3_evaluation_report will Evaluate RAG and also generate MD file of that report.

## Domain and document collection
This project answers questions about the Python HTTPX client using a small,
local collection of HTTPX documentation.

The collection is assembled by [Step_0_rag_data_loading.py](./Step_0_rag_data_loading.py) from HTTPX's public documentation.

## Design
Ingestion pipeline in [Step_1_baseline_RAG.py](./Step_1_baseline_RAG.py) first splits Markdown on heading levels one through three, then recursively splits oversized sections. Each final chunk is at most 1,000 characters, with 150 characters of overlap. Overlap reduces the chance that a relevant sentence is lost at a chunk boundary. Each chunk also stores its source filename and section path for citations and evaluation.

The chunks are embedded with OpenAI's `text-embedding-3-small` model and stored in a local FAISS index.

For the agentic workflow I chose LangGraph. Its explicit state and conditional
edges make the route, relevance grade, rewrite loop, retry limit, and refusal
path visible and testable.

## Evaluation

Evaluated a one-shot baseline RAG pipeline and the LangGraph agent on the same 15 questions: eight direct answerable questions, four harder
multi-document or paraphrased questions, and three questions outside. The baseline retrieves three chunks and generates once the agentic
workflow retrieves four chunks per search and can rewrite up to twice. Hit rate@3 is calculated over the 12 answerable questions; for a multi-document question, every expected source must appear in the final top three.

Faithfulness was judged by `gpt-4o-mini` with manual adjudication of identified inconsistencies. Correct refusals count clear refusals on the three unanswerable questions. The call metric includes chat-model calls and one query-embedding call per retrieval. It excludes the separate faithfulness judge and index loading.

| Metric | Baseline RAG | Agentic RAG |
|---|---:|---:|
| Hit rate@3 | 11/12 (91.7%) | 11/12 (91.7%) |
| Faithfulness | 15/15 (100%) | 15/15 (100%) |
| Correct refusals | 3/3 | 3/3 |
| Average model calls per question | 2.00 | 5.00 |

# HTTPX Documentation RAG: Design and Evaluation

(In Future when md files of any new library will br provided to this code this will work for that properly.)

## Domain and document collection

This project answers questions about the Python HTTPX client using a small,
local collection of HTTPX documentation. The ten Markdown documents cover the
quickstart, asynchronous requests, exceptions, HTTP/2, timeouts, authentication,
clients, proxies, SSL, and resource limits. The collection is assembled by
[Step_0_rag_data_loading.py](./Step_0_rag_data_loading.py) from HTTPX's public
documentation.

I chose this domain because it has a clear boundary: answers should be grounded
in the HTTPX documentation, rather than general Python or web-development
knowledge. The documents include both straightforward questions and details
that are easy to confuse, such as connection versus read timeouts, or the
difference between enabling HTTP/2 and actually negotiating it. This makes the
collection suitable for testing retrieval, citations, and refusal when the
corpus does not contain an answer.

## Design

The ingestion pipeline in [Step_1_baseline_RAG.py](./Step_1_baseline_RAG.py)
first splits Markdown on heading levels one through three, then recursively
splits oversized sections. Each final chunk is at most 1,000 characters, with
150 characters of overlap. The heading split keeps content associated with its
topic; the size aims to preserve enough context for technical explanations
without making retrieval too broad. Overlap reduces the chance that a relevant
sentence is lost at a chunk boundary. Each chunk also stores its source filename
and section path for citations and evaluation.

The chunks are embedded with OpenAI's `text-embedding-3-small` model and stored
in a local FAISS index. FAISS provides a lightweight vector store that works
with this local assignment corpus and supports similarity search. The Step 1
retriever returns chunk text, source, section, and score.

For the agentic workflow I chose LangGraph. Its explicit state and conditional
edges make the route, relevance grade, rewrite loop, retry limit, and refusal
path visible and testable. The graph routes greetings to a short direct response;
technical questions go through the Step 1 retriever. Retrieved passages receive
a structured yes/no relevance grade. A failed grade triggers a rewritten query
and another retrieval, up to two retries. The retry state tracks prior queries
and avoids repeating an unchanged query. If the passages remain irrelevant at
the limit, the graph refuses; otherwise it generates a cited answer constrained
to the passages.

```mermaid
flowchart TD
    S([Start]) --> R{Route}
    R -->|Greeting / small talk| D[Direct response]
    D --> E([End])
    R -->|Technical question| Q[Retrieve with Step 1]
    Q --> G{Grade passages}
    G -->|Relevant| A[Grounded answer with citations]
    A --> E
    G -->|Not relevant, retries < 2| W[Rewrite query; increment retry count]
    W --> Q
    G -->|Not relevant, retries = 2| F[Refuse: evidence not found]
    F --> E
```

## Evaluation

I evaluated a one-shot baseline RAG pipeline and the LangGraph agent on the
same 15 questions: eight direct answerable questions, four harder
multi-document or paraphrased questions, and three questions outside the
corpus. The baseline retrieves three chunks and generates once; the agentic
workflow retrieves four chunks per search and can rewrite up to twice. Hit
rate@3 is calculated over the 12 answerable questions; for a multi-document
question, every expected source must appear in the final top three.

Faithfulness was judged by `gpt-4o-mini` with manual adjudication of identified
inconsistencies. Correct refusals count clear refusals on the three
unanswerable questions. The call metric includes chat-model calls and one
query-embedding call per retrieval. It excludes the separate faithfulness
judge and index loading.

| Metric | Baseline RAG | Agentic RAG |
|---|---:|---:|
| Hit rate@3 | 11/12 (91.7%) | 11/12 (91.7%) |
| Faithfulness | 15/15 (100%) | 15/15 (100%) |
| Correct refusals | 3/3 | 3/3 |
| Average model calls per question | 2.00 | 5.00 |

On this test set, the agentic system matched the baseline on the headline
metrics, but used more calls. Its explicit retry-and-refuse behavior is useful
for controlling unsupported answers, but the measured results do not show an
overall accuracy improvement.

### Failure analysis

1. **Baseline, async/HTTP/2 question:** The top three results were all chunks
   from `async.md`; `http2.md` was absent. The answer could identify
   `AsyncClient`, but not the optional `httpx[http2]` installation extra. This
   is a retrieval-ranking failure. I would diversify retrieved sections and
   ensure all required sources for a multi-part question reach the answer
   context.

2. **Agentic, same question:** The answer still omitted the HTTP/2 installation
   detail. The retrieved HTTP/2 chunk did not contain the relevant install
   command, yet the grader accepted the context as relevant. This points to
   both chunk-level retrieval and grading of partial coverage. I would retrieve
   or rerank by section and require evidence for each requested part before
   grading a multi-part question as sufficient.

3. **Digest authentication plus client certificate:** Both systems retrieved
   `advanced_ssl.md` at the source-file level, but the selected chunk was its
   introduction, not the client-certificate section containing `load_cert_chain`.
   The answer therefore correctly avoided inventing the missing TLS details
   but could not fully answer the question. This shows that source-level
   hit@3 can overstate useful evidence; I would add passage- or section-level
   recall to the evaluation and improve section-aware retrieval.

## What I learned and next improvement

The main lesson is that adding an agentic loop does not compensate for weak
retrieval coverage. A correct filename is not enough if the relevant chunk is
missing, and a grader that accepts partially relevant context can prevent a
useful rewrite. The agentic workflow also costs more because routing, grading,
and rewriting add model calls.

With more time, I would implement section-aware retrieval with query
decomposition for multi-part questions, then grade whether the retrieved
passages cover each sub-question. I would add chunk-level evidence to the
evaluation so a file match cannot hide a missing passage.

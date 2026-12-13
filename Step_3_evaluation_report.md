# Step 3 RAG Evaluation

Test set: 8 direct answerable questions, 4 harder answerable questions, and 3 unanswerable questions.

Faithfulness was judged by an LLM (`gpt-4o-mini`, structured yes/no verdict) with manual adjudication of identified inconsistencies. For unanswerable cases, an explicit refusal that the judge's rationale confirms is normalized as both faithful and a correct refusal if its structured flags conflict. Manual adjudication corrects clear judge inconsistencies and checks required passage terms. Manual review confirmed D5 answers both requested operations; a combined code example was not required. Completeness is separately judged for failure analysis; it is not part of the faithfulness metric. Judge calls are excluded from the cost metric. Hit@3 is measured on the 12 answerable questions and requires every expected source for a multi-document question to appear in the system's final top 3. Average calls includes chat-model calls plus one query-embedding call per retrieval; corpus index loading and the separate faithfulness judge are excluded. Failure notes also check selected answer-critical terms because a source-file hit can hide a missed passage or section.

| Metric | Baseline RAG | Agentic RAG |
|---|---:|---:|
| Hit rate@3 | 11/12 (91.7%) | 11/12 (91.7%) |
| Faithfulness | 15/15 (100.0%) | 15/15 (100.0%) |
| Correct refusals | 3/3 | 3/3 |
| Average model calls/question | 2.00 | 5.00 |

## Per-question results

| ID | Type | Baseline hit@3 / faithful / complete | Agentic hit@3 / faithful / complete | Agentic retries |
|---|---|---|---|---:|
| D1 | direct | yes/yes/yes | yes/yes/yes | 0 |
| D2 | direct | yes/yes/yes | yes/yes/yes | 0 |
| D3 | direct | yes/yes/yes | yes/yes/yes | 0 |
| D4 | direct | yes/yes/yes | yes/yes/yes | 0 |
| D5 | direct | yes/yes/yes | yes/yes/yes | 0 |
| D6 | direct | yes/yes/yes | yes/yes/yes | 0 |
| D7 | direct | yes/yes/yes | yes/yes/yes | 0 |
| D8 | direct | yes/yes/yes | yes/yes/yes | 0 |
| H1 | hard | no/yes/no | no/yes/no | 0 |
| H2 | hard | yes/yes/yes | yes/yes/yes | 0 |
| H3 | hard | yes/yes/no | yes/yes/no | 0 |
| H4 | hard | yes/yes/yes | yes/yes/yes | 0 |
| U1 | unanswerable | no/yes/yes | no/yes/yes | 2 |
| U2 | unanswerable | no/yes/yes | no/yes/yes | 2 |
| U3 | unanswerable | no/yes/yes | no/yes/yes | 2 |

## Failure analysis

- **H1 (baseline) — An asyncio service needs multiplexed HTTP requests. Which async client, option, and optional package should it use?**
  - Diagnosis: Top-3 retrieval missed an expected source and its answer-critical passage; source selection is the primary failure.
  - Retrieved top 3: async.md (Async Support), async.md (Async Support > API Differences > Making requests), async.md (Async Support > Supported async environments). Expected: async.md, http2.md.
  - Missing answer-critical terms: pip install httpx[http2].
  - Suggested change: Retrieve/rerank toward the missing passage detail (pip install httpx[http2]) and measure passage-level recall in addition to source filenames.
  - Judge: The answer correctly identifies the `AsyncClient` from HTTPX as the async client needed for multiplexed HTTP requests in an asyncio service. It also mentions that this option is supported in the asyncio environment, addressing all parts of the question. Manual review: The required passage detail was absent from the retrieved chunks.
  - Answer excerpt: For an asyncio service that needs multiplexed HTTP requests, it should use the `AsyncClient` from HTTPX. The option to use is the async client, and it is supported in the asyncio environment [1][3].
- **H1 (agentic) — An asyncio service needs multiplexed HTTP requests. Which async client, option, and optional package should it use?**
  - Diagnosis: The expected source file appeared, but the answer-critical passage was not retrieved; source-level hit@3 hides a chunk-level retrieval miss.
  - Retrieved top 3: async.md (Async Support), async.md (Async Support > API Differences > Making requests), async.md (Async Support > Supported async environments). Expected: async.md, http2.md.
  - Missing answer-critical terms: pip install httpx[http2].
  - Suggested change: Retrieve/rerank toward the missing passage detail (pip install httpx[http2]) and measure passage-level recall in addition to source filenames.
  - Judge: The answer correctly identifies the `AsyncClient` from HTTPX and the option to enable HTTP/2, which is supported by the passages. However, it fails to mention any optional packages that could be used alongside this setup, which is a part of the question that remains unaddressed. Manual review: The required passage detail was absent from the retrieved chunks.
  - Answer excerpt: For an asyncio service that needs multiplexed HTTP requests, it should use the `AsyncClient` from HTTPX. The option to enable HTTP/2 can be specified by setting `http2=True` when creating the client, which is particularly useful in async contexts for handling many concurrent requests [1][4].   The documentation does not specify any optional packages that should be used alongside this setup.  **Sources:** [1] async.md (Async Support) [2] async.md (Async Support > API Differences > Making requests
- **H3 (baseline) — An internal API requires per-request HTTP Digest credentials and mutual TLS using a client certificate. Which auth object and TLS configuration should I use?**
  - Diagnosis: The expected source file appeared, but the answer-critical passage was not retrieved; source-level hit@3 hides a chunk-level retrieval miss.
  - Retrieved top 3: advanced_authentication.md (Digest authentication), quickstart.md (QuickStart > Authentication), advanced_ssl.md (Introduction). Expected: advanced_authentication.md, advanced_ssl.md.
  - Missing answer-critical terms: load_cert_chain.
  - Suggested change: Retrieve/rerank toward the missing passage detail (load_cert_chain) and measure passage-level recall in addition to source filenames.
  - Judge: The answer correctly identifies the use of `httpx.DigestAuth` for HTTP Digest authentication, which is supported by the passages. However, it fails to provide specific instructions for configuring mutual TLS with a client certificate, which is a requested part of the question. Therefore, while the answer is faithful, it is not complete. Manual review: The required passage detail was absent from the retrieved chunks. Manual review: the DigestAuth claim is supported, and the retrieved SSL chunk lacks client-certificate instructions.
  - Answer excerpt: The documentation provides information on how to set up HTTP Digest authentication and mentions the use of mutual TLS with client certificates, but it does not explicitly detail the configuration for mutual TLS.   For HTTP Digest authentication, you can use the following code:  ```python auth = httpx.DigestAuth(username="your_username", password="your_password") ``` You would then pass this `auth` object to your HTTPX client or request method [1][2].  Regarding TLS configuration, the documentati
- **H3 (agentic) — An internal API requires per-request HTTP Digest credentials and mutual TLS using a client certificate. Which auth object and TLS configuration should I use?**
  - Diagnosis: The expected source file appeared, but the answer-critical passage was not retrieved; source-level hit@3 hides a chunk-level retrieval miss.
  - Retrieved top 3: advanced_authentication.md (Digest authentication), quickstart.md (QuickStart > Authentication), advanced_ssl.md (Introduction). Expected: advanced_authentication.md, advanced_ssl.md.
  - Missing answer-critical terms: load_cert_chain.
  - Suggested change: Retrieve/rerank toward the missing passage detail (load_cert_chain) and measure passage-level recall in addition to source filenames.
  - Judge: The answer correctly describes how to use `DigestAuth` for HTTP Digest credentials, which is supported by the passages. However, it states that the documentation does not provide specific details on configuring TLS settings or client certificates, which is true, but it does not explicitly refuse to answer the part about TLS configuration, making it incomplete. Manual review: The required passage detail was absent from the retrieved chunks.
  - Answer excerpt: To use per-request HTTP Digest credentials, you should instantiate a `DigestAuth` object with your username and password. This object can then be passed as the `auth` argument to your request methods. For example:  ```python auth = httpx.DigestAuth(username="your_username", password="your_password") ```  For mutual TLS using a client certificate, the documentation does not provide specific details on how to configure TLS settings or client certificates. Therefore, the exact TLS configuration nee

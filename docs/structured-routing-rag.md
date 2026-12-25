# Structured routing and local document retrieval

## Copilot strategies

`AI_ROUTING_MODE=native` is the compatibility default. It keeps provider-selected
native calls, the bounded tool loop and the existing final response plan.
`AI_ROUTING_MODE=structured` uses Groq with `AI_MODEL=openai/gpt-oss-20b`.
Set `AI_PROVIDER=groq` and keep the key in the private backend environment.
Restart FastAPI after changing settings. AI remains disabled unless explicitly enabled.

Both modes use the existing authenticated API, owner-scoped conversation leases,
rate limits, seven read-only tools, market resolution, calculation and replay services,
evidence renderer and SSE events. The lease is checked before external I/O. Only
names of saved fields and recent statuses accompany the current question for extraction.
The backend resolves actual saved values. It keeps language selection and explicit
user language overrides authoritative.

Structured mode makes one non-streaming extraction request for a routable turn.
When the document feature and synthesis are enabled a separate evidence selection
request may follow. The market-only path still has a one-completion limit.
The [Groq structured output requirements](https://console.groq.com/docs/structured-outputs)
require all fields and a closed object. Missing inputs use null, and zero stays numeric.
The request sets strict JSON Schema and sends no tools. Provider streaming is disabled.
Validation rejects malformed JSON, repeated keys, unrecognized fields, invalid amounts,
incorrect types and unsupported tool combinations before dispatch. No automatic provider
fallback or retry runs. Policy and private-input checks may stop a turn before extraction.

The model chooses up to three ordered intents for one shared market and scenario.
The configured tool limit also applies. A separate clarification, help or unsupported
intent invokes no tool. The backend passes only applicable inputs to each selected
tool, stops at the first unresolved step, and streams approved evidence after rendering.
Commission is an explicit percentage for both sales. An ambiguous commission or
incomplete expense list requires clarification. Use the dashboard for separate rates
and complex sale costs. The model cannot set an observed price or forecast.
A hypothetical value must be explicitly stated and verified as a scenario input.

## Offline and future live evaluation

Run commands from the repository root in the project virtual environment. Use the
[isolated archive and bundle settings](agriai-copilot.md) for Copilot evaluations.
The archive includes native-specific malformed-tool and retry cases. Both strategies
run the same conversational smoke checks.

```powershell
python -m tests.evaluate_copilot --routing-mode native --suite archive
python -m tests.evaluate_copilot --routing-mode native --suite smoke
python -m tests.evaluate_copilot --routing-mode structured --suite smoke
python -m pytest tests/test_copilot.py tests/test_provider_verification.py tests/test_structured.py tests/test_rag.py -q
```

Offline fixtures supply actions. Real services calculate results. Tool selection,
intent classification, strict extraction and semantic accuracy cannot be inferred
from fixture scores. These metrics are null in scripted summaries. Adapter calls
count local fixture calls or real attempts according to the report mode.

**Future live use requires fresh explicit approval and a confirmed Free organization.**
After approval only, the bounded form is
`python -m tests.evaluate_copilot --routing-mode structured --suite smoke --limit 1 --live --approve-usage`.
Use only the approved limit. Structured mode caps completions at one per requested
question, up to ten, and issues a model catalog check before the run. Native mode
is a separate run with up to four completions per turn. The evaluator waits 65 seconds
between turns and stops on provider errors or exhausted daily requests. Check current
[Groq limits](https://console.groq.com/docs/rate-limits) and do not repeat a failed run
without authorization. No evaluation is triggered when the app starts.

## Local document pipeline

The standalone endpoint reads reviewed sources. Structured Copilot can use the
same service when explicitly enabled. Documents are untrusted references. They cannot change prompts or execute
code. Clients should render returned excerpts as plain text, show the official source,
publication date, heading or page and document version, and avoid interpreting
historical policies as current entitlements.

Install the optional local dependencies after the main project packages.

```powershell
python -m pip install -c requirements.txt -r requirements-rag.txt
```

The current setup uses 64-bit Windows, Python 3.13, CPU ONNX Runtime, a quantized
[conversion](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78)
of [multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small)
and the matching tokenizer. No GPU, remote embedding service, PyTorch or FAISS
installation is required. Exact NumPy cosine search is appropriate for the small
corpus. SQLite persists text, source metadata and float32 vectors. Large collections
would need a different memory and concurrency assessment.

### Model setup on a new machine

The model and tokenizer total 135,390,915 bytes. Allow about 1 GB of working RAM
per active process for the small pilot, plus application overhead. Runtime loading
never downloads assets. Place the following two files in `data/rag/e5/`.

- [model_quantized.onnx](https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/onnx/model_quantized.onnx)
- [tokenizer.json](https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/tokenizer.json)

The loader checks both SHA-256 digests against `app/rag/embeddings.py`. To use
another reviewed E5-compatible package, point `RAG_MODEL_DIR` at its trusted local
directory. Provide the same filenames and an operator-reviewed `e5.json` with
`name`, `max_tokens` and both filenames mapped to their SHA-256 strings. Use a
compatible tokenizer with `<pad>`, a last-hidden-state ONNX output and the same
pooling and prefix convention. Rebuild the entire index when changing packages.

| Setting | Default | Purpose |
|---|---|---|
| RAG_MODEL_DIR | data/rag/e5 | Local model files |
| RAG_INDEX_PATH | data/rag/passages.sqlite3 | Persistent index, writable only during maintenance |
| RAG_CHUNK_TOKENS | 480 | Upper target including title, heading, prefix and special tokens |
| RAG_OVERLAP | 80 | Approximate overlap within one section or page |
| RAG_TOP_K | 5 | Maximum returned by default, request cap 20 |
| RAG_MIN_SCORE | 0.80 | Semantic and hybrid cutoff |
| RAG_LEXICAL_MIN | 0.12 | TF-IDF cutoff |

### Reviewed imports

[The manifest](rag-sources.json) records seven English official pages with source
dates when known. The eNAM pages are undated. The PIB storage release is from 2013,
the MSP explanation from 2018 and the PM-KISAN app announcement from 2023. No
effective periods were inferred. Current policy, live quotes and individual applications
are outside this pilot. The MSP annexure of historical amounts is excluded.

1. Review publisher permissions and authenticity. Use an official HTTPS source.
   Keep snapshots and the index under ignored `data/rag/`. The local pilot excludes
   source files from Git. Check redistribution rights before wider use, including
   [PIB's copyright policy](https://www.pib.gov.in/ContentPage.aspx?lang=1&menuid=754&reg=24).
2. Save each HTML response as UTF-8 under `data/rag/sources/` with the manifest
   filename. Use page source without browser-generated wrappers. For other sources
   use text PDFs, UTF-8 Markdown, HTML or plain text. PDF pages must have readable
   text. Preprocess scanned pages separately. Review local files before parsing.
3. Use `review` to calculate the fingerprint of normalized sections. Verify the
   extracted scope and content against the publisher. A checksum alone does not
   prove official authorship. New sources require an operator-approved manifest entry
   with the actual retrieval timestamp, stable ID, title, publisher, URL, version,
   language and any known publication and effective dates. Use the generic selector
   for new sources. The other selectors are specific to these publishers.
4. Keep the same ID on revision. Review changes and assign a new version and
   fingerprint. Reused content under another ID, out-of-root paths and mismatched
   fingerprints fail closed. A normal import preserves unlisted documents and
   reuses unchanged vectors. Use `--rebuild` only with a complete approved manifest
   to replace the corpus or change its model or chunking policy.

```powershell
python -m scripts.rag review data/rag/sources/assaying.html --selector enam --title "eNAM Assaying"
python -m scripts.rag ingest --manifest docs/rag-sources.json --directory data/rag/sources
python -m scripts.rag verify
python -m scripts.rag search "How should I pay the seller?" --method hybrid --top-k 3
python -m scripts.rag search "quality" --method lexical --document-id assaying
python -m tests.evaluate_rag --output tmp/retrieval-evaluation.json
```

Use the application's normal local settings. A Groq key is unnecessary for document
work. Only the operator CLI imports files. It never fetches arbitrary URLs. Ingestion
keeps headings, page numbers and section boundaries, using shorter passages when
a section fits. Long sections split preferentially at paragraphs and sentences.
The effective maximum is the lower of the model limit and configured budget.
The tokenizer never silently truncates. Eight passages are embedded per batch
with attention-mask mean pooling and unit normalization. A transaction updates
the versioned snapshot. Opening an index checks SQLite integrity, metadata mapping,
dimensions, vector norms and a content checksum. Protect the index directory at
the OS level. Integrity checks detect corruption, not malicious replacement of
the complete index and checksum.

### API and evaluation

Use the normal authenticated user session with `POST /api/v1/rag/search`.
Example JSON body

```json
{"query":"How should I pay the seller?","method":"hybrid","top_k":3,"language":"en"}
```

The language filter describes the document, not the question. Optional filters
are `document_id`, `publisher`, `language` and `effective_on`. Unknown effective
starts are excluded when filtering by date. No file path or URL parameters are
accepted. Results contain a version, status and short verbatim excerpts with
source metadata, scores and exact locators. The full passages stay in the index.
An unavailable index yields 503. An empty or below-threshold match yields
`insufficient_evidence`. Scope checks reject current-price and personal-status
requests before ranking. They are heuristic and can miss paraphrases.

Semantic search uses normalized dot products. Lexical search uses word and bigram
TF-IDF. Hybrid search also recognizes a controlled Hindi and transliterated domain
vocabulary. It takes the better semantic score from the original query and an
expanded version, batched together when both fit. It adds a lexical boost of
weight × lexical × (1 − semantic). Weight is 0.65 for expanded queries and 0.32
otherwise. Original inputs and indexed embeddings remain unchanged.
Scores rank passages and are not probabilities. Near-duplicate text is removed
at a token-set Jaccard threshold of 0.90.

`tests/rag_queries.json` contains manually selected passage IDs for the reviewed
snapshot. IDs encode document, section ordinal and chunk ordinal. Recheck labels
when the source or chunker changes. The evaluator validates the original local
sources before scoring. It reports average fraction of relevant passages retrieved
at 3 and 5, first relevant reciprocal rank capped at 5, source/excerpt consistency,
unsupported rejection and local timing. The benchmark is small and was used to
develop scope checks. A second benchmark in `tests/rag_heldout.json` was frozen
before changing retrieval. Use `python -m tests.evaluate_rag --dataset heldout`
to reproduce it on this snapshot. Keep future tuning separate from this set.

## Phase 7B document answers

Enable only in a private pilot process after confirming provider access and budget.
The default is native routing with document integration off. No browser API key
or public environment flag is needed. Use the server settings below together
with the application, database and historical bundle setup in [Copilot](agriai-copilot.md).

| Setting | Pilot value | Meaning |
|---|---|---|
| AI_ENABLED | true | Enables the actual provider. Keep false in the browser test harness |
| AI_PROVIDER | groq | Existing provider |
| AI_MODEL | openai/gpt-oss-20b | Strict schema mode |
| AI_ROUTING_MODE | structured | Enables the document intent when allowed |
| AI_RAG_ENABLED | true | Enables search in chat and document suggestions. False leaves standalone search available |
| AI_RAG_SYNTHESIS | true | Enables a second strict request to select spans. False allows direct extraction only for high-scoring matches |
| AI_MAX_OUTPUT_TOKENS | 1024 | Per-request pilot limit |
| AI_REQUEST_TIMEOUT | 55 | Overall seconds per turn, including both calls |
| GROQ_API_KEY | private | Backend only |

The router treats `search_agricultural_knowledge` as a separate structured capability.
No arguments from the model can select a URL, filesystem path or arbitrary query.
The server validates the user message and binds the appropriate question or mixed
clause. Market evidence remains in the existing tools. For document follow-ups the
session retains a bounded topic, role and references to signed-off spans by ID,
digest and score. It rechecks sources on translation. It does not store raw transcripts.
Only names of market fields, statuses, document topic and role accompany the question.

The selector sees at most seven short public spans. The backend authenticates the
snapshot against the reviewed source metadata and normalized section fingerprints
in `docs/rag-sources.json`. The current allowlist requires one complete passage per
section. Longer or re-chunked documents remain outside chat until reviewed. The
standalone search endpoint can handle multiple chunks per section. A candidate
must satisfy subject, audience, freshness and qualifier checks before selection.
The second request has no tools. Its only allowable claims reference the whole
excerpt with both an ordinal and a passage ID. Up to two are accepted. Unknown
IDs, invalid ordinals, conflicting evidence flags or extra prose cause abstention.
The backend supplies links, dates, labels and verified short translations. Where
a translation is unavailable the original English text stays visible. Relevance
checks are heuristic. A verified quotation may still fail to answer the question.

The authenticated SSE route emits progress while searching and checking sources.
Text and source cards appear only after validation. The dashboard renders quotations
as text and links only to government HTTPS origins. If the index or encoder is
absent or invalid, chat reports unavailable retrieval, with no remote substitution.
An outdated, unsupported or unverifiable question receives a limitation or a request
for clarification. Archived details cannot confirm today's policy or eligibility.

### Local reproduction

Use the dependency, import and integrity instructions above. Keep model files,
snapshots, the database, the generated index and evaluation outputs outside Git.
The reviewed archive here was 46 passages, 200 KiB of SQLite data, about 320 KiB
of private snapshots and 135.4 MB for the tokenizer and model. CPU encoder and
index initialization took 3.31–4.24 seconds in retrieval evaluations. Peak process
memory reached about 557 MiB. Allow at least 1 GB for the retrieval process plus
the API and ML bundles. The frozen model readiness check adds separate startup
time. Use one pilot worker and wait for readiness. Instances are reused by index
path, modification time, encoder path and retrieval settings. Restart after swapping
model files. No GPU or external embedding API is needed.

With an isolated database, configured bundles and the structured settings above,
keep AI_ENABLED false for the following offline tests. Set OUTPUT to a new path
outside the repository. The evaluator writes a sibling progress journal.

```powershell
python -m pytest tests/test_structured.py tests/test_knowledge.py tests/test_rag.py -q
python -m tests.evaluate_knowledge --output "$env:OUTPUT"
python -m tests.evaluate_copilot --routing-mode structured --suite smoke
```

For the existing Playwright pilot add `COPILOT_RAG_TEST=1` alongside `COPILOT_TEST=1`
in the dashboard shell. Set `AI_RAG_ENABLED=true`, `AI_ROUTING_MODE=structured`,
`AI_ENABLED=false` and `DISPOSABLE_PILOT=1` in the test API shell. The test
adapter controls only model outputs. Search, citation checks, authentication,
SSE, market services and rendering run locally. See the [browser commands](agriai-copilot.md).

Live evaluation is never automatic. Require fresh authorization and a confirmed Free
organization. Reserve at most ten completions for a single market smoke conversation
with the existing evaluator and at most eight for the four independent cases with
`tests.evaluate_knowledge`. The latter requires `--live --approve-usage --confirmed-free`
and a new output file. It waits 65 seconds between questions. The adjacent
`.progress.jsonl` records every attempt before dispatch and every completed case.
Count attempts even when no response was recorded. Enforce the shared allowance
across processes. Do not replay interrupted requests. Allow browser prompts only
after passing core checks and within the remaining authorization.

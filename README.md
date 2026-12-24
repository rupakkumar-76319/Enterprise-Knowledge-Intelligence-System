Harness: In LangChain and AI engineering, a harness refers to all the code, configuration, tools, and execution logic that surround a language model to turn it into a working agent

data\document\Persuasion.pdf

Stage 1: Basic working RAG foundation — JSON-based storage, ingestion, chunking, embeddings/retrieval, answer generation.
Stage 2: Improve Stage 1's retrieval quality — hybrid search, BM25, multi-query, reranking, etc.
Stage 3: Improve context and answer intelligence — context compression, better context selection, citations, memory, etc.
Stage 4: Turn the accumulated system into a production-ready RAG platform — API, authentication, caching, monitoring, security, scalability, etc.
Stage 5: Extend the production system into an agentic enterprise knowledge system — LangGraph, tools, planning, multi-step reasoning, evaluation, continuous updates.

Stage 1 — Basic Document RAG: Document Knowledge Assistant -- Done
    Document ingestion
    Document loading
    Chunking
    Embeddings
    Store processed data in JSON files
    Basic retrieval from the stored JSON data
    LLM-generated answers
Stage 2 — Advanced Retrieval RAG: Intelligent Retrieval Engine
    Better chunking
    Metadata filtering
    Hybrid search / BM25
    Query rewriting
    Multi-query retrieval
    Reranking
Stage 3 — Context-Aware RAG: Context Intelligence Engine
    Connect/use the Stage 1 JSON data
    Context compression
    Parent-child retrieval
    Document-aware prompts
    Memory
    Citations
    Better-quality context
Stage 4 — Production RAG Platform: Production-Ready RAG API
    FastAPI
    Authentication
    Caching
    Retries
    Monitoring & logging
    Security
    Async processing
    Token/API-cost optimization
Stage 5 — Agentic Enterprise RAG: Enterprise Knowledge Intelligence System
    LangGraph
    Planning & tool use
    Multi-step search
    Answer evaluation
    Continuous knowledge updates
    Multiple enterprise knowledge sources

So in stage two, First we go for text splitter or we can say chunk strategy So first we try on the recursive method and in this recursive method we got total page is 345 and the total chunk size is 638. Now we go for the Character Text splitter and we got total page is 345 and total chunk is 332. Now we go for token text splitter and we got total page is 345 and total chunk is 332. This is the most important thing like "is_separator_regex" not accept by token text splitter.

---

## Stage 1 Review Notes (temporary)


My questions from finishing Stage 1, in the order I asked them, with short answers. The numbers come from testing with Persuasion. Delete this section after reviewing.

**1. What is the error in my terminal?**
Three `FileNotFoundError`s, each from a missing file. The LangChain warnings did not cause any failure.
- `vectors.json`: it was missing at that moment. Running `load_data` and `embeding_chunk` created it again.
- `question_vectors.json`: nothing creates it since I removed the save step from `user_Question_embedding.py`.
- `retrieval.json`: only `retrieval.py` writes it, and that file crashes first.

**2. Where did my project get stuck?**
On the old step-by-step route. The new `generation.py` no longer creates the files that route needs, so each old step waits for a file from a step that no longer makes it.

**3. Was the old version wrong if I had to run everything each time?**
Yes. The old `generation.py` asked my question but took its context from the saved `retrieval.json`, which belonged to an earlier question. To get it right, I had to run three commands and type the question twice. On a website, users could also overwrite each other's files.

**4. Is my workflow correct? (PDF → fmjl → vectors, then question → embed → top 3 → prompt → Gemini → answer)**
Yes, this is the standard RAG design. The PDF is embedded once, and only the question is embedded each time. Gemini does not search the PDF. It only reads the chunks I send, so wrong chunks mean a wrong or missing answer.

**5. Does the problem come from fmjl?**
No, the fmjl file is fine. `TextLoader` read it as plain text, so `hash`, `bbox` and `noise` were embedded with the book. 1079 of 1282 chunks had raw JSON.

**6. Can we use `lazy_load()`?**
Yes, in my own loader. `TextLoader.lazy_load()` still gives one huge Document. One Document per page works best here: 873 chunks, and each keeps its page number. It saves little memory on a small file like this one.

**7. What is `FmjlLoader`, and why was it made?**
It reads the fmjl file line by line, keeps the `md` text from `paragraph` and `heading` elements, skips the rest, and gives back one Document per page. Result: 332 Documents, 873 chunks, no raw JSON.

**8. Can I put it in `base.py` and import it anywhere?**
Yes, with `from Developer.spilliting.base import FmjlLoader`. Run commands from the project root with `python -m`.

**9. Why did I get `TypeError: unexpected keyword argument 'encoding'`?**
`encoding="utf-8"` was left over from the `TextLoader` line. Use `FmjlLoader(file_path)`. `base.py` already opens the file as UTF-8.

**10. What should I run next after rebuilding?**
`generation`, once per test question. With top 3, the book name and author were correct, Sir Walter was correct but thin, and Lady Russell and Anne's marriage were refused.

**11. Does "I do not have sufficient information..." come from the API key?**
No. That sentence is Gemini's reply, and it is written in my prompt in `generation.py`. A bad key crashes instead, with `ClientError: 400 ... API key not valid`. The sentence means the chunks did not clearly contain the answer. The passages that introduce Lady Russell rank 14th and 19th, and the one that gives Anne's marriage (page 332) ranks 39th. With `[:50]`, Lady Russell and Sir Walter got much fuller answers.

**12. Is Stage 1 finished?**
Yes. Every Stage 1 item in this README now works together. Still open:
- Test "Who does Anne Elliot marry?" with `[:50]`, because it has not been run yet.
- Gemini can still make mistakes. It said Lady Russell is Anne's god-daughter, but Anne is hers. Check answers against the book.
- Before Stage 2: commit the work, save the test questions and their correct answers, and build reranking first.

**13. Why do `retrieval.py` and `top_k_retrieval.py` give errors when I can't see a fault?**
They have no coding mistake. They open files that do not exist, and Python only finds that out when the code runs. A traceback shows where the code crashed, not the cause, so `storage.py` looks guilty but is fine. `top_k_retrieval.py` is no longer needed, because `generation.py` picks the top chunks itself.

**14. Is the main block of `retrieval.py` no longer used?**
Yes, and it cannot work without `question_vectors.json`. Importing the file skips that block, so it causes no harm. Keep `cosine_similarties`, because `generation.py` uses it.

**15. If I change something, do I only need to run `generation.py`?**
Partly. `generation.py` reads the saved `chunks.json` and `vectors.json`, not the PDF.

| What I change | What to run |
|---|---|
| Just asking a new question | `generation` |
| Prompt, top-k, temperature or Gemini model | `generation` |
| Chunk size, or `FmjlLoader` | `load_data` → `embeding_chunk` → `generation` |
| Embedding model (change it in both `embeding_chunk.py` and `user_Question_embedding.py`) | `embeding_chunk` → `generation` |
| A new or updated PDF | `fmjl` → `load_data` → `embeding_chunk` → `generation` |

Rule: if the change affects what is stored, rebuild first. If it only affects how a question gets answered, just run `generation`.

---

## Roadmap: Stage 2 → Stage 3 (workflow, no code)

My step-by-step plan. Do the steps in order. After every step: **measure, then log the result.**

### Golden rules

| Do | Don't |
|---|---|
| Change one thing, then measure | Change chunk size, model and top-k at the same time |
| Measure retrieval (hit@k) before reading answers | Judge a change by reading one answer |
| Put each new method in its own file and import it | Write BM25, reranking etc. inside `generation.py` |
| Put settings in `Developer/data/config.py` as UPPER_CASE names (`TOP_K = 5`, `RRF_K = 60`) | Hard-code numbers like `[:3]` or `[:50]` in many files |
| Use lowercase_snake_case for files and functions (`bm25_search`) | Use spaces or capitals in file names |
| Rebuild (`load_data` → `embeding_chunk`) after changing chunks | Edit `chunks.json` or `vectors.json` by hand |
| Keep API keys only in `.env` | Paste keys in chat, code or commits |
| Run from the project root with `python -m ...` | Run a file from inside its own folder |

### The two pipelines

Every RAG system has two parts. Knowing which part a change belongs to tells me what to re-run.

**Offline (indexing): run once, and again only when the data changes**
```
PDF → fmjl → FmjlLoader (base.py) → split into chunks (load_data.py)
    → [optional: contextual header] → embed (embeding_chunk.py)
    → save chunks.json + vectors.json
```

**Online (query): runs for every question**
```
question → embed question → search (vector / BM25 / hybrid)
         → rerank → select + order context → prompt → Claude → answer + citations
```

`generation.py` is the manager of the online pipeline. It only calls functions from other files, one line per step.

### Step 0: Build the measuring tool first

Why: without it I can't tell if a change helped. This is why I got stuck before.

1. Make `Test/eval_set.json`. For each test question store: the question, the correct answer, and an **evidence phrase** (a short exact sentence copied from the book that contains the answer).
   - Use evidence phrases, not chunk numbers. Chunk numbers change every rebuild; the phrase doesn't.
2. Make `Test/eval_retrieval.py`. For each question: run the search → get the ranked chunk list → find the first chunk that contains the evidence phrase → record its rank.
3. Print a summary: hit@3, hit@5, hit@10, hit@25 (how many questions had the right chunk inside the top k).
4. Let the script take the search method as a choice (vector, bm25, hybrid, rerank), so every step below uses the same tool.
5. Make `Test/results.md` with one row per experiment: date | what I changed | hit@3 | hit@10 | correctness | note.
6. Run it on the current system (vector only). This is my **baseline**.

### Stage 2: Better retrieval

**2.1 Better chunking: done.** Chapter-based `FmjlLoader` + `RecursiveCharacterTextSplitter`. Pick one chunk size and freeze it. Don't touch it again in Stage 2.

**2.2 BM25 (keyword search)**
File: `Developer/Knowledge_Retrival/retrival_augmented_generation/bm25_retrieval.py`. Library: `rank_bm25`.
1. Load the chunks with `load_chunks()`: the same chunks, in the same order, as vector search.
2. Tokenize each chunk: lowercase → keep only words → list of words.
3. Build the BM25 index from all tokenized chunks. Build it **once**, when the file is imported, not for every question.
4. Search function: tokenize the question **the same way** → one score per chunk → sort → return the top-k chunk **indexes**.
5. Measure (method = bm25). Log it.
- No need to save the index to JSON. 812 chunks build in under a second.
- Return indexes, not text, so vector and BM25 results can be combined.

**2.3 Hybrid search (vector + BM25 with RRF)**
File: `.../retrival_augmented_generation/hybrid_retrieval.py`
1. Get the vector top 50 indexes (the existing cosine search).
2. Get the BM25 top 50 indexes.
3. Combine with RRF (Reciprocal Rank Fusion): from each list, a chunk gets `1 / (60 + rank)`. Add the two scores, then sort.
4. Return the fused index list.
5. Measure (method = hybrid). Log it.
- Use ranks, not raw scores: cosine and BM25 scores are on different scales.

**2.4 Reranking**
File: `.../retrival_augmented_generation/reranker.py`. Model: a cross-encoder, e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2` (from `sentence-transformers`).
1. Take the hybrid top 50.
2. Make pairs: (question, chunk text) for each of the 50.
3. The cross-encoder scores each pair. It reads the question and chunk together, so it is more accurate than cosine.
4. Sort by that score → return the top 5.
5. Measure (method = rerank). Log it.
- Rerank only the top 50, never all 812. It is slow.

**2.5 Query rewriting / multi-query**
File: `.../retrival_augmented_generation/query_rewrite.py`
1. Ask Claude Haiku: "Write 3 different versions of this question."
2. Search with each version (hybrid).
3. Merge all the result lists with RRF.
4. Rerank → top 5.
5. Measure. Log it, including the extra cost (1 LLM call per question).

**2.6 Metadata filtering**
Where: `Developer/spilliting/base.py` (the loader), then rebuild.
1. Add `chapter_no` (1–24) to each Document's metadata in `FmjlLoader`.
2. Rebuild: `load_data` → `embeding_chunk`.
3. Before searching: if the question names a chapter, keep only the chunks with that `chapter_no`, then search inside them.
4. Measure only on questions that name a chapter. The others should not change.

**2.7 Contextual chunk headers (fixes Q4-type questions)**
File: `Developer/Knowledge_Retrival/embedding/contextual_headers.py` (offline script)
1. For each chunk, send the chapter text + the chunk to Claude Haiku: "Write 1–2 sentences saying who and what this chunk is about."
2. Save the header in each chunk's metadata in `chunks.json`. Keep the original text unchanged.
3. In `embeding_chunk.py`, embed **header + chunk text** instead of the chunk text only.
4. Give header + text to BM25 too.
5. Rebuild vectors → measure. Log it.
- Run this once (812 LLM calls) and save the results, so I never pay twice.
- Use prompt caching for the chapter text, since it repeats for many chunks.

**Stage 2 is done when:** every method is logged in `results.md`, the best one is used in `generation.py`, and hit@5 is clearly above the baseline.

### Stage 3: Better context and answers

From here, measure **answers** (Correctness, Faithfulness, citations) with the rubric in `Test/test.txt`, because retrieval is now fixed.

**3.1 Connect the Stage 1 JSON data.** Already in use (`chunks.json`, `vectors.json`). Nothing new to build.

**3.2 Parent-child retrieval**
File: `.../retrival_augmented_generation/parent_child.py`
1. Search on the small chunks (children), because they match questions well.
2. For each top child, use its metadata (`chapter`, position) to get the bigger text around it (the parent): the neighbouring chunks.
3. Send the parents to Claude, not the children.
- Don't send whole chapters. Keep it small (e.g. the child plus 1 neighbour on each side).

**3.3 Better context selection**
In `generation.py`, or a small `context_builder.py`:
1. Remove duplicates (the same chunk found twice, or overlapping parents).
2. Sort the final chunks by their position in the book, so the story reads in order.
3. Stop adding chunks when a token budget is reached (e.g. about 4,000 tokens).

**3.4 Context compression**
File: `.../retrival_augmented_generation/compressor.py`
1. For each selected chunk, keep only the sentences related to the question (using Haiku, or sentence-level similarity).
2. Send the shorter context to Claude.
3. Measure the tokens sent (should go down) and Correctness (must not go down).

**3.5 Document-aware prompts**
In `create_rag_prompt` (`generation.py`):
1. Tell the model the source: "This is from *Persuasion* by Jane Austen."
2. Label each chunk with its chapter and page, e.g. `[Chunk 3 | Chapter 23 | Page 312]`.

**3.6 Citations**
1. Use the labels from 3.5.
2. The prompt says: "After each fact, cite the chunk label, like [Chunk 3]."
3. When the answer comes back, check that every cited label was really in the context. Count the wrong ones.
4. Show the chapter and page to the user under the answer.

**3.7 Memory (follow-up questions)**
File: `Users/chat_memory.py`
1. Keep the last few (question, answer) turns in a list.
2. Before retrieval, rewrite a follow-up ("And who did she marry?") into a full question ("Who did Anne Elliot marry?") using the history.
3. Search with the rewritten question. Don't put the whole history into the search.

**Stage 3 is done when:** answers cite chapter and page, the citations are correct, follow-up questions work, and Correctness on the test set is clearly above the Stage 2 result.

### What to re-run after each change

| What I change | What to run |
|---|---|
| Search method (BM25, hybrid, rerank, query rewrite) | `eval_retrieval` → `generation` |
| Prompt, citations, compression, memory | `generation`, then score the answers |
| Loader metadata (e.g. `chapter_no`) or chunk size | `load_data` → `embeding_chunk` → `eval_retrieval` |
| Contextual headers | `contextual_headers` → `embeding_chunk` → `eval_retrieval` |
| Embedding model (change it in both embed files) | `embeding_chunk` → `eval_retrieval` |

### Where code goes

| Folder / file | What goes there | What does NOT go there |
|---|---|---|
| `Developer/spilliting/base.py` | Loading the fmjl, metadata | Search or LLM code |
| `Developer/Knowledge_Retrival/load_data_chunk/` | Splitting into chunks | Embedding |
| `Developer/Knowledge_Retrival/embedding/` | Offline work: embeddings, contextual headers | Anything that runs per question |
| `Developer/Knowledge_Retrival/retrival_augmented_generation/` | Online work: one file per search method, reranker, generation | Building or saving data |
| `Stores/storage.py` | Only load/save functions | Logic |
| `Developer/data/config.py` | UPPER_CASE settings: paths, model names, `TOP_K`, `RRF_K` | Functions |
| `Test/` | `eval_set.json`, `eval_retrieval.py`, `results.md`, `test.txt` | Project code |
| `Developer/data/*.json` | Generated files only | Hand edits |
# AI Support Triage

A multi-agent system that reads a customer support ticket and either answers it
with a reply grounded in the knowledge base, or routes it to a human. Every
automated reply must be justified by a sentence quoted from a retrieved document,
and that quote is verified in code before the reply is allowed through.

Built in Python with ChromaDB for retrieval and Groq for inference. The agent
orchestration is hand-written, with no orchestration framework.

## Architecture

    Classifier -> Retriever -> Judge
                                 |
                    escalate? ---+---> human queue (stop)
                                 |
                             auto_reply
                                 v
                             Drafter <-------------+
                                 v                 |
                            QA Reviewer            | revise (max 3)
                                 |                 |
                        approve? +-----------------+
                                 |
                              approve --> send reply
                                 |
                  (revision cap) +--------> human queue

Five nodes, each with its own prompt and responsibility:

- **Classifier**: category, urgency, sentiment, complexity score.
- **Retriever**: semantic search over docs/ via ChromaDB, returns top 3 chunks
  with distance scores. The only non-LLM node.
- **Judge**: decides auto-reply vs escalate. Must supply a supporting quote from
  a retrieved doc; the quote is checked against the source text in Python, and an
  auto-reply with an unverifiable quote is downgraded to escalation.
- **Drafter**: writes the reply, grounded in the retrieved chunks.
- **QA Reviewer**: checks the draft for unsupported claims and can send it back.

Two things make this a graph rather than a pipeline: the Judge's decision forks
control flow, and the QA Reviewer can loop work back to the Drafter. The loop is
capped at 3 revisions, after which the ticket escalates rather than looping forever.

## Evaluation

50 real tickets sampled from the Bitext customer-support dataset, cleaned of
template placeholders and hand-labeled.

| Metric | Result |
| --- | --- |
| Routing accuracy | 37/50 (74%) |
| False escalations (over-cautious, low harm) | 8 |
| False auto-replies (wrong answer sent silently) | 5 |
| QA caught unsupported claims | 2 of 34 auto-replies (3 rewrites) |

Run it with `python evaluate.py`. Predictions are written to predictions.json.

### Labeling rule

Labels describe what a competent support system *should* do, independent of what
happens to be in docs/:

- **auto_reply**: informational or self-serve questions: policies, timeframes,
  where to find something, how to change something yourself. Also looking *up* a
  specific record.
- **escalate**: acting *on* a specific record (cancel, change, delete an order);
  a dispute, claim, or refund of a stated amount; an explicit request for a human;
  an angry customer, where tone overrides topic.

An earlier version labeled tickets by whether the knowledge base covered the topic.
That was circular: adding documents silently invalidated the labels and moved the
accuracy number without the system changing. Labels were revised once, under the
rule above, before any results were re-scored. When the KB lacks a doc for an
auto_reply ticket, the system escalates and it is recorded as a false escalation,
so coverage gaps stay visible instead of being relabeled away.

### A judgment call worth stating

Three tickets ask to cancel or change a specific order. The system replies with the
documented 2-hour modification policy. Labeling these as successes raises accuracy
to 80% and drops dangerous errors from 5 to 2. They are labeled as escalations here:
a customer who asks to cancel an order and receives a policy paragraph still has an
uncancelled order.

## Known limitations

**Retrieval granularity.** Each document is embedded whole rather than chunked, so
distance reflects document breadth more than whether the answer is inside. Observed
directly: "editing premium account" retrieved registration.md at distance 1.142,
outranking subscriptions.md, which actually contains the answer. Correct
auto-replies occur across a distance range of 0.58 to 1.77, so no distance
threshold usefully separates good matches from bad ones. Chunking is the fix; it is
not implemented.

**Quote verification proves existence, not relevance.** The Judge's quote is checked
for presence in the retrieved text, which stops fabricated citations but not
misapplied ones. Observed: a ticket asking to locate order #48291 was auto-replied
using a real sentence about finding past invoices. The quote verified. Orders are
not invoices.

**Knowledge base coverage.** No documentation exists for accepted payment methods
or early-exit fees, so those tickets escalate. This is visible in the false
escalation count by design.

**Judge consistency.** Two near-identical registration tickets received different
routes in the same run. Non-determinism at the decision boundary is not currently
measured; repeated runs over the same eval set would quantify it.

## Development note

The evidence-quote requirement was added after an earlier evaluation showed the
Judge approving replies it could not support, claiming relevant documentation
existed for tickets the knowledge base did not cover. The Python-side verification
has not rejected a quote since; requiring the evidence in the prompt appears to be
what changed the behavior, with the code check acting as a backstop.

## Layout

    docs/          knowledge base (markdown, one topic per file)
    nodes/         one file per agent
    graph.py       orchestration, branching, revision loop
    llm.py         Groq client wrapper with retry/backoff
    evaluate.py    eval runner
    eval_set.json  50 labeled tickets

## Running it

Requires Python 3.11+ and a Groq API key (free tier at console.groq.com).

    git clone https://github.com/deXter-star1/ai-support-triage.git
    cd ai-support-triage
    python3 -m venv venv && source venv/bin/activate
    pip install groq chromadb

    echo "GROQ_API_KEY=your_key_here" > .env

    python graph.py        # run one ticket through the system
    python evaluate.py     # run the full 50-ticket evaluation

The knowledge base is the markdown files in docs/. ChromaDB embeds them on first
run and caches to chroma_db/; delete that folder to re-index after editing docs.

Note: the full evaluation uses roughly 200k tokens, which is the entire Groq free
tier daily allowance.

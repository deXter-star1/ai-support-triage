"""
Node 3: The Escalation Judge.

Its ONE job: decide whether this ticket can be safely auto-replied, or must go to
a human. This is the FIRST node that makes a real decision -- its output changes
where the ticket goes next in the graph.

Design bias: SAFE DEFAULT. When genuinely uncertain, escalate. A wrong auto-reply
costs trust and fails silently; an unnecessary escalation costs a few seconds of
human time. So the bar for auto-replying is deliberately HIGH.

The judge must justify an auto_reply by quoting the doc sentence that answers the
ticket. That quote is then verified in code against the retrieved text. An LLM can
claim the docs cover a ticket when they do not; a quote either appears in the
source or it does not, and that is checkable.
"""

from llm import call_llm_json
import config


JUDGE_SYSTEM_PROMPT = """You are an escalation judge for a support system. You
decide whether a ticket can be safely handled by an automated reply, or whether
it must be escalated to a human agent.

You will be given the ticket, its classification, and the docs retrieved for it
(with a distance score -- LOWER distance means the doc is a CLOSER match; a high
distance means the knowledge base does not really cover this ticket).

Your guiding principle is SAFETY. A wrong automated reply damages customer trust
and fails silently. An unnecessary escalation only costs a little human time.
So when you are genuinely uncertain, you ESCALATE. Only choose auto_reply when
you are confident it is safe.

Escalate to a human when ANY of these is true:
- The customer is ANGRY, or is making a legal threat, dispute, or formal claim.
- The customer is FRUSTRATED *and* the retrieved docs do not clearly answer them.
  (Frustration alone is NOT a reason to escalate. If the docs plainly answer the
  question, a calm accurate reply is better than a queue wait.)
- The issue is complex, or involves data loss or a billing conflict that goes
  beyond a stated policy.
- No retrieved doc contains a sentence that actually answers this ticket.

Choose auto_reply ONLY if you can point to a specific sentence in a retrieved doc
that answers the ticket. Do not rely on the doc merely being on a related topic.
"Billing doc retrieved for a billing question" is NOT sufficient -- the sentence
answering THIS question must exist.

Respond with ONLY this JSON object and nothing else:

{
  "decision": "<auto_reply or escalate_to_human>",
  "supporting_quote": "<copy the exact sentence from a retrieved doc that answers this ticket, word for word. Use an empty string if none exists.>",
  "reason": "<one short sentence explaining why>"
}"""


def _format_input(ticket_text: str, classification: dict, chunks: list[dict]) -> str:
    """
    Build the user message the Judge reads: the ticket + what earlier nodes found.
    We hand the Judge the retrieval distances on purpose, so it can factor in how
    well the docs actually match.
    """
    lines = [f"TICKET:\n{ticket_text}\n"]

    lines.append("CLASSIFICATION:")
    lines.append(f"- category: {classification.get('category')}")
    lines.append(f"- urgency: {classification.get('urgency')}")
    lines.append(f"- sentiment: {classification.get('sentiment')}")
    lines.append(f"- complexity_score: {classification.get('complexity_score')}\n")

    lines.append("RETRIEVED DOCS (closest first; lower distance = better match):")
    for c in chunks:
        lines.append(f"- [{c['source']}] distance {c['distance']:.3f}:")
        lines.append(c["text"])

    return "\n".join(lines)


def _verify_quote(quote: str, chunks: list[dict]) -> bool:
    """
    Check the judge's supporting quote actually appears in a retrieved doc.

    The judge can claim the docs cover a ticket when they don't. Rather than
    trust that claim, we check it in code: normalize whitespace and look for
    the quote verbatim inside the retrieved text. No match -> the judge either
    fabricated it or had nothing, and auto_reply is not safe.
    """
    if not quote or not quote.strip():
        return False
    needle = " ".join(quote.split()).lower()
    for c in chunks:
        haystack = " ".join(c["text"].split()).lower()
        if needle in haystack:
            return True
    return False


def judge(ticket_text: str, classification: dict, chunks: list[dict]) -> dict:
    """
    Decide auto_reply vs escalate_to_human.

    Inputs:
      ticket_text    -- the raw ticket (string)
      classification -- the dict from the Classifier
      chunks         -- the list of dicts from the Retriever

    Output: a dict {"decision": ..., "supporting_quote": ..., "reason": ...}.
    The "decision" string is what the graph will branch on.
    """
    user_message = _format_input(ticket_text, classification, chunks)
    data = call_llm_json(JUDGE_SYSTEM_PROMPT, user_message, config.MODEL_JUDGE)

    # THE GATE. The judge's decision is a recommendation, not the final word.
    # An auto_reply only stands if its evidence checks out against the docs.
    if data.get("decision") == "auto_reply":
        if not _verify_quote(data.get("supporting_quote", ""), chunks):
            original = data.get("reason", "")
            data["decision"] = "escalate_to_human"
            data["gate_triggered"] = True
            data["reason"] = (f"GATE: auto_reply blocked, supporting quote not "
                              f"found in retrieved docs. (judge said: {original})")

    return data

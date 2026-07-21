"""
Node 5: The QA Reviewer.

Its ONE job: check the Drafter's reply before it goes out, and either APPROVE it
or send it back with feedback. This node can push work BACKWARD (the revision
loop) -- what makes this a real agent graph, not a straight pipeline.

It is a SEPARATE llm call with a DIFFERENT job from the Drafter -- a fresh set of
eyes whose only concern is quality.

Checks three things: groundedness, completeness, tone.

REVISION CAP (stop after 3 tries -> escalate) is enforced by the graph, not here.
"""

from llm import call_llm, extract_json
import config


QA_SYSTEM_PROMPT = """You are a quality reviewer for customer support replies.
You are given the customer's ticket, the help-doc excerpts the reply was based
on, and a DRAFT reply. Decide whether the draft is good enough to send.

Check three things:
1. GROUNDEDNESS: Are the factual claims in the draft SUPPORTED by the provided
   doc excerpts? A claim is grounded if the docs support it -- it does NOT need to
   be quoted word-for-word, and reasonable paraphrasing or clearly-implied detail
   is fine. Only flag a claim if it CONTRADICTS the docs, or states a specific
   policy/number/promise that has NO support in the excerpts at all.
2. COMPLETENESS: Does the draft actually answer the customer's question?
3. TONE: Is it clear, professional, and appropriately empathetic?

IMPORTANT calibration:
- If a claim appears in the excerpts (even reworded), it is GROUNDED. Do not ask
  the drafter to remove or hedge accurate, supported information.
- Adding a genuinely helpful, correct detail that follows from the docs is fine.
- Reserve "revise" for REAL problems: a fabricated policy, an invented number or
  offer, a contradicted fact, a missed question, or a clearly wrong tone.
- Be a reasonable editor, not a paranoid one. A correct, well-grounded draft
  should be APPROVED.

Respond with ONLY this JSON object and nothing else:

{
  "decision": "<approve or revise>",
  "feedback": "<if revise: one or two specific, actionable sentences. If approve:
                an empty string.>"
}"""


def _format_input(ticket_text: str, chunks: list[dict], draft_reply: str) -> str:
    """Build the reviewer's user message: ticket + FULL source docs + the draft."""
    lines = [f"CUSTOMER TICKET:\n{ticket_text}\n"]

    lines.append("DOC EXCERPTS THE REPLY SHOULD BE BASED ON:")
    for c in chunks:
        lines.append(f"\n--- from {c['source']} ---\n{c['text']}")

    lines.append(f"\n\nDRAFT REPLY TO REVIEW:\n{draft_reply}")

    return "\n".join(lines)


def review(ticket_text: str, chunks: list[dict], draft_reply: str) -> dict:
    """
    Review a draft reply.

    Output: {"decision": "approve" | "revise", "feedback": str}.
    On "revise", the feedback is passed back to the Drafter.
    """
    user_message = _format_input(ticket_text, chunks, draft_reply)
    raw = call_llm(
        system_prompt=QA_SYSTEM_PROMPT,
        user_message=user_message,
        model=config.MODEL_QA,
    )
    return extract_json(raw)

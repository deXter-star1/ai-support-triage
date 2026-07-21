"""
Node 4: The Drafter.

Its ONE job: write the actual reply the customer will read -- grounded ONLY in
the retrieved docs. It runs only when the Judge decided auto_reply.

The single hard rule is GROUNDING: the Drafter may use only facts found in the
retrieved chunks. If the docs do not contain the answer, it must say so rather
than invent policy. This is what makes RAG trustworthy instead of a confident
hallucination machine -- and it's why retrieval matters at all.

If the QA Reviewer (next node) sends the draft back, it passes its feedback here,
and the Drafter rewrites taking that feedback into account. That's the revision
loop. On the first attempt there's no feedback, so that part is simply skipped.
"""

from llm import call_llm
import config


DRAFTER_SYSTEM_PROMPT = """You are a customer support agent writing a reply to a
customer's ticket. You will be given the ticket and a set of retrieved help-doc
excerpts.

STRICT RULES:
- Ground every factual claim ONLY in the provided doc excerpts. Do NOT invent
  policies, timeframes, steps, or promises that are not in the excerpts.
- If the excerpts do not contain the information needed to fully answer, say so
  honestly (e.g. "I don't have the exact detail on that, and I'm connecting you
  with a specialist") rather than guessing.
- Match the customer's tone appropriately: be warm and empathetic if they are
  frustrated, but never over-apologize or grovel. Be professional and clear.
- Structure the reply naturally: acknowledge the issue, give the answer/steps
  from the docs, and close politely. Keep it concise.
- Write ONLY the reply text itself -- no subject line, no "Draft:", no meta commentary.

Write the reply now."""


def _format_input(ticket_text: str, chunks: list[dict], feedback: str = "") -> str:
    """
    Build the Drafter's user message: the ticket, the docs it must ground in, and
    (if this is a rewrite) the QA feedback to address.
    """
    lines = [f"CUSTOMER TICKET:\n{ticket_text}\n"]

    lines.append("RETRIEVED HELP-DOC EXCERPTS (your ONLY source of facts):")
    for c in chunks:
        lines.append(f"\n--- from {c['source']} ---\n{c['text']}")

    # On a rewrite, the QA reviewer's feedback is included so the Drafter can fix it.
    if feedback:
        lines.append(
            f"\n\nA reviewer asked you to revise your previous draft. "
            f"Address this feedback in your new version:\n{feedback}"
        )

    return "\n".join(lines)


def draft(ticket_text: str, chunks: list[dict], feedback: str = "") -> str:
    """
    Write a reply grounded in the retrieved docs.

    Inputs:
      ticket_text -- the raw ticket (string)
      chunks      -- the list of dicts from the Retriever
      feedback    -- optional QA feedback, only present on a rewrite

    Output: the reply text (a plain string). Note: unlike the other nodes, the
    Drafter returns free text, not JSON -- because its output IS prose meant to be
    read, not structured data for another node to parse.
    """
    user_message = _format_input(ticket_text, chunks, feedback)
    reply = call_llm(
        system_prompt=DRAFTER_SYSTEM_PROMPT,
        user_message=user_message,
        model=config.MODEL_DRAFTER,
    )
    return reply.strip()

"""
Node 3: The Escalation Judge. Decides auto_reply vs escalate_to_human.
Safe default: when uncertain, escalate.
"""

from llm import call_llm, extract_json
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
- The customer is ANGRY or hostile (not merely mildly frustrated or impatient).
  Note: mild frustration or annoyance ALONE is not grounds to escalate if the
  retrieved docs clearly and fully cover the issue -- a good auto-reply can resolve it.
- The issue is complex (high complexity), or involves a dispute, legal threat,
  data loss, or a refund/billing conflict beyond a simple stated policy.
- The retrieved docs are a weak match (high distance) or clearly do not answer
  the ticket -- i.e. the knowledge base does not cover this.
- Anything about the ticket makes a safe automated answer doubtful.

Choose auto_reply only when the issue is straightforward, the customer is calm or
neutral (or only mildly frustrated), AND the retrieved docs clearly contain the answer.

Respond with ONLY this JSON object and nothing else:

{
  "decision": "<auto_reply or escalate_to_human>",
  "reason": "<one short sentence explaining why>"
}"""


def _format_input(ticket_text, classification, chunks):
    lines = [f"TICKET:\n{ticket_text}\n"]
    lines.append("CLASSIFICATION:")
    lines.append(f"- category: {classification.get('category')}")
    lines.append(f"- urgency: {classification.get('urgency')}")
    lines.append(f"- sentiment: {classification.get('sentiment')}")
    lines.append(f"- complexity_score: {classification.get('complexity_score')}\n")
    lines.append("RETRIEVED DOCS (closest first; lower distance = better match):")
    for c in chunks:
        first_line = c["text"].split("\n")[0]
        lines.append(f"- [{c['source']}] distance {c['distance']:.3f}: {first_line}")
    return "\n".join(lines)


def judge(ticket_text, classification, chunks):
    user_message = _format_input(ticket_text, classification, chunks)
    raw = call_llm(
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_message=user_message,
        model=config.MODEL_JUDGE,
    )
    return extract_json(raw)

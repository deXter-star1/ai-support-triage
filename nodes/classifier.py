"""
Node 1: The Classifier.

Its ONE job: read a raw support ticket and turn it into structured signals --
category, urgency, sentiment, and a complexity score. It does not answer the
customer and does not decide anything. It only labels. Every node after this one
depends on these labels, which is why the Classifier runs first.
"""

from llm import call_llm, extract_json
import config


CLASSIFIER_SYSTEM_PROMPT = """You are a support ticket classifier for a SaaS company.

Read the customer's ticket and extract four signals. Respond with ONLY a JSON
object in exactly this shape, and nothing else (no preamble, no explanation):

{
  "category": "<one of: billing, technical, feature_request, account, other>",
  "urgency": "<one of: low, medium, high, critical>",
  "sentiment": "<one of: satisfied, neutral, frustrated, angry>",
  "complexity_score": <a number from 0.0 to 1.0>
}

Guidance:
- category: what the ticket is fundamentally about.
- urgency: how time-sensitive this is for the customer. A charge dispute or a
  broken production feature is high/critical; a "how do I..." question is low.
- sentiment: the customer's emotional tone, judged from their wording.
- complexity_score: how hard this is to resolve. 0.0 means a one-line canned
  answer fully solves it; 1.0 means it needs deep investigation or a specialist.

Output the JSON object only."""


def classify(ticket_text: str) -> dict:
    """
    Classify a single ticket.

    Input:  the raw ticket text (a string).
    Output: a dict with keys category, urgency, sentiment, complexity_score.
    """
    raw = call_llm(
        system_prompt=CLASSIFIER_SYSTEM_PROMPT,
        user_message=ticket_text,
        model=config.MODEL_CLASSIFIER,
    )
    result = extract_json(raw)
    return result

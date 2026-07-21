"""
Run this FIRST, before anything else.

If it prints a parsed classification and a confirmation line, your whole
foundation works: your API key is set, the groq library is installed, the model
is responding, and your JSON parsing succeeds. Only then do we build agents on
top of it.

    python test_foundation.py
"""

from llm import call_llm, extract_json
import config


def main():
    # Guard: fail loudly and helpfully if the key isn't set.
    if not config.GROQ_API_KEY:
        print("No API key found.")
        print('Set it first:  export GROQ_API_KEY="gsk_..."')
        return

    # A tiny stand-in for what the real Classifier will do later.
    system = (
        "You classify customer support tickets. "
        "Respond with ONLY a JSON object of the form "
        '{"category": "...", "urgency": "..."} and nothing else. '
        "category is one of: billing, technical, feature_request, other. "
        "urgency is one of: low, medium, high, critical."
    )
    ticket = "I was charged twice for my subscription this month and I need the duplicate refunded."

    print("Calling the model via Groq...\n")
    raw = call_llm(system, ticket, config.MODEL_CLASSIFIER)
    print("Raw reply from the model:")
    print(raw)
    print()

    data = extract_json(raw)
    print("Parsed into a Python dict:")
    print(data)
    print()

    print("Foundation works. The model responds and JSON parsing succeeds.")
    print("Next step: build the real Classifier node on top of this.")


if __name__ == "__main__":
    main()

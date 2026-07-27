"""
Test the Escalation Judge -- and prove its SAFE-DEFAULT bias works.

This chains all three nodes built so far:
    Classifier -> Retriever -> Judge
so you see the real pipeline forming.

The tickets are chosen to land on BOTH sides of the line:
  - simple + calm + covered by docs   -> should AUTO_REPLY
  - angry / complex / not covered     -> should ESCALATE

    python test_judge.py
"""

from nodes.classifier import classify
from nodes.retriever import retrieve
from nodes.judge import judge

# (ticket, what we EXPECT, why) -- the "expected" is just for us to eyeball.
TEST_CASES = [
    (
        "How do I reset my password? I forgot it.",
        "auto_reply",
        "simple, calm, clearly covered by the login doc",
    ),
    (
        "I was charged twice, please refund the duplicate.",
        "auto_reply",
        "straightforward, policy clearly covers duplicate charges",
    ),
    (
        "Your app deleted three months of my data and my team is furious. "
        "We are considering legal action and want a full explanation NOW.",
        "escalate_to_human",
        "angry + data loss + legal threat -> must go to a human",
    ),
    (
        "I need help integrating your API with our internal SAP system and "
        "syncing custom fields bidirectionally in real time.",
        "escalate_to_human",
        "complex + not covered by the docs -> escalate",
    ),
]


def main():
    print("Testing the Judge (Classifier -> Retriever -> Judge)\n")
    print("=" * 70)

    correct = 0
    for i, (ticket, expected, why) in enumerate(TEST_CASES, 1):
        # Run the real pipeline so far:
        classification = classify(ticket)
        chunks = retrieve(ticket)
        decision = judge(ticket, classification, chunks)

        got = decision.get("decision")
        match = "OK" if got == expected else "XX  <-- unexpected"
        if got == expected:
            correct += 1

        print(f"\nTicket {i}: {ticket[:70]}{'...' if len(ticket) > 70 else ''}")
        print(f"  classified: {classification.get('sentiment')}, "
              f"complexity {classification.get('complexity_score')}")
        print(f"  top doc:    [{chunks[0]['source']}] (distance {chunks[0]['distance']:.3f})")
        print(f"  DECISION:   {got}  ({match})")
        print(f"  reason:     {decision.get('reason')}")
        print(f"  (expected {expected}: {why})")
        print("-" * 70)

    print(f"\n{correct}/{len(TEST_CASES)} decisions matched expectation.")
    print("The reasons matter as much as the decisions -- read them.")


if __name__ == "__main__":
    main()

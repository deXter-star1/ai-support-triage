"""
Test the Drafter -- and specifically test that GROUNDING works.

Chains: Classifier -> Retriever -> Drafter (skipping the Judge here, since we
want to see drafts for auto-reply-style tickets).

Two kinds of tickets:
  A) covered by the docs      -> the reply should use real facts from them
  B) NOT covered by the docs  -> the reply should admit it and offer a handoff,
                                 NOT invent a policy. This is the grounding test.

    python test_drafter.py
"""

from nodes.classifier import classify
from nodes.retriever import retrieve
from nodes.drafter import draft

TEST_TICKETS = [
    # A) clearly covered by the refunds doc
    ("I was charged twice for my subscription. Can I get the duplicate refunded?",
     "covered -> should cite the real 3-5 business day policy"),

    # A) covered by the login doc
    ("I forgot my password and can't log in. How do I reset it?",
     "covered -> should give the real reset steps"),

    # B) NOT covered by any doc -- the grounding test
    ("Do you offer a student discount, and if so how much?",
     "NOT covered -> should admit it has no info / offer handoff, NOT invent a discount"),
]


def main():
    print("Testing the Drafter (grounding test included)\n")
    print("=" * 70)

    for i, (ticket, note) in enumerate(TEST_TICKETS, 1):
        classification = classify(ticket)
        chunks = retrieve(ticket)
        reply = draft(ticket, chunks)

        print(f"\nTicket {i}: {ticket}")
        print(f"  [{note}]")
        print(f"  top doc: [{chunks[0]['source']}] (distance {chunks[0]['distance']:.3f})")
        print("\n  DRAFTED REPLY:")
        for line in reply.split("\n"):
            print(f"    {line}")
        print("\n" + "-" * 70)

    print("\nKey check: Ticket 3 must NOT invent a student discount.")
    print("If it admits it lacks that info and offers a handoff, grounding works.")


if __name__ == "__main__":
    main()

"""
Feed your OWN ticket through the pipeline built so far.
Runs: Classifier -> Retriever -> Judge on whatever you type.

    python try_ticket.py
"""

from nodes.classifier import classify
from nodes.retriever import retrieve
from nodes.judge import judge


def main():
    print("Type a support ticket (or 'quit' to exit).\n")

    while True:
        ticket = input("Ticket> ").strip()
        if ticket.lower() in ("quit", "exit", "q", ""):
            print("Done.")
            break

        print("\n  running Classifier...")
        classification = classify(ticket)
        print(f"    category:   {classification.get('category')}")
        print(f"    urgency:    {classification.get('urgency')}")
        print(f"    sentiment:  {classification.get('sentiment')}")
        print(f"    complexity: {classification.get('complexity_score')}")

        print("  running Retriever...")
        chunks = retrieve(ticket)
        for rank, c in enumerate(chunks, 1):
            print(f"    {rank}. [{c['source']}] (distance {c['distance']:.3f})")

        print("  running Judge...")
        decision = judge(ticket, classification, chunks)
        print(f"    DECISION: {decision.get('decision')}")
        print(f"    reason:   {decision.get('reason')}")
        print()


if __name__ == "__main__":
    main()

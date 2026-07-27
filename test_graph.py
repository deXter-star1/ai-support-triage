"""
Run whole tickets through the ENTIRE graph, end to end.

Three tickets chosen to drive DIFFERENT paths through the system, so you see the
branch and the loop actually happen:

  1. Simple, covered, calm      -> auto_reply path (draft -> QA approve -> send)
  2. Angry + data loss + legal  -> escalate path (Judge stops it before drafting)
  3. Your own ticket (optional) -> whatever path it earns

    python test_graph.py
"""

from graph import run

TICKETS = [
    "I was charged twice for my subscription. Can I get the duplicate refunded?",
    "Your app deleted three months of my data and my team is furious. "
    "We are considering legal action and want a full explanation NOW.",
]


def main():
    for ticket in TICKETS:
        result = run(ticket)

        # Print the final outcome cleanly after the step-by-step trace.
        print("\n  " + "-" * 60)
        print(f"  FINAL ROUTE: {result.route}")
        if result.route == "auto_reply":
            print("  REPLY SENT TO CUSTOMER:\n")
            for line in result.final_reply.split("\n"):
                print(f"    {line}")
        else:
            print(f"  Handed to a human. Reason: {result.reason}")
        print("  " + "-" * 60)

    print("\n\nBoth tickets flowed through the WHOLE graph automatically.")
    print("Ticket 1 should auto-reply; Ticket 2 should escalate at the Judge.")


if __name__ == "__main__":
    main()

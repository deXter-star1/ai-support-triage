"""
Test the real Classifier node against several very different tickets.

The point: watch the SAME node produce different, sensible labels depending on
the ticket. If the labels shift correctly across these five cases, your first
agent works.

    python test_classifier.py
"""

from nodes.classifier import classify

# Five deliberately different tickets, chosen to exercise different labels.
TEST_TICKETS = [
    "I was charged twice for my subscription this month. Please refund the duplicate.",
    "How do I change my email address on my account?",
    "Your app has been down for 3 hours and my whole team is blocked. This is costing us money and I am furious.",
    "It would be great if you could add a dark mode to the dashboard someday.",
    "I think there might be a small typo on your pricing page, no rush.",
]


def main():
    print("Testing the Classifier on 5 different tickets\n")
    print("=" * 70)

    for i, ticket in enumerate(TEST_TICKETS, 1):
        print(f"\nTicket {i}: {ticket}\n")
        labels = classify(ticket)
        print(f"  category:         {labels.get('category')}")
        print(f"  urgency:          {labels.get('urgency')}")
        print(f"  sentiment:        {labels.get('sentiment')}")
        print(f"  complexity_score: {labels.get('complexity_score')}")
        print("-" * 70)

    print("\nIf the labels above make sense for each ticket, the Classifier works.")


if __name__ == "__main__":
    main()

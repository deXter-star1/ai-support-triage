"""
Test the real Retriever against the docs/ knowledge base.

Watch it pull the RIGHT doc for each ticket, even when the ticket's wording is
nothing like the doc's wording.

    python test_retriever.py

(First run is slow -- it embeds the docs once and saves them. Later runs are fast.)
"""

from nodes.retriever import retrieve

TEST_TICKETS = [
    "I got billed twice this month, can I get the extra charge back?",
    "I'm locked out and the reset email never showed up",
    "how do I get another person from my company onto our plan?",
    "I want to download all my records as a spreadsheet",
]


def main():
    print("Testing the Retriever on 4 tickets\n")
    print("=" * 70)

    for i, ticket in enumerate(TEST_TICKETS, 1):
        print(f"\nTicket {i}: {ticket}\n")
        chunks = retrieve(ticket)
        for rank, chunk in enumerate(chunks, 1):
            preview = chunk["text"].split("\n")[0]  # first line of the doc
            print(f"  {rank}. [{chunk['source']}]  (distance {chunk['distance']:.3f})")
            print(f"     {preview}")
        print("-" * 70)

    print("\nIf the top doc matches each ticket's topic, the Retriever works.")


if __name__ == "__main__":
    main()

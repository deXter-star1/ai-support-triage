from graph import run

TICKETS = [
    "I was charged twice for my subscription. Can I get the duplicate refunded?",
    "Your app deleted three months of my data and my team is furious. "
    "We are considering legal action and want a full explanation NOW.",
]


def main():
    for ticket in TICKETS:
        result = run(ticket)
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

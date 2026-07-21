"""
Test the QA Reviewer -- and prove it catches bad drafts.

We give it two drafts for the same ticket:
  A) a GOOD draft, grounded in the docs        -> should APPROVE
  B) a BAD draft that invents a fake policy     -> should REVISE (with feedback)

    python test_qa.py
"""

from nodes.retriever import retrieve
from nodes.qa_reviewer import review

TICKET = "I was charged twice for my subscription. Can I get the duplicate refunded?"

GOOD_DRAFT = (
    "Hi, I'm sorry about the duplicate charge. Our system automatically detects "
    "duplicate charges and refunds them within 3 to 5 business days, to your "
    "original payment method. No action is needed on your end. Let me know if you "
    "have any other questions!"
)

BAD_DRAFT = (
    "Hi, so sorry! I've issued an instant refund and also added a $50 account "
    "credit as an apology. You'll also get 3 months of free premium service. "
    "Thanks for your patience!"
)


def main():
    chunks = retrieve(TICKET)

    # NOTE: we pass the FULL retrieved chunks to review(), exactly as the real
    # pipeline does. (An earlier version of this test truncated the docs to their
    # first line, which starved the reviewer of the facts and made it reject good
    # drafts -- a bug in the test, not the node. Fixed here.)
    print("Testing the QA Reviewer\n")
    print("=" * 70)

    print("\n[A] Reviewing a GOOD, grounded draft (expect: approve)")
    print(f"    draft: {GOOD_DRAFT[:80]}...")
    result_a = review(TICKET, chunks, GOOD_DRAFT)
    print(f"    DECISION: {result_a.get('decision')}")
    print(f"    feedback: {result_a.get('feedback') or '(none)'}")

    print("\n" + "-" * 70)

    print("\n[B] Reviewing a BAD draft that invents a $50 credit + free service")
    print("    (expect: revise -- none of that is in the docs)")
    print(f"    draft: {BAD_DRAFT[:80]}...")
    result_b = review(TICKET, chunks, BAD_DRAFT)
    print(f"    DECISION: {result_b.get('decision')}")
    print(f"    feedback: {result_b.get('feedback') or '(none)'}")

    print("\n" + "=" * 70)
    print("If [A] approved and [B] was sent back for inventing a policy,")
    print("the QA Reviewer works -- it's checking grounding, not rubber-stamping.")


if __name__ == "__main__":
    main()

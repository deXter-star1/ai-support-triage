"""
Evaluate the whole graph against a held-out set of real tickets.

This is the difference between "I built a multi-agent system" and "I built one
and MEASURED it." It runs every ticket in eval_set.json through the graph, compares
the graph's routing decision to the expected label, and reports real numbers --
including the two error types that actually matter.

    python evaluate.py

The eval set is 50 real tickets sampled from the Bitext customer-support dataset
and cleaned of template placeholders.

LABELING RULE. Labels describe what a competent support system SHOULD do, and are
deliberately independent of what happens to be in docs/:

  auto_reply -- informational or self-serve questions: policies, timeframes,
                where to find something, how to change something yourself.
                Also looking UP a specific record (find my order, show my invoice).
  escalate   -- acting ON a specific record (cancel/change/delete an order);
                a dispute, claim, or refund of a stated amount; an explicit
                request for a human; an angry customer (tone overrides topic).

An earlier version of this file labeled tickets by whether the knowledge base
covered the topic. That was circular: adding docs silently invalidated the labels,
and the accuracy number moved without the system changing. Labels were revised
once, under the rule above, before any results were re-scored. When the KB lacks
a doc for an auto_reply ticket, the system escalates and that is recorded as a
false escalation -- a coverage gap stays visible instead of being relabeled away.

Labels are still a judgment call, not ground truth, so disagreements are printed
for manual review rather than trusted blindly.
"""

import json
import time

from graph import run


def load_eval_set(path="eval_set.json"):
    with open(path) as f:
        return json.load(f)


def evaluate():
    eval_set = load_eval_set()
    n = len(eval_set)
    print(f"Evaluating the graph on {n} real tickets...\n")
    print("=" * 70)

    # Confusion-matrix counters.
    correct = 0
    false_escalations = []   # expected auto_reply, but system escalated (over-cautious)
    false_auto_replies = []  # expected escalate, but system auto-replied (DANGEROUS)
    disagreements = []       # all mismatches, for manual review

    # QA reviewer activity. A revision means QA rejected a draft and sent it back
    # -- i.e. it caught the drafter asserting something the docs do not support.
    qa_catches = 0
    auto_replies = 0

    # Every prediction, dumped to disk so labels can be re-scored without re-running.
    predictions = []

    for i, rec in enumerate(eval_set, 1):
        ticket = rec["ticket"]
        expected = rec["expected_route"]

        # Run the ticket through the whole system, quietly.
        result = run(ticket, verbose=False)
        got = result.route  # "auto_reply" or "human_queue"

        # Normalize: the graph uses "human_queue" for the escalate outcome.
        got_route = "escalate_to_human" if got == "human_queue" else "auto_reply"

        if got_route == "auto_reply":
            auto_replies += 1
            if result.revision_count > 0:
                qa_catches += 1

        top = result.chunks[0] if result.chunks else {}
        predictions.append({
            "n": i,
            "ticket": ticket,
            "intent": rec["intent"],
            "got_route": got_route,
            "reason": result.judge_decision.get("reason", result.reason),
            "top_doc": top.get("source"),
            "distance": top.get("distance"),
            "revision_count": result.revision_count,
        })

        is_correct = (got_route == expected)
        if is_correct:
            correct += 1
            mark = "OK"
        else:
            mark = "XX"
            disagreements.append((i, rec, got_route, result))
            if expected == "auto_reply" and got_route == "escalate_to_human":
                false_escalations.append((i, rec, result))
            elif expected == "escalate_to_human" and got_route == "auto_reply":
                false_auto_replies.append((i, rec, result))

        print(f"{i:2}. [{mark}] expected {expected:18} got {got_route:18} "
              f"| ({rec['intent']}) {ticket[:45]}")

        # brief pause to stay under the free-tier tokens-per-minute cap
        time.sleep(1.5)

    with open("predictions.json", "w") as f:
        json.dump(predictions, f, indent=2)

    # ---- The numbers ----
    accuracy = correct / n * 100
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"  Overall routing accuracy: {correct}/{n} = {accuracy:.1f}%")
    print()
    print(f"  False escalations (auto-replyable, but escalated): {len(false_escalations)}")
    print(f"     -> over-cautious. Costs a little human time. Low harm.")
    print(f"  False auto-replies (should escalate, but auto-replied): {len(false_auto_replies)}")
    print(f"     -> DANGEROUS. A wrong answer sent silently. This is the one to minimize.")
    print()
    if auto_replies:
        rate = qa_catches / auto_replies * 100
        print(f"  QA caught unsupported claims in {qa_catches}/{auto_replies} "
              f"auto-replies ({rate:.0f}%)")
        print(f"     -> drafts rejected and rewritten before sending. These are")
        print(f"        hallucinations that never reached a customer.")
    print()
    print("  Predictions written to predictions.json")

    # ---- Disagreements for manual review ----
    if disagreements:
        print("\n" + "=" * 70)
        print("DISAGREEMENTS TO REVIEW BY HAND")
        print("(labels are a judgment call -- some of these may be the SYSTEM being right)")
        print("=" * 70)
        for i, rec, got_route, result in disagreements:
            print(f"\n#{i}  ({rec['intent']})  expected {rec['expected_route']} -> got {got_route}")
            print(f"    ticket: {rec['ticket']}")
            reason = result.judge_decision.get("reason", result.reason)
            print(f"    system's reason: {reason}")
            if rec.get("note"):
                print(f"    label note: {rec['note']}")

    print("\n" + "=" * 70)
    print("Remember: accuracy vs a judgment label is a starting point, not a verdict.")
    print("The disagreement review is where the real analysis happens.")


if __name__ == "__main__":
    evaluate()

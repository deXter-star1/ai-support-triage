"""
The Graph -- wires all five nodes into one automatic flow.

Until now, YOU were the orchestrator: your test scripts called classify(), then
retrieve(), then judge(), and you decided what ran next. This file writes that
orchestration down as code, so the SYSTEM decides the path for any ticket.

The flow:

    Classifier -> Retriever -> Judge
                                 |
                    escalate_to_human? --> STOP, route to human
                                 |
                             auto_reply
                                 v
                             Drafter <------------------+
                                 v                      |
                            QA Reviewer                 | revise
                                 |                       (with feedback,
                        approve? / revise? --------------+  up to MAX_REVISIONS)
                                 |
                              approve --> SEND reply
                                 |
              (hit MAX_REVISIONS) --> STOP, route to human

Two things a straight pipeline can't do, both handled here:
  1. THE BRANCH  -- the Judge's decision forks the path (conditional edge).
  2. THE LOOP    -- QA can send work back to the Drafter, capped at MAX_REVISIONS
                    so it can never loop forever (a loop with no brake is a bug).
"""

from dataclasses import dataclass, field

from nodes.classifier import classify
from nodes.retriever import retrieve
from nodes.judge import judge
from nodes.drafter import draft
from nodes.qa_reviewer import review


# The brake on the revision loop. After this many rejected drafts, we give up on
# auto-replying and escalate to a human instead of looping forever.
MAX_REVISIONS = 3


@dataclass
class TicketResult:
    """
    Carries everything about one ticket through the graph and out the other side.
    This is the 'state' the whole system accumulates as the ticket moves.
    """
    ticket_text: str

    # filled in as the ticket moves through the nodes
    classification: dict = field(default_factory=dict)
    chunks: list = field(default_factory=list)
    judge_decision: dict = field(default_factory=dict)
    draft_reply: str = ""
    qa_result: dict = field(default_factory=dict)
    revision_count: int = 0

    # the final outcome
    route: str = ""          # "auto_reply" or "human_queue"
    final_reply: str = ""    # the reply text, if auto-answered
    reason: str = ""         # why it ended up where it did
    trace: list = field(default_factory=list)  # human-readable step log

    def step(self, message: str):
        """Record and print a step, so you can watch the ticket move."""
        self.trace.append(message)
        print(f"  {message}")


def run(ticket_text: str, verbose: bool = True) -> TicketResult:
    """
    Run one ticket through the entire graph and return the result.

    This is the whole system in one function call. Everything the test scripts
    did by hand, the graph now does automatically -- including the branch and the
    capped revision loop.
    """
    result = TicketResult(ticket_text=ticket_text)

    if verbose:
        print("\n" + "=" * 70)
        print("NEW TICKET")
        print("=" * 70)
        print(f"  \"{ticket_text}\"\n")

    # --- Node 1: Classify ------------------------------------------------
    result.classification = classify(ticket_text)
    c = result.classification
    result.step(f"Classified: {c.get('category')} / urgency {c.get('urgency')} / "
                f"{c.get('sentiment')} / complexity {c.get('complexity_score')}")

    # --- Node 2: Retrieve ------------------------------------------------
    result.chunks = retrieve(ticket_text)
    top = result.chunks[0]
    result.step(f"Retrieved top doc: [{top['source']}] (distance {top['distance']:.3f})")

    # --- Node 3: Judge  --> THE BRANCH -----------------------------------
    result.judge_decision = judge(ticket_text, result.classification, result.chunks)
    decision = result.judge_decision.get("decision")
    result.step(f"Judge decision: {decision} -- {result.judge_decision.get('reason')}")

    if decision == "escalate_to_human":
        # Branch A: stop here, hand off to a person.
        result.route = "human_queue"
        result.reason = result.judge_decision.get("reason", "Escalated by judge.")
        result.step("--> ROUTE: human_queue (escalated, pipeline stops)")
        return result

    # Branch B: auto_reply -- continue into the draft/review loop.

    # --- Nodes 4 & 5: Draft + QA  --> THE LOOP (capped) ------------------
    feedback = ""
    while True:
        # Draft (first pass has no feedback; rewrites include QA's feedback).
        result.draft_reply = draft(ticket_text, result.chunks, feedback)
        attempt = result.revision_count + 1
        result.step(f"Drafted reply (attempt {attempt})")

        # QA review the draft.
        result.qa_result = review(ticket_text, result.chunks, result.draft_reply)
        qa_decision = result.qa_result.get("decision")

        if qa_decision == "approve":
            result.step("QA: approve")
            result.route = "auto_reply"
            result.final_reply = result.draft_reply
            result.reason = "Draft approved by QA."
            result.step("--> ROUTE: auto_reply (reply approved and sent)")
            return result

        # QA said revise.
        result.revision_count += 1
        feedback = result.qa_result.get("feedback", "")
        result.step(f"QA: revise -- {feedback}")

        # THE BRAKE: too many revisions -> stop and escalate.
        if result.revision_count >= MAX_REVISIONS:
            result.route = "human_queue"
            result.reason = (f"QA could not approve a draft after {MAX_REVISIONS} "
                             f"attempts; escalated.")
            result.step(f"--> ROUTE: human_queue (hit {MAX_REVISIONS}-revision cap)")
            return result
        # otherwise: loop back up and re-draft with the feedback.


if __name__ == "__main__":
    # A quick manual smoke test. The real test file exercises more cases.
    run("I was charged twice for my subscription. Can I get the duplicate refunded?")

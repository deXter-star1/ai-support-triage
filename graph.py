from dataclasses import dataclass, field

from nodes.classifier import classify
from nodes.retriever import retrieve
from nodes.judge import judge
from nodes.drafter import draft
from nodes.qa_reviewer import review

MAX_REVISIONS = 3


@dataclass
class TicketResult:
    ticket_text: str
    classification: dict = field(default_factory=dict)
    chunks: list = field(default_factory=list)
    judge_decision: dict = field(default_factory=dict)
    draft_reply: str = ""
    qa_result: dict = field(default_factory=dict)
    revision_count: int = 0
    route: str = ""
    final_reply: str = ""
    reason: str = ""
    trace: list = field(default_factory=list)

    def step(self, message: str):
        self.trace.append(message)
        print(f"  {message}")


def run(ticket_text: str, verbose: bool = True) -> TicketResult:
    result = TicketResult(ticket_text=ticket_text)

    if verbose:
        print("\n" + "=" * 70)
        print("NEW TICKET")
        print("=" * 70)
        print(f"  \"{ticket_text}\"\n")

    result.classification = classify(ticket_text)
    c = result.classification
    result.step(f"Classified: {c.get('category')} / urgency {c.get('urgency')} / "
                f"{c.get('sentiment')} / complexity {c.get('complexity_score')}")

    result.chunks = retrieve(ticket_text)
    top = result.chunks[0]
    result.step(f"Retrieved top doc: [{top['source']}] (distance {top['distance']:.3f})")

    result.judge_decision = judge(ticket_text, result.classification, result.chunks)
    decision = result.judge_decision.get("decision")
    result.step(f"Judge decision: {decision} -- {result.judge_decision.get('reason')}")

    if decision == "escalate_to_human":
        result.route = "human_queue"
        result.reason = result.judge_decision.get("reason", "Escalated by judge.")
        result.step("--> ROUTE: human_queue (escalated, pipeline stops)")
        return result

    feedback = ""
    while True:
        result.draft_reply = draft(ticket_text, result.chunks, feedback)
        attempt = result.revision_count + 1
        result.step(f"Drafted reply (attempt {attempt})")

        result.qa_result = review(ticket_text, result.chunks, result.draft_reply)
        qa_decision = result.qa_result.get("decision")

        if qa_decision == "approve":
            result.step("QA: approve")
            result.route = "auto_reply"
            result.final_reply = result.draft_reply
            result.reason = "Draft approved by QA."
            result.step("--> ROUTE: auto_reply (reply approved and sent)")
            return result

        result.revision_count += 1
        feedback = result.qa_result.get("feedback", "")
        result.step(f"QA: revise -- {feedback}")

        if result.revision_count >= MAX_REVISIONS:
            result.route = "human_queue"
            result.reason = (f"QA could not approve a draft after {MAX_REVISIONS} "
                             f"attempts; escalated.")
            result.step(f"--> ROUTE: human_queue (hit {MAX_REVISIONS}-revision cap)")
            return result


if __name__ == "__main__":
    run("I was charged twice for my subscription. Can I get the duplicate refunded?")


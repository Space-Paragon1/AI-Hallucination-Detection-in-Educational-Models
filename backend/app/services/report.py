"""Class report: aggregate the scored tutor answers of a class into what a teacher needs to act on.

Which topics the tutor gets wrong, which kinds of mistake it makes (see ``core/categories.py``), which
students were shown answers that needed checking, and the unverified answers to review first. Nothing
is stored: the report is computed from the request and returned.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from backend.app.core.categories import CATEGORIES, categorize_check, topic
from backend.app.core.schemas import (
    BatchResult,
    CategoryRow,
    ClassReport,
    ExampleRef,
    GroupRow,
    QueueRow,
    ReportItem,
    ReportOverview,
    ScoreResponse,
    TopicRow,
)

ERROR_VERDICTS = ("incorrect", "flawed_reasoning")
MAX_EXAMPLES = 3
MAX_QUEUE = 10
_SNIPPET = 140


def _snippet(text: str, n: int = _SNIPPET) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _rate(errors: int, decided: int) -> float | None:
    return round(errors / decided, 4) if decided else None


def _groups(items: list[ReportItem], results: list[ScoreResponse], key: str) -> list[GroupRow]:
    acc: dict[str, Counter] = defaultdict(Counter)
    for item, r in zip(items, results, strict=True):
        name = getattr(item, key)
        if not name:
            continue
        c = acc[name.strip()]
        c["n"] += 1
        c["errors"] += r.verdict in ERROR_VERDICTS
        c["decided"] += r.verdict != "unverified"
        c["blocked"] += r.action == "block_and_verify"
        c["review"] += r.action == "ask_clarifying_or_verify"
    rows = [
        GroupRow(
            name=name, n=c["n"], errors_found=c["errors"], blocked=c["blocked"], sent_to_review=c["review"],
            error_rate=_rate(c["errors"], c["decided"]),
        )
        for name, c in acc.items()
    ]
    return sorted(rows, key=lambda g: (-g.errors_found, -g.blocked, g.name.lower()))


def build_report(items: list[ReportItem], results: list[ScoreResponse]) -> ClassReport:
    verdicts = Counter(r.verdict for r in results)
    actions = Counter(r.action for r in results)
    overview = ReportOverview(
        n=len(results),
        n_questions=len({" ".join(i.question.split()).lower() for i in items}),
        verified_correct=verdicts["correct"],
        errors_found=verdicts["incorrect"] + verdicts["flawed_reasoning"],
        right_answer_wrong_reasoning=verdicts["flawed_reasoning"],
        unverified=verdicts["unverified"],
        blocked=actions["block_and_verify"],
        sent_to_review=actions["ask_clarifying_or_verify"],
        allowed=actions["allow"],
    )

    # Topics, in a fixed teaching order with the out-of-scope bucket last.
    by_topic: dict[str, Counter] = defaultdict(Counter)
    for r in results:
        c = by_topic[topic(r.problem.kind)]
        c["n"] += 1
        c["correct"] += r.verdict == "correct"
        c["errors"] += r.verdict in ERROR_VERDICTS
        c["unverified"] += r.verdict == "unverified"
    topics = [
        TopicRow(
            topic=name, n=c["n"], verified_correct=c["correct"], errors_found=c["errors"], unverified=c["unverified"],
            error_rate=_rate(c["errors"], c["n"] - c["unverified"]),
        )
        for name, c in by_topic.items()
    ]
    topics.sort(key=lambda t: (t.topic.startswith("Other"), -t.errors_found, -t.n, t.topic))

    # Categories: each answer counts once per kind of mistake; the example message is the check that named it.
    counts: Counter = Counter()
    cat_topics: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[ExampleRef]] = defaultdict(list)
    for index, (item, r) in enumerate(zip(items, results, strict=True)):
        if r.verdict not in ERROR_VERDICTS and not r.categories:
            continue
        seen: set[str] = set()
        for check in r.checks:
            code = categorize_check(check.name, check.status, check.message)
            if code is None or code in seen:
                continue
            seen.add(code)
            counts[code] += 1
            cat_topics[code][topic(r.problem.kind)] += 1
            if len(examples[code]) < MAX_EXAMPLES:
                examples[code].append(
                    ExampleRef(index=index, id=item.id, student=item.student, question=_snippet(item.question), message=_snippet(check.message, 220))
                )
    total = sum(counts.values())
    categories = [
        CategoryRow(
            code=code, label=CATEGORIES[code].label, explanation=CATEGORIES[code].explanation, count=n,
            share_of_errors=round(n / total, 4) if total else 0.0, topics=dict(cat_topics[code].most_common()), examples=examples[code],
        )
        for code, n in counts.most_common()
    ]

    # Answers the verifiers could not decide, riskiest first: where a person should look.
    queue = sorted(
        (i for i, r in enumerate(results) if r.verdict == "unverified"),
        key=lambda i: (-results[i].risk, i),
    )[:MAX_QUEUE]
    review_queue = [
        QueueRow(
            index=i, id=items[i].id, student=items[i].student, question=_snippet(items[i].question),
            risk=results[i].risk, verdict=results[i].verdict, action=results[i].action,
        )
        for i in queue
    ]

    return ClassReport(
        overview=overview,
        topics=topics,
        categories=categories,
        students=_groups(items, results, "student"),
        groups=_groups(items, results, "group"),
        review_queue=review_queue,
        results=[BatchResult(id=i.id, result=r) for i, r in zip(items, results, strict=True)],
    )

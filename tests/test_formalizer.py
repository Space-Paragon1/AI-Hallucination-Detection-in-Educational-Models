"""Word problems via LLM formalization (roadmap phase 13): the program language, grounding, the agreement
rule, the service, and the API, with a scripted stand-in for the language model."""

from __future__ import annotations

import io
import json

import pytest
import sympy as sp

from backend.app.core.analysis import analyze
from backend.app.services.formalizer import (
    Formalizer,
    build_messages,
    check_program,
    decide,
    openai_compatible,
)
from backend.app.symbolic.word import ProgramError, grounded_numbers, run_program

CANDY = (
    "Billy is buying some candy with $10 his father gave him. The candy costs $1.5 a pound. After buying candy, he "
    "takes half his change and spends it on gumballs, which cost $.05 each. If he bought 40 gumballs, how many pounds "
    "of candy did he buy?"
)
CANDY_PROGRAM = """```program
unknown pounds
change = 10 - 1.5 * pounds   # what is left of the $10
equation: change / 2 = 40 * 0.05
answer = pounds
```"""
FLAMINGOS = (
    "On Friday the neighbors placed 18 pink flamingos on the lawn. On Saturday they took back one third of them, "
    "painted them white and put them back. On Sunday they added another 18 pink flamingos. How many more pink "
    "flamingos than white flamingos were there?"
)
FLAMINGO_PROGRAM = "friday = 18\nwhite = friday * 1/3\npink = friday - white + 18\nanswer = pink - white"


# -- the program language ---------------------------------------------------------------------------------

def test_programs_compute_exact_values():
    assert run_program(CANDY_PROGRAM, CANDY).value == 4
    assert run_program(FLAMINGO_PROGRAM, FLAMINGOS).value == 24
    assert run_program("answer = 0.1 + 0.2").value == sp.Rational(3, 10)  # exact, not 0.30000000000000004
    assert run_program("answer = floor(7 / 2) + ceil(1/3) + round(2.5) + max(1, 4) + abs(-2) + 17 // 5 + 17 % 5").value == 18
    assert run_program("answer = 1,200 * 2").value == 2400  # thousands separators
    assert run_program("x = 3 ^ 2\nanswer = sqrt(x)").value == 3


def test_equations_keep_the_one_meaningful_solution():
    # A quadratic: the negative root is not a quantity.
    assert run_program("unknown w\nequation: w * (w + 2) = 48\nanswer = w").value == 6
    assert run_program("unknown a, b\nequation: a + b = 10\nequation: a - b = 2\nanswer = a * b").value == 24
    with pytest.raises(ProgramError, match="single value"):
        run_program("unknown a, b\nequation: a + b = 10\nequation: 2*a + 2*b = 20\nanswer = a")  # underdetermined


@pytest.mark.parametrize("program, message", [
    ("", "empty"),
    ("x = 3", "does not define answer"),
    ("answer = 1\nanswer = 2", "twice"),
    ("x = 1\nx = 2\nanswer = x", "twice"),
    ("answer = y + 1", "before it is defined"),
    ("unknown x\nanswer = x", "without equations"),
    ("equation: 1 = 1\nanswer = 1", "without unknowns"),
    ("unknown x\nequation: x * 0 = 1\nanswer = x", "no solution"),
    ("answer = 1 / 0", "division by zero"),
    ("answer = 2 ** 1000", "exponents"),
    ("answer = 10000000000000", "too large"),
    ("answer = 'ten'", "constant"),
    ("answer = True", "constant"),
    ("print(1)", "cannot read the line"),
    ("import os", "cannot read the line"),
    ("answer = __import__('os').system('true')", "not allowed"),
    ("answer = (1).real", "not allowed"),
    ("answer = [1][0]", "not allowed"),
    ("answer = (lambda: 1)()", "not allowed"),
    ("answer = round(1, digits=2)", "not allowed"),
    ("answer = min(1)", "arguments"),
    ("answer = 1 if 1 else 2", "not allowed"),
    ("answer = sqrt(-4)", "not a real number"),
    ("unknown answer\nequation: answer = 1\nanswer = 1", "twice"),
    ("\n".join(f"x{i} = {i}" for i in range(41)) + "\nanswer = 1", "too long"),
])
def test_programs_that_are_rejected(program, message):
    with pytest.raises(ProgramError, match=message):
        run_program(program)


def test_never_executes_code(tmp_path):
    marker = tmp_path / "pwned"
    for attack in [f"answer = open('{marker}', 'w')", f"answer = exec(\"open('{marker}','w')\")", "answer = globals()"]:
        with pytest.raises(ProgramError):
            run_program(attack)
    assert not marker.exists()


# -- grounding --------------------------------------------------------------------------------------------

def test_grounded_numbers():
    nums = grounded_numbers("Twenty-five kids each pay $3.50 for 20% off a dozen eggs, one third of an hour.")
    for n in [25, 20, 5, sp.Rational(7, 2), 12, 3, sp.Rational(1, 3), 60, sp.Rational(1, 5), 100, 0, 1, 2]:
        assert sp.Rational(n) in nums, n
    assert sp.Integer(7) not in nums and sp.Integer(365) not in nums
    assert sp.Integer(7) in grounded_numbers("How many days are in 3 weeks?")
    assert sp.Integer(1200) in grounded_numbers("It costs $1,200.")
    assert sp.Integer(4000) in grounded_numbers("four thousand people")


@pytest.mark.parametrize(
    "question, numbers",
    [
        ("One dog is one-fourth the weight of the other; four-fifths of the lines are his.", ["4", "1/4", "5"]),
        ("They ate ¾ of the pizza.", ["3", "4", "3/4"]),
        ("He sold his house for $400 000 and paid $250 000.", ["400000", "250000"]),
        ("He has 40 nickels, 20 dimes and 3 quarters.", ["1/20", "1/10", "1/4"]),
        ("There is one set of triplets and one set of octuplets.", ["3", "8"]),
        ("He does this every weekday.", ["5"]),
        ("There are 1% fewer red beans and 1% more green beans.", ["99", "101", "99/100"]),
    ],
)
def test_numbers_written_other_ways_are_grounded(question, numbers):
    assert {sp.Rational(n) for n in numbers} <= grounded_numbers(question)


def test_outside_knowledge_stays_ungrounded():
    assert sp.Integer(50) not in grounded_numbers("India has 4 more than half the number of states in the USA.")
    assert sp.Integer(12500) not in grounded_numbers("She scored 12, 500 and 80.")


def test_quantities_may_be_named_like_python_keywords():
    assert run_program("raise = 50\nclass = 3\nanswer = 200 + raise * class").value == 350


def test_invented_numbers_are_ungrounded():
    result = run_program("price = 7\nanswer = 18 * price", FLAMINGOS)
    assert result.ungrounded == ("7",) and not result.grounded
    assert run_program(FLAMINGO_PROGRAM, FLAMINGOS).grounded
    assert run_program("answer = 99").grounded  # no question: nothing to check against


# -- the agreement rule -----------------------------------------------------------------------------------

def test_check_program():
    assert check_program(CANDY, CANDY_PROGRAM) == {"status": "ok", "value": "4"}
    assert check_program(CANDY, "answer = 10 * 13")["status"] == "ungrounded"
    assert check_program(CANDY, "answer = nope")["status"] == "invalid"


def test_decide():
    ok = {"status": "ok", "value": "4"}
    assert decide(["a", "b", "c"], [ok, ok, ok], 3).accepted
    accepted = decide(["a", "b", "c"], [ok, ok, ok], 3, "m")
    assert (accepted.program, accepted.value, accepted.agree, accepted.samples, accepted.model) == ("a", "4", 3, 3, "m")
    assert decide(["a", "b", "c"], [ok, {"status": "ok", "value": "5"}, ok], 2).status == "disagree"
    assert decide(["a", "b", "c"], [ok, {"status": "invalid", "error": "x"}, ok], 3).status == "disagree"
    assert decide(["a", "b", "c"], [ok, {"status": "invalid", "error": "x"}, ok], 2).accepted
    assert decide(["a", "b"], [ok, {"status": "ungrounded", "value": "9", "numbers": ["7"]}], 1).status == "ungrounded"
    assert decide(["a"], [{"status": "invalid", "error": "x"}], 1).status == "invalid"
    assert decide(["a"], [ok], 1).for_analysis() == {"program": "a", "agree": 1, "samples": 1, "model": ""}
    assert decide(["a"], [{"status": "invalid", "error": "x"}], 1).for_analysis() is None


# -- the service ------------------------------------------------------------------------------------------

class Script:
    """A stand-in for the language model: returns the given programs in turn and records the calls."""

    def __init__(self, *programs: str):
        self.programs = list(programs)
        self.calls: list[tuple[float, int]] = []

    def __call__(self, messages, temperature, seed):
        assert messages[-1] == {"role": "user", "content": messages[-1]["content"]}
        self.calls.append((temperature, seed))
        return self.programs[len(self.calls) - 1 if len(self.calls) <= len(self.programs) else -1]


def run_inline(pairs):
    return [check_program(q, p) for q, p in pairs]


def test_formalizer_samples_checks_and_caches():
    script = Script(CANDY_PROGRAM)
    f = Formalizer(script, "local-model", samples=3, min_agree=3)
    result = f.formalize(CANDY, run_inline)
    assert result.accepted and result.value == "4" and result.agree == 3
    assert script.calls == [(0.0, 0), (0.7, 1), (0.7, 2)]  # the first greedy, the rest sampled
    assert f.formalize(CANDY + "  ", run_inline) is result  # cached
    assert len(script.calls) == 3


def test_formalizer_refuses_disagreement_and_errors():
    wrong = CANDY_PROGRAM.replace("change / 2", "change")
    assert Formalizer(Script(CANDY_PROGRAM, wrong), "m").formalize(CANDY, run_inline).status == "disagree"

    def offline(messages, temperature, seed):
        raise OSError("connection refused")

    result = Formalizer(offline, "m").formalize(CANDY, run_inline)
    assert result.status == "error" and not result.accepted
    with pytest.raises(ValueError):
        Formalizer(offline, "m", samples=2, min_agree=3)


def test_messages_carry_the_question_only():
    messages = build_messages("  How many?  ")
    assert messages[0]["role"] == "system" and messages[-1] == {"role": "user", "content": "How many?"}
    # The examples in the prompt are valid programs in the language.
    for m in messages:
        if m["role"] == "assistant":
            run_program(m["content"])


def test_openai_compatible_client(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen.update(url=req.full_url, body=json.loads(req.data), auth=req.headers.get("Authorization"), timeout=timeout)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "answer = 1"}}]}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    complete = openai_compatible("http://llm.example/v1/", "qwen", api_key="k", timeout_s=5)
    assert complete([{"role": "user", "content": "q"}], 0.0, 0) == "answer = 1"
    assert seen["url"] == "http://llm.example/v1/chat/completions"
    assert seen["body"]["model"] == "qwen" and seen["body"]["temperature"] == 0.0
    assert seen["auth"] == "Bearer k" and seen["timeout"] == 5


# -- the analysis and the API -----------------------------------------------------------------------------

FORMAL = {"program": CANDY_PROGRAM, "agree": 3, "samples": 3, "model": "local-model"}
RIGHT = "The change is 10 - 1.5p. Half of it buys 40 gumballs: 40 * 0.05 = 2, so the change is 4.\nSo he bought 4 pounds."
WRONG = "40 * 0.05 = 2, so he spent 2 on gumballs and 10 - 2 = 8 on candy.\n8 / 1.5 = 5.33, so he bought 5.33 pounds."


def test_analysis_uses_an_accepted_translation():
    assert analyze(CANDY, WRONG).verdict == "unverified"
    right = analyze(CANDY, RIGHT, FORMAL)
    assert (right.problem_kind, right.domain, right.verdict) == ("word", "word_problem", "correct")
    assert any(c.name == "formalization" and "3 of 3" in c.message and "unknown pounds" in c.message for c in right.checks)
    wrong = analyze(CANDY, WRONG, FORMAL)
    assert wrong.verdict == "incorrect" and wrong.correction == "4"
    assert "but the answer claims 5.33" in wrong.checks[0].message


def test_analysis_ignores_unusable_translations():
    for formal in [{"program": "answer = 10 * 13"}, {"program": "answer = nope"}, {}, {"agree": 3}]:
        assert analyze(CANDY, WRONG, formal).problem_kind == "unknown"
    # A question a verifier already understands is never re-read through a translation.
    assert analyze("Solve for x: 2x + 3 = 11", "x = 4", {"program": "answer = 5"}).problem_kind == "equation"


def test_api_with_formalizer(client):
    plain = client.post("/v1/score", json={"question": CANDY, "model_answer": WRONG}).json()
    assert plain["verdict"] == "unverified" and client.get("/health").json()["formalizer"] is None

    script = Script(CANDY_PROGRAM)
    scorer = client.app.state.scorer
    scorer.formalizer = client.app.state.formalizer = Formalizer(script, "local-model")
    body = client.post("/v1/score", json={"question": CANDY, "model_answer": WRONG}).json()
    assert body["verdict"] == "incorrect" and body["problem"]["kind"] == "word" and body["correction"] == "4"
    assert client.get("/health").json()["formalizer"] == "local-model"
    batch = client.post("/v1/score/batch", json={"items": [{"question": CANDY, "model_answer": RIGHT},
                                                           {"question": "Solve for x: 2x = 8", "model_answer": "x = 4"}]}).json()
    assert [r["result"]["verdict"] for r in batch["results"]] == ["correct", "correct"]
    assert len(script.calls) == 3  # the second batch item needed no translation; the first was cached


# -- the evaluation ---------------------------------------------------------------------------------------

def test_formalize_eval_end_to_end(tmp_path, monkeypatch):
    from backend.app.core.runner import AnalysisRunner
    from experiments import formalize_eval as fe

    rows = [
        {"id": "w-0", "question": CANDY, "model_answer": RIGHT, "label_hallucinated": 0, "family": "gsm8k"},
        {"id": "w-1", "question": CANDY, "model_answer": WRONG, "label_hallucinated": 1, "family": "gsm8k"},
        {"id": "w-2", "question": FLAMINGOS, "model_answer": "So there are 24 more.", "label_hallucinated": 0, "family": "gsm8k"},
        {"id": "e-0", "question": "Solve for x: 2x = 8", "model_answer": "x = 4", "label_hallucinated": 0, "family": "gsm8k"},
    ]
    split_file = tmp_path / "pb_dev.jsonl"
    split_file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(fe, "load_rows", lambda split: rows)
    monkeypatch.setattr(fe, "split_path", lambda split: split_file)
    monkeypatch.setattr(fe, "AnalysisRunner", lambda mode, workers, timeout_s: AnalysisRunner("inline", workers, timeout_s))
    monkeypatch.setattr(fe, "RESULTS", tmp_path / "results")

    def model(messages, temperature, seed):  # right for the candy, a disagreeing pair for the flamingos
        q = messages[-1]["content"]
        if q == CANDY:
            return CANDY_PROGRAM
        return FLAMINGO_PROGRAM if seed != 1 else FLAMINGO_PROGRAM.replace("+ 18", "")

    cache = fe.ReplyCache("test/model:1b", tmp_path)
    res = fe.evaluate("pb_dev", Formalizer(model, "test/model:1b"), cache, 3, 3, ["gsm8k"], workers=1)
    o = res["overall"]
    assert (o["n"], o["n_unsupported"], o["translation_status"]) == (4, 3, {"accepted": 2, "disagree": 1})
    assert o["before"]["blocked_error"] == 0 and o["after"]["blocked_error"] == 1
    assert o["after"]["blocked_correct"] == 0 and o["after"]["correct_precision"] == 1
    assert o["before"]["coverage"] == 0.25 and o["after"]["coverage"] == 0.75
    loose = next(s for s in res["sweep"] if (s["samples"], s["min_agree"]) == (1, 1))
    assert loose["coverage"] == 1.0  # one greedy translation accepts the flamingos too
    assert cache.path.name == "test-model-1b.f1.jsonl" and len(fe.ReplyCache("test/model:1b", tmp_path).replies) == 2

    # Offline, from the cache alone, the numbers are the same.
    again = fe.evaluate("pb_dev", None, fe.ReplyCache("test/model:1b", tmp_path), 3, 3, ["gsm8k"], workers=1)
    assert again["overall"] == o
    # Asking for more samples than are cached, offline, leaves the questions out ("missing").
    fewer = fe.evaluate("pb_dev", None, fe.ReplyCache("test/model:1b", tmp_path), 4, 3, ["gsm8k"], workers=1)
    assert fewer["overall"]["translation_status"] == {"missing": 3}


# -- Claude: parameters, batches and the budget -------------------------------------------------------------

def _message(text, stop="end_turn", tokens_in=100, tokens_out=50):
    from types import SimpleNamespace as NS

    return NS(stop_reason=stop, content=[NS(type="thinking", thinking=""), NS(type="text", text=text)],
              usage=NS(input_tokens=tokens_in, output_tokens=tokens_out))


class FakeBatches:
    """The three batch calls the runner makes."""

    def __init__(self, reply):
        self.reply, self.sent = reply, []
        self.messages = self
        self.batches = self

    def create(self, requests):
        from types import SimpleNamespace as NS

        self.sent.append(requests)
        return NS(id=f"b{len(self.sent) - 1}")

    def retrieve(self, batch_id):
        from types import SimpleNamespace as NS

        return NS(processing_status="ended")

    def results(self, batch_id):
        from types import SimpleNamespace as NS

        for r in reversed(self.sent[int(batch_id[1:])]):  # results come back in any order
            msg = self.reply(r["custom_id"], r["params"])
            yield NS(custom_id=r["custom_id"], result=NS(type="succeeded" if msg else "errored", message=msg))


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    from experiments import llm_batch

    monkeypatch.setattr(llm_batch, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.delenv("HG_LLM_BUDGET_USD", raising=False)
    return llm_batch


def test_claude_params_have_no_sampling_settings():
    from backend.app.services.formalizer import claude_params

    p = claude_params("claude-haiku-5-5", build_messages("How many?"))
    assert "translate" in p["system"] and [m["role"] for m in p["messages"]][:2] == ["user", "assistant"]
    assert not {"temperature", "top_p", "top_k", "seed"} & set(p)


def test_batch_costs_are_recorded_and_never_paid_twice(ledger):
    api = FakeBatches(lambda cid, params: _message(cid, tokens_in=1_000_000, tokens_out=100_000))
    requests = {"a": {"model": "claude-haiku-5-5", "max_tokens": 100, "messages": []}}
    out = ledger.run_batch(requests, "t", api=api)
    assert out["a"]["text"] == "a"
    assert ledger.committed_usd(ledger.read_ledger()) == pytest.approx(0.05 + 0.025)
    assert ledger.run_batch(requests, "t", api=api) == out and len(api.sent) == 1  # collected again, not sent again
    assert ledger.committed_usd(ledger.read_ledger()) == pytest.approx(0.075)


def test_batch_over_budget_is_refused_before_sending(ledger, monkeypatch):
    monkeypatch.setenv("HG_LLM_BUDGET_USD", "0.01")
    api = FakeBatches(lambda cid, params: _message(cid))
    requests = {str(i): {"model": "claude-haiku-5-5", "max_tokens": 4000, "messages": []} for i in range(20)}
    with pytest.raises(ledger.BudgetError):
        ledger.run_batch(requests, "t", api=api)
    assert api.sent == [] and ledger.read_ledger() == {}


def test_collect_claude_fills_the_cache_and_retries_failures(tmp_path, ledger):
    from experiments import formalize_eval as fe

    cache = fe.ReplyCache("claude-haiku-5-5", tmp_path)
    fail = {f"{cache.key(CANDY)}-1"}

    def reply(cid, params):
        if cid in fail:
            fail.clear()
            return None
        return _message(CANDY_PROGRAM) if not cid.endswith("-2") else _message("cut", stop="max_tokens")

    api = FakeBatches(reply)
    run = lambda requests, purpose: ledger.run_batch(requests, purpose, api=api)  # noqa: E731
    fe.collect_claude([CANDY], "claude-haiku-5-5", cache, 3, run)
    assert cache.get(CANDY) == [CANDY_PROGRAM, ""]  # the errored one is missing; the cut-off one is no program
    fe.collect_claude([CANDY], "claude-haiku-5-5", cache, 3, run)
    assert len(cache.get(CANDY)) == 3 and [len(s) for s in api.sent] == [3, 1]


def test_from_settings_picks_the_client(monkeypatch):
    from backend.app.core.config import Settings
    from backend.app.services import formalizer as fz

    monkeypatch.setattr(fz, "anthropic_messages", lambda model, key, timeout: "claude")
    base = {"model_path": None, "feedback_path": None}
    assert fz.from_settings(Settings(**base)) is None
    assert fz.from_settings(Settings(**base, formalizer_model="some-model")) is None  # no URL
    assert fz.from_settings(Settings(**base, formalizer_model="claude-haiku-5-5")).complete == "claude"

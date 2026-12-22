"""Word problems via LLM formalization (roadmap phase 13): the LLM translates, it never judges.

For a question no symbolic verifier understands, a language model is asked several times to translate
the question (never the answer) into a short program (``symbolic/word.py``). Each program is run by the
verification workers, under their time limit. The translation is accepted only if

* every program the model wrote runs and has a single numeric answer,
* none of them uses a number the question does not state (no invented prices or counts), and
* at least ``min_agree`` of them agree on the value and none disagrees.

Only then does the answer's final value get compared with it, by the same code that checks every other
"value" problem; otherwise the question stays unverified. Several independent translations agreeing is
the guard against the model misreading the problem: one misreading can still pass, which is why the
evaluation reports how often an accepted translation was wrong (``experiments/formalize_eval.py``).

Disabled unless ``HG_FORMALIZER_MODEL`` is set. A Claude model is called through the Anthropic SDK (key:
``HG_FORMALIZER_API_KEY`` or ``ANTHROPIC_API_KEY``); any other model through the OpenAI-compatible chat
endpoint at ``HG_FORMALIZER_URL``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import urllib.request
from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

PROMPT_VERSION = "f1"
SYSTEM_PROMPT = """You translate math word problems into a tiny program. You do not solve them in words.

The language:
- `name = expression` defines a quantity from numbers in the problem and earlier names.
- `unknown name` declares a quantity the problem only describes through a condition; then write the
  condition as `equation: expression = expression`. Use this when the problem works backwards.
- Expressions use numbers, names, + - * / ** ( ) and floor, ceil, round, min, max, abs, sqrt.
- The last line is `answer = expression`: the quantity the question asks for.

Rules:
- Use only numbers that appear in the problem. Write "one third" as 1/3, "20%" as 20/100, "twice" as 2 *,
  "a dozen" as 12, and unit conversions such as 60 minutes per hour as numbers.
- One statement per line, snake_case names, no units in expressions, no thousands separators.
- Reply with the program only, in one ```program block."""

EXAMPLE_QUESTION = (
    "A baker makes 3 trays of 24 cookies. She sells two thirds of them at $1.50 each and gives the rest to "
    "friends. How much money does she make?"
)
EXAMPLE_PROGRAM = """```program
cookies = 3 * 24
sold = cookies * 2/3
answer = sold * 1.50
```"""
EXAMPLE_QUESTION_2 = (
    "Tom has some marbles. He gives 5 to his sister and then buys twice as many as he has left. Now he has "
    "36 marbles. How many did he start with?"
)
EXAMPLE_PROGRAM_2 = """```program
unknown start
left = start - 5
equation: left + 2 * left = 36
answer = start
```"""


def build_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": EXAMPLE_QUESTION},
        {"role": "assistant", "content": EXAMPLE_PROGRAM},
        {"role": "user", "content": EXAMPLE_QUESTION_2},
        {"role": "assistant", "content": EXAMPLE_PROGRAM_2},
        {"role": "user", "content": question.strip()},
    ]


# A completion function: (messages, temperature, seed) -> text. Injectable for tests and offline caches.
Complete = Callable[[list[dict], float, int], str]


def openai_compatible(url: str, model: str, api_key: str = "", timeout_s: float = 60.0, max_tokens: int = 400) -> Complete:
    """Chat completions from any OpenAI-compatible server."""
    endpoint = url.rstrip("/") + "/chat/completions"

    def complete(messages: list[dict], temperature: float, seed: int) -> str:
        body = json.dumps({
            "model": model, "messages": messages, "temperature": temperature, "seed": seed, "max_tokens": max_tokens,
        }).encode()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"] or ""

    return complete


def claude_params(model: str, messages: list[dict], max_tokens: int = 4000, effort: str = "low") -> dict:
    """Messages API parameters. Claude takes no temperature or seed: repeated requests are independent draws.
    ``max_tokens`` covers the model's thinking as well as the program."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    return {
        "model": model, "max_tokens": max_tokens, "system": system, "output_config": {"effort": effort},
        "messages": [m for m in messages if m["role"] != "system"],
    }


def anthropic_messages(model: str, api_key: str = "", timeout_s: float = 60.0) -> Complete:
    """Claude, through the Anthropic SDK (imported here, so it is only needed when it is used)."""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key or None, timeout=timeout_s)

    def complete(messages: list[dict], temperature: float, seed: int) -> str:
        reply = client.messages.create(**claude_params(model, messages))
        if reply.stop_reason != "end_turn":  # cut off or declined: not a program
            return ""
        return "".join(b.text for b in reply.content if b.type == "text")

    return complete


@dataclass
class Formalization:
    """The outcome of translating one question. ``accepted`` means the analysis may use ``program``."""

    status: str                     # accepted | disagree | ungrounded | invalid | error
    program: str | None = None      # one of the agreeing programs (the first)
    value: str | None = None        # the agreed value, for display
    agree: int = 0                  # how many programs gave that value
    samples: int = 0
    model: str = ""
    details: list[dict] = field(default_factory=list)  # per sample: status, value or error

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"

    def for_analysis(self) -> dict | None:
        """What the verification worker needs (plain data, so it crosses process boundaries)."""
        if not self.accepted:
            return None
        return {"program": self.program, "agree": self.agree, "samples": self.samples, "model": self.model}

    def to_dict(self) -> dict:
        return {
            "status": self.status, "program": self.program, "value": self.value, "agree": self.agree,
            "samples": self.samples, "model": self.model, "details": self.details,
        }


def check_program(question: str, program: str) -> dict:
    """Run one program against its question (in a worker): its value, or why it was rejected."""
    from backend.app.symbolic.word import ProgramError, run_program

    try:
        result = run_program(program, question)
    except (ProgramError, ValueError, TypeError, ZeroDivisionError, NotImplementedError, RecursionError, AttributeError) as exc:
        return {"status": "invalid", "error": str(exc)[:200]}
    if not result.grounded:
        return {"status": "ungrounded", "value": str(result.value), "numbers": list(result.ungrounded)}
    return {"status": "ok", "value": str(result.value)}


def decide(programs: list[str], checks: list[dict], min_agree: int, model: str = "") -> Formalization:
    """Accept a translation only if enough programs agree and none disagrees or invents a number."""
    details = [{k: v for k, v in c.items()} for c in checks]
    n = len(programs)
    ok = [(p, c["value"]) for p, c in zip(programs, checks, strict=True) if c["status"] == "ok"]
    if any(c["status"] == "ungrounded" for c in checks):
        return Formalization("ungrounded", samples=n, model=model, details=details)
    if not ok:
        return Formalization("invalid", samples=n, model=model, details=details)
    counts = Counter(v for _, v in ok)
    value, agree = counts.most_common(1)[0]
    if len(counts) > 1 or agree < min_agree:
        return Formalization("disagree", value=value, agree=agree, samples=n, model=model, details=details)
    program = next(p for p, v in ok if v == value)
    return Formalization("accepted", program=program, value=value, agree=agree, samples=n, model=model, details=details)


class Formalizer:
    """Translate questions with an LLM, check the programs in the workers, and cache the outcome."""

    def __init__(self, complete: Complete, model: str, samples: int = 3, min_agree: int = 3,
                 temperature: float = 0.7, cache_size: int = 512):
        if samples < 1 or not 1 <= min_agree <= samples:
            raise ValueError("need 1 <= min_agree <= samples")
        self.complete = complete
        self.model = model
        self.samples = samples
        self.min_agree = min_agree
        self.temperature = temperature
        self._cache: OrderedDict[str, Formalization] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def key(self, question: str) -> str:
        return hashlib.sha256(f"{PROMPT_VERSION}\n{self.model}\n{question.strip()}".encode()).hexdigest()

    def programs(self, question: str) -> list[str]:
        """``samples`` translations: the first at temperature 0, the others sampled with fixed seeds."""
        messages = build_messages(question)
        return [self.complete(messages, 0.0 if i == 0 else self.temperature, i) for i in range(self.samples)]

    def formalize(self, question: str, run_checks: Callable[[list[tuple[str, str]]], list[dict]]) -> Formalization:
        """``run_checks`` runs ``check_program`` on (question, program) pairs, normally in the workers."""
        key = self.key(question)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        try:
            programs = self.programs(question)
        except Exception as exc:  # network, server or format errors: the question just stays unverified
            logger.warning("Formalizer request failed: %s", type(exc).__name__)
            return Formalization("error", samples=self.samples, model=self.model, details=[{"error": type(exc).__name__}])
        result = decide(programs, run_checks([(question, p) for p in programs]), self.min_agree, self.model)
        with self._lock:
            self._cache[key] = result
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return result


def from_settings(settings) -> Formalizer | None:
    model = settings.formalizer_model
    if not model:
        return None
    if settings.formalizer_url:
        complete = openai_compatible(settings.formalizer_url, model, settings.formalizer_api_key, settings.formalizer_timeout_s)
    elif model.startswith("claude-"):
        complete = anthropic_messages(model, settings.formalizer_api_key, settings.formalizer_timeout_s)
    else:
        return None
    return Formalizer(complete, model, settings.formalizer_samples, settings.formalizer_min_agree)


__all__ = ["Formalization", "Formalizer", "anthropic_messages", "build_messages", "check_program", "claude_params", "decide",
           "from_settings", "openai_compatible"]

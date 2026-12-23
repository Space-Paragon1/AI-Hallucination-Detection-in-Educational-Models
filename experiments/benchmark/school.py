"""School questions added in v1.11.0 (separate family set, ``data/school/``).

For ``backend/app/symbolic/school.py`` and the form checks on factoring and rationalizing. Seven families; the
right answers are computed here by other means than the verifier's (brute force over the range, term by term,
long division, a numeric angle), so a formula error in one of them shows up as a disagreement.

- ``range_sum``: sums and counts of multiples, odd or even integers in a range. Errors: one term too few or too
  many, the first multiple outside the range, a count given for a sum, half forgotten.
- ``sequence``: a term or a partial sum of an arithmetic or geometric sequence. Errors: n for n - 1, the last
  term given for the sum, adding instead of multiplying.
- ``base``: conversion between bases. Errors: remainders read top to bottom, one wrong remainder, a zero dropped.
- ``quadrant``: a trigonometric value from another and the quadrant. Errors: the sign of the quadrant ignored,
  a double angle taken as twice the value, sin and cos exchanged.
- ``factor``: quadratics and cubics. Errors: signs, a pair with the right product and the wrong sum, stopping early.
- ``rationalize``: a/(b ± c sqrt(d)). Errors: a sum of squares for the difference, the conjugate missing above,
  the root left below.
- ``k_letters``: words of k letters from a word with repeated letters. Errors: repeats ignored, all letters used.

Every family has a severity-2 error (right work, wrong final statement). Run ``python -m experiments.benchmark.school``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import sympy as sp

from experiments.benchmark.families import Instance, Solution, Step
from experiments.benchmark.mathfmt import fmt
from experiments.benchmark.values import _examples, _instance, _sol

OUT_DIR = Path("data/school")
X = sp.Symbol("x")


def _bump(v: int, rng: random.Random) -> int:
    return v + rng.choice([-10, -2, -1, 1, 2, 10])


def range_sum(rng: random.Random) -> Instance | None:
    lo, hi = rng.randint(1, 300), rng.randint(320, 900)
    kind = rng.choice(["multiples", "multiples", "odd", "even"])
    k = rng.randint(3, 19) if kind == "multiples" else 2
    keep = (lambda n: n % k == 0) if kind != "odd" else (lambda n: n % 2 == 1)
    if keep(lo) or keep(hi):
        return None
    items = [n for n in range(lo, hi + 1) if keep(n)]
    total = rng.random() < 0.6
    what = f"multiples of {k}" if kind == "multiples" else f"{kind} integers"
    where = rng.choice([f"between {lo} and {hi}", f"from {lo} to {hi}"])
    if total:
        question = rng.choice([f"Find the sum of all {what} {where}.", f"What is the sum of the {what} {where}?"])
    elif kind == "multiples" and rng.random() < 0.5:
        question = f"How many integers {where} are divisible by {k}?"
    else:
        question = rng.choice([f"How many {what} are there {where}?", f"Find the number of {what} {where}."])
    first, last, n = items[0], items[-1], len(items)
    noun = "sum" if total else "count"

    def build(err: str | None) -> Solution | None:
        f, m = first, n
        if err == "term_lost":
            m = n - 1
        elif err == "term_extra":
            m = n + 1
        elif err == "start_outside":
            f = first - k
            m = n + 1
        steps = [Step("The first one is", str(f)), Step("The last one is", str(last))]
        shown_m = f"({last} - {f})/{k} + 1 = {m}" if m == (last - f) // k + 1 else f"({last} - {f})/{k} = {m}" if m == (last - f) // k else str(m)
        steps.append(Step("Count them", shown_m))
        value = m
        if total:
            value = Fraction(m * (f + last), 2)
            if err == "half_forgotten":
                value = m * (f + last)
                steps.append(Step("Add them", f"{m} * ({f} + {last}) = {value}"))
            elif err == "count_for_sum":
                return _sol(steps, m, rng, noun)
            else:
                steps.append(Step("Add them", f"{m} * ({f} + {last})/2 = {value}"))
        elif err in ("half_forgotten", "count_for_sum"):
            return None
        if err == "final_transcription":
            value = _bump(int(value), rng)
        return _sol(steps, value, rng, noun)

    names = [("term_lost", 3), ("term_extra", 3), ("start_outside", 3), ("half_forgotten", 3), ("count_for_sum", 3), ("final_transcription", 2)]
    return _instance("range_sum", (kind, k, lo, hi, total), question, question, build, names, level="Algebra II")


def sequence(rng: random.Random) -> Instance | None:
    arithmetic = rng.random() < 0.6
    total = rng.random() < 0.5
    if arithmetic:
        a, d, n = rng.randint(-20, 40), rng.choice([i for i in range(-9, 13) if i]), rng.randint(12, 60)
        terms = [a + d * i for i in range(n)]
    else:
        a, d, n = rng.randint(1, 9), rng.choice([2, 3, -2]), rng.randint(6, 10)
        terms = [a * d**i for i in range(n)]
    listed = ", ".join(map(str, terms[:rng.choice([3, 4])]))
    kind = "arithmetic" if arithmetic else "geometric"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10 if n % 100 not in (11, 12, 13) else 0, "th")
    question = (f"Find the sum of the first {n} terms of the {kind} sequence {listed}, ..." if total
                else rng.choice(["Find", "What is"]) + f" the {n}{suffix} term of the {kind} sequence {listed}, ...")
    noun = "sum" if total else "term"

    def build(err: str | None) -> Solution | None:
        m = n if err == "n_for_n_minus_1" else n - 1
        if arithmetic:
            last = a + m * d
            steps = [Step("The common difference is", str(d)), Step("The last term needed is", f"{a} + {m} * ({d}) = {last}")]
        else:
            last = a * d**m
            steps = [Step("The common ratio is", str(d)), Step("The last term needed is", f"{a} * ({d})^{m} = {last}")]
        value = last
        if err == "added_for_multiplied":
            if arithmetic or total:
                return None
            value = a + m * d
            steps[-1] = Step("The last term needed is", f"{a} + {m} * ({d}) = {value}")
        if total:
            if err == "last_for_sum":
                return _sol(steps, last, rng, noun)
            if arithmetic:
                value = Fraction(n * (a + last), 2)
                steps.append(Step("Add the terms", f"{n} * ({a} + ({last}))/2 = {value}"))
            else:
                value = Fraction(d * last - a, d - 1)
                steps.append(Step("Add the terms", f"(({d}) * ({last}) - {a})/(({d}) - 1) = {value}"))
        elif err == "last_for_sum":
            return None
        if err == "final_transcription":
            value = _bump(int(value), rng)
        return _sol(steps, value, rng, noun)

    assert build(None).boxed == str(sum(terms) if total else terms[-1])
    names = [("n_for_n_minus_1", 3), ("last_for_sum", 3), ("added_for_multiplied", 3), ("final_transcription", 2)]
    return _instance("sequence", (kind, a, d, n, total), question, question, build, names, level="Algebra II")


def base(rng: random.Random) -> Instance | None:
    to_ten = rng.random() < 0.35
    b = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 16])
    n = rng.randint(20, 255) if b == 2 else rng.randint(60, 4000)
    symbols = "0123456789ABCDEF"
    rest, digits, rows = n, "", []
    while rest:
        rows.append((rest, rest // b, rest % b))
        digits = symbols[rest % b] + digits
        rest //= b
    name = {2: "binary", 8: "octal", 16: "hexadecimal"}.get(b)
    if to_ten:
        question = rng.choice([f"Convert {digits} from base {b} to base 10.", f"Convert the base {b} number {digits} to base 10."][: 1 if b == 16 else 2])
        latex = f"Convert ${digits}_{{{b}}}$ to base 10."
    else:
        question = rng.choice([f"Convert {n} from base 10 to base {b}.", f"Convert {n} to base {b}.", f"Write {n} in base {b}."]
                              + ([f"Convert {n} to {name}."] if name else []))
        latex = f"Convert ${n}_{{10}}$ to base {b}."

    def build(err: str | None) -> Solution | None:
        if to_ten:
            value = n
            if err == "remainder_slip":
                value = n + b * rng.choice([-1, 1])
            elif err in ("read_backwards", "zero_dropped"):
                return None
            powers = " + ".join(f"{int(c, 16)} * {b}^{len(digits) - 1 - i}" for i, c in enumerate(digits))
            steps = [Step("Write out the powers", f"{powers} = {value}")]
            if err == "final_transcription":
                value = _bump(value, rng)
            return _sol(steps, value, rng, "number")
        ds = digits
        shown = list(rows)
        if err == "read_backwards":
            ds = digits[::-1].lstrip("0")
        elif err == "zero_dropped":
            if "0" not in digits:
                return None
            ds = digits.replace("0", "", 1)
        elif err == "remainder_slip":
            i = rng.randrange(len(rows) - 1)
            r = (rows[i][2] + rng.randint(1, b - 1)) % b
            shown[i] = (rows[i][0], rows[i][1], r)
            ds = "".join(symbols[t[2]] for t in reversed(shown))
        if err == "final_transcription":
            i = rng.randrange(1, len(ds))
            ds = ds[:i] + symbols[(int(ds[i], 16) + rng.randint(1, b - 1)) % b] + ds[i + 1 :]
        if ds == digits and err:
            return None
        steps = [Step(f"Divide by {b}", f"{x} / {b} = {q} remainder {r}") for x, q, r in shown]
        final = rng.choice([ds, ds, f"{ds} (base {b})", f"{ds}_{b}"])
        return Solution(steps, final, final)

    names = [("read_backwards", 3), ("zero_dropped", 3), ("remainder_slip", 3), ("final_transcription", 2)]
    return _instance("base", (n, b, to_ten), question, latex, build, names, level="Pre-Algebra")


_TRIPLES = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (20, 21, 29), (9, 40, 41), (12, 35, 37)]


def quadrant(rng: random.Random) -> Instance | None:
    p, q_, r = rng.choice(_TRIPLES)
    if rng.random() < 0.5:
        p, q_ = q_, p
    quad = rng.randint(1, 4)
    sx, sy = {1: (1, 1), 2: (-1, 1), 3: (-1, -1), 4: (1, -1)}[quad]
    sin, cos = Fraction(sy * p, r), Fraction(sx * q_, r)
    value_of = {"sin": sin, "cos": cos, "tan": sin / cos}
    given = rng.choice(["sin", "cos", "tan"])
    goal, double = rng.choice(["sin", "cos", "tan"]), rng.random() < 0.5
    if goal == given and not double:
        return None
    v = rng.choice(["x", "A", "theta", "alpha"])
    names_q = [f"with {v} in the {['first', 'second', 'third', 'fourth'][quad - 1]} quadrant", f"and {v} is in quadrant {['I', 'II', 'III', 'IV'][quad - 1]}"]
    if quad == 1:
        names_q.append(f"and {v} is acute")
    arg = f"2{v}" if double else v
    question = f"If {given}({v}) = {value_of[given]} {rng.choice(names_q)}, find the exact value of {goal}({arg})."
    vt = "\\" + v if len(v) > 1 else v
    latex = (f"Given that $\\{given} {vt} = {'-' if value_of[given] < 0 else ''}\\frac{{{abs(value_of[given].numerator)}}}{{{value_of[given].denominator}}}$ and "
             f"${vt}$ is in quadrant {['I', 'II', 'III', 'IV'][quad - 1]}, find $\\{goal}({'2' if double else ''}{vt})$.")

    def result(s: Fraction, c: Fraction, twice: bool) -> Fraction:
        if not twice:
            return {"sin": s, "cos": c, "tan": s / c}[goal]
        return {"sin": 2 * s * c, "cos": c * c - s * s, "tan": 2 * s * c / (c * c - s * s)}[goal]

    truth = result(sin, cos, double)
    angle = math.atan2(sin, cos) * (2 if double else 1)
    assert abs(float(truth) - getattr(math, goal)(angle)) < 1e-9

    def build(err: str | None) -> Solution | None:
        s, c = sin, cos
        if err == "sign_ignored":
            s = s if given == "sin" else abs(s)
            c = c if given == "cos" else abs(c)
        elif err == "swapped":
            s, c = c, s
        value = result(s, c, double)
        steps = [Step("The other values are", f"sin({v}) = {s}, cos({v}) = {c}")]
        if err == "double_value":
            if not double:
                return None
            value = 2 * result(sin, cos, False)
            steps.append(Step("Double it", f"2 * ({result(sin, cos, False)}) = {value}"))
        elif double:
            # squares are written out: the LaTeX renderer drops the brackets of (-3/5)^2
            shown = {"sin": f"2 * ({s}) * ({c}) = {value}", "cos": f"{c * c} - {s * s} = {value}",
                     "tan": f"({2 * s / c})/(1 - {(s / c) ** 2}) = {value}"}[goal]
            steps.append(Step("Use the double angle formula", shown))
        elif goal == "tan":
            steps.append(Step("Divide", f"({s})/({c}) = {value}"))
        if err == "final_transcription":
            value = -value
        if err and value == truth:
            return None
        return _sol(steps, value, rng, "value")

    names = [("sign_ignored", 3), ("swapped", 3), ("double_value", 3), ("final_transcription", 2)]
    return _instance("quadrant", (p, q_, r, quad, given, goal, double), question, latex, build, names, level="Trigonometry")


def _linear(a: int, b: int) -> str:
    return "(" + fmt(a * X + b) + ")"


def factor(rng: random.Random) -> Instance | None:
    a, p, q_ = rng.choice([1, 1, 1, 2, 3]), rng.choice([i for i in range(-9, 10) if i]), rng.choice([i for i in range(-9, 10) if i])
    g = rng.choice([1, 1, 1, 2, 3, 5])
    if math.gcd(a, p) != 1 or (a == 1 and p == q_):
        return None
    cubic = rng.random() < 0.3
    whole = sp.expand(g * (a * X + p) * (X + q_) * (X if cubic else 1))
    front = (str(g) if g > 1 else "") + ("x" if cubic else "")
    question = rng.choice(["Factor completely: {e}.", "Factor {e}.", "Factor completely over the integers: {e}."]).format(e=fmt(whole))

    def build(err: str | None) -> Solution | None:
        p1, q1 = p, q_
        if err == "signs":
            if p + a * q_ == 0:
                return None  # a difference of squares: both sign choices are the same factors
            p1, q1 = -p, -q_
        elif err == "wrong_pair":
            if a != 1:
                return None
            pairs = [(u, p * q_ // u) for u in range(-81, 82) if u and p * q_ % u == 0 and u + p * q_ // u != p + q_]
            if not pairs:
                return None
            p1, q1 = rng.choice(pairs)
        inner = fmt(sp.expand((a * X + p) * (X + q_)))
        steps = [Step("Take out the common factor", f"{fmt(whole)} = {front}({inner})")] if front else []
        done = f"{front}{_linear(a, p1)}{_linear(1, q1)}"
        if err == "stopped_early":
            return Solution(steps, f"{front}({inner})", f"{front}({inner})") if front else None
        steps.append(Step("Factor the quadratic", f"{inner} = {_linear(a, p1)}{_linear(1, q1)}"))
        if err == "final_transcription":
            done = f"{front}{_linear(a, p)}{_linear(1, q_ + rng.choice([-1, 1]) if abs(q_) > 1 else q_ + (1 if q_ > 0 else -1))}"
        return Solution(steps, done, done)

    names = [("signs", 3), ("wrong_pair", 3), ("stopped_early", 3), ("final_transcription", 2)]
    return _instance("factor", (g, a, p, q_, cubic), question, question.replace(fmt(whole), f"${fmt(whole)}$"), build, names, level="Algebra I")


def rationalize(rng: random.Random) -> Instance | None:
    d = rng.choice([2, 3, 5, 6, 7, 10, 11])
    b, c, a = rng.randint(1, 9), rng.choice([1, 1, 1, 2, 3]), rng.randint(1, 12)
    sign = rng.choice([1, -1])
    low = b * b - c * c * d
    if low == 0:
        return None
    root = (f"{c}*" if c > 1 else "") + f"sqrt({d})"
    below = f"{b} {'+' if sign > 0 else '-'} {root}"
    question = rng.choice(["Rationalize the denominator: {e}.", "Rationalize the denominator of {e}.", "Rationalize and simplify {e}."]).format(e=f"{a}/({below})")
    latex = f"Rationalize the denominator: $\\frac{{{a}}}{{{b} {'+' if sign > 0 else '-'} {c if c > 1 else ''}\\sqrt{{{d}}}}}$."
    exact = a / (b + sign * c * math.sqrt(d))

    def text(u: int, w: int, den: int) -> str:
        if den < 0:
            u, w, den = -u, -w, -den
        g = math.gcd(math.gcd(u, w), den)
        u, w, den = u // g, w // g, den // g
        top = f"{u} {'+' if w > 0 else '-'} {(str(abs(w)) + '*') if abs(w) > 1 else ''}sqrt({d})"
        return top if den == 1 else f"({top})/{den}"

    def build(err: str | None) -> Solution | None:
        s, den = -sign, low
        if err == "sum_of_squares":
            den = b * b + c * c * d
        elif err == "conjugate_missing":
            s = sign
        steps = [Step("Multiply by the conjugate; the denominator becomes", f"{b}^2 {'+' if err == 'sum_of_squares' else '-'} {c * c * d} = {den}")]
        final = text(a * b, s * a * c, den)
        if err == "root_left":
            final = f"{2 * a}/({2 * b} {'+' if sign > 0 else '-'} {2 * c}*sqrt({d}))"
        elif err == "final_transcription":
            final = text(a * b, -s * a * c, den)
        elif not err:
            assert abs(float(sp.sympify(final)) - exact) < 1e-9
        return Solution(steps, final, final)

    names = [("sum_of_squares", 3), ("conjugate_missing", 3), ("root_left", 3), ("final_transcription", 2)]
    return _instance("rationalize", (a, b, c, d, sign), question, latex, build, names, level="Algebra II")


_WORDS = ["BANANA", "LEVEL", "BOOKS", "APPLE", "PEPPER", "LETTER", "SCHOOL", "COFFEE", "TOMATO", "GARDEN", "PENCIL", "SUMMER", "BUBBLE", "KITTEN",
          "MATH", "ORANGE", "PUPPY", "RABBIT", "SILLY", "TEETH", "WINDOW", "YELLOW", "PAPER", "MIRROR", "CHESS", "DADDY", "GREEN", "HAPPY", "NOON",
          "ROBOT", "SUGAR", "TIGER", "MUMMY", "KAYAK", "RADAR", "CIVIC", "ERROR", "PIZZA", "LLAMA", "GEESE"]


def k_letters(rng: random.Random) -> Instance | None:
    word = rng.choice(_WORDS)
    k = rng.randint(2, min(5, len(word) - 1))
    value = len(set(permutations(word, k)))
    question = rng.choice([
        f"How many {k}-letter codes can be made from the letters of {word}?",
        f"How many different {k}-letter arrangements can be formed using the letters of the word {word}?",
        f"How many distinct {k}-letter words can be formed from the letters in {word}?",
    ])
    n = len(word)

    def build(err: str | None) -> Solution | None:
        v = {"repeats_ignored": math.perm(n, k), "all_letters": math.factorial(n) // math.prod(math.factorial(c) for c in Counter(word).values()),
             "distinct_only": math.perm(len(set(word)), k)}.get(err, value)
        steps = []
        if err == "repeats_ignored" or (err is None and value == math.perm(n, k)):
            steps = [Step("Fill the places one by one", " * ".join(str(n - i) for i in range(k)) + f" = {v}")]
        else:
            steps = [Step("Count the cases by how many letters repeat, and add them", str(v))]
        if err == "final_transcription":
            v = _bump(value, rng)
        if err and (v == value or v <= 0):
            return None
        return _sol(steps, v, rng, "number")

    names = [("repeats_ignored", 3), ("all_letters", 3), ("distinct_only", 3), ("final_transcription", 2)]
    return _instance("k_letters", (word, k), question, question, build, names, level="Algebra II")


FAMILIES = {"range_sum": range_sum, "sequence": sequence, "base": base, "quadrant": quadrant, "factor": factor, "rationalize": rationalize,
            "k_letters": k_letters}


def generate(seed: int = 2033, n_dev: int = 40, n_test: int = 60) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    seen: set = set()
    splits: dict[str, list[dict]] = {"school_dev": [], "school_test": []}
    for family, make in FAMILIES.items():
        made = attempts = 0
        while made < n_dev + n_test and attempts < 60 * (n_dev + n_test):
            attempts += 1
            inst = make(rng)
            if inst is None or (family, inst.key) in seen:
                continue
            seen.add((family, inst.key))
            split = "school_dev" if made < n_dev else "school_test"
            splits[split].extend(_examples(inst, rng, f"{family}-{made:04d}"))
            made += 1
    for split, rows in splits.items():
        for i, row in enumerate(rows):
            row["id"], row["split"] = f"{split}-{i:05d}", split
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=2033)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    splits = generate(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["id", "split", "problem_id", "family", "style", "student_level", "question", "model_answer", "label_hallucinated", "error_type",
              "severity", "variant"]
    manifest: dict = {"seed": args.seed, "splits": {}}
    for split, rows in splits.items():
        path = args.out / f"{split}.jsonl"
        path.write_text("".join(json.dumps({k: r[k] for k in fields}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        manifest["splits"][split] = {
            "n": len(rows), "sha256_16": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
            "label_counts": dict(Counter(r["label_hallucinated"] for r in rows)),
            "families": dict(Counter(r["family"] for r in rows)), "error_types": dict(Counter(r["error_type"] for r in rows)),
        }
        print(f"{split:12s} n={len(rows):4d} labels={manifest['splits'][split]['label_counts']}")
    manifest["question_overlap"] = len({r["question"] for r in splits["school_dev"]} & {r["question"] for r in splits["school_test"]})
    print("question overlap dev/test:", manifest["question_overlap"])
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

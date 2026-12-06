"""Safe, general-purpose symbolic math layer used by every verifier.

- ``normalize``: Unicode / LaTeX / Markdown to a plain ASCII math dialect
- ``parser``: whitelist-validated, size-bounded parsing into SymPy (never evaluates code)
- ``equivalence``: robust expression and solution-set comparison
- ``extract``: step segmentation and final-answer extraction from free-form answers
"""

from backend.app.symbolic.parser import MathParseError, parse_math, parse_relation

__all__ = ["MathParseError", "parse_math", "parse_relation"]

"""
Confusion-aware spelling correction.

The model's error profile is not random: the measured confusions cluster on
geometrically similar letter pairs such as A/T, K/V, V/W, Y/I (see README >
Error analysis). So instead of plain Levenshtein we use a weighted distance
that lowers the cost of a substitution between those pairs.

Result: "HELLT" -> "HELLO" is corrected (T/O are not close, but it is a single
character), "KAT" -> "CAT" is preferred (C/K confusion is cheap), but a
meaningless string is not forced onto a random dictionary word - if no
candidate clears the budget, the word is left alone.
"""

from pathlib import Path

# Confusions measured on the validation set + close pairs from the same hand family.
# Value = substitution cost (1.0 = an ordinary letter swap).
CONFUSABLE = {
    frozenset("AT"): 0.35,   # measured: 2/5
    frozenset("KV"): 0.35,   # measured: 2/6
    frozenset("VW"): 0.35,   # measured: 2/5
    frozenset("YI"): 0.35,   # measured: 2/8
    frozenset("CO"): 0.40,   # measured: both directions
    frozenset("HG"): 0.45,   # measured: 1/9
    frozenset("RD"): 0.45,   # measured: 1/7
    frozenset("BF"): 0.45,   # measured: 1/9
    frozenset("ID"): 0.50,   # measured: 1/2
    frozenset("AS"): 0.40,   # same closed-fist family
    frozenset("ST"): 0.40,   # same closed-fist family
    frozenset("MN"): 0.40,   # same closed-fist family
    frozenset("UV"): 0.50,   # two fingers, together/apart
    frozenset("CK"): 0.60,   # phonetic similarity (KAT -> CAT)
}

DEFAULT_WORDS = Path(__file__).resolve().parent / "resources" / "words_en.txt"


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return CONFUSABLE.get(frozenset((a, b)), 1.0)


def _distance(a: str, b: str, cutoff: float) -> float:
    """Weighted Levenshtein. Exits early once cutoff is exceeded (keeps the dictionary scan fast)."""
    prev = [float(i) for i in range(len(b) + 1)]
    for i, ca in enumerate(a, start=1):
        cur = [float(i)]
        for j, cb in enumerate(b, start=1):
            cur.append(min(
                prev[j] + 1.0,                    # deletion
                cur[j - 1] + 1.0,                 # insertion
                prev[j - 1] + _sub_cost(ca, cb),  # substitution
            ))
        if min(cur) > cutoff:
            return float("inf")
        prev = cur
    return prev[-1]


class Autocorrect:
    """Dictionary bucketed by length + nearest word under the weighted distance."""

    def __init__(self, path: Path = DEFAULT_WORDS, max_cost_ratio: float = 0.34):
        self.max_cost_ratio = max_cost_ratio
        self.by_length: dict[int, list[str]] = {}
        self.words: set[str] = set()

        if not path.exists():
            return
        for token in path.read_text(encoding="utf-8").split():
            word = token.strip().upper()
            if word.isalpha() and len(word) > 1:
                self.words.add(word)
                self.by_length.setdefault(len(word), []).append(word)

    def __len__(self) -> int:
        return len(self.words)

    def correct(self, word: str) -> str | None:
        """
        Returns the corrected word; None if no change is needed or no candidate
        is close enough.
        """
        word = word.upper()
        if len(word) < 2 or not self.words or word in self.words:
            return None

        # +-1 in length so that a single insertion/deletion is allowed
        candidates = []
        for length in (len(word) - 1, len(word), len(word) + 1):
            candidates.extend(self.by_length.get(length, ()))
        if not candidates:
            return None

        # Allow more errors in a longer word, but not enough to invent the whole thing
        budget = max(1.0, len(word) * self.max_cost_ratio)

        best, best_cost = None, float("inf")
        for cand in candidates:
            cost = _distance(word, cand, budget)
            if cost < best_cost:
                best, best_cost = cand, cost
                if cost == 0.0:
                    break

        if best is None or best_cost > budget:
            return None
        return best if best != word else None

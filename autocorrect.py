"""
Karisma-farkindali kelime duzeltmesi.

Modelin hata profili rastgele degil: olculen karismalar A/T, K/V, V/W, Y/I gibi
geometrik olarak benzeyen harf ciftlerinde yogunlasiyor (bkz. README > Error
analysis). Bu yuzden duz Levenshtein yerine, bu ciftler arasindaki degisimin
maliyetini dusuren agirlikli bir mesafe kullaniyoruz.

Sonuc: "HELLT" -> "HELLO" duzeltilir (T/O yakin degil ama tek karakter),
"KAT" -> "CAT" tercih edilir (C/K karismasi ucuz), ama anlamsiz bir dizi
sozlukteki rastgele bir kelimeye zorlanmaz - esigi asan aday yoksa dokunulmaz.
"""

from pathlib import Path

# Dogrulama setinde olculen karismalar + ayni el ailesinden gelen yakin ciftler.
# Deger = ikame maliyeti (1.0 = normal harf degisimi).
CONFUSABLE = {
    frozenset("AT"): 0.35,   # olculen: 2/5
    frozenset("KV"): 0.35,   # olculen: 2/6
    frozenset("VW"): 0.35,   # olculen: 2/5
    frozenset("YI"): 0.35,   # olculen: 2/8
    frozenset("CO"): 0.40,   # olculen: karsilikli
    frozenset("HG"): 0.45,   # olculen: 1/9
    frozenset("RD"): 0.45,   # olculen: 1/7
    frozenset("BF"): 0.45,   # olculen: 1/9
    frozenset("ID"): 0.50,   # olculen: 1/2
    frozenset("AS"): 0.40,   # ayni yumruk ailesi
    frozenset("ST"): 0.40,   # ayni yumruk ailesi
    frozenset("MN"): 0.40,   # ayni yumruk ailesi
    frozenset("UV"): 0.50,   # iki parmak, acik/kapali
    frozenset("CK"): 0.60,   # sesletim benzerligi (KAT -> CAT)
}

DEFAULT_WORDS = Path(__file__).resolve().parent / "resources" / "words_en.txt"


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return CONFUSABLE.get(frozenset((a, b)), 1.0)


def _distance(a: str, b: str, cutoff: float) -> float:
    """Agirlikli Levenshtein. cutoff asilirsa erken cikar (sozluk taramasi hizli kalsin)."""
    prev = [float(i) for i in range(len(b) + 1)]
    for i, ca in enumerate(a, start=1):
        cur = [float(i)]
        for j, cb in enumerate(b, start=1):
            cur.append(min(
                prev[j] + 1.0,                    # silme
                cur[j - 1] + 1.0,                 # ekleme
                prev[j - 1] + _sub_cost(ca, cb),  # ikame
            ))
        if min(cur) > cutoff:
            return float("inf")
        prev = cur
    return prev[-1]


class Autocorrect:
    """Uzunluga gore gruplanmis sozluk + agirlikli mesafeyle en yakin kelime."""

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
        Duzeltilmis kelimeyi dondurur; degisiklik gerekmiyorsa veya yeterince
        yakin aday yoksa None doner.
        """
        word = word.upper()
        if len(word) < 2 or not self.words or word in self.words:
            return None

        # Tek karakterlik ekleme/silmeye izin vermek icin +-1 uzunluk
        candidates = []
        for length in (len(word) - 1, len(word), len(word) + 1):
            candidates.extend(self.by_length.get(length, ()))
        if not candidates:
            return None

        # Uzun kelimede daha fazla hataya izin ver, ama tamamini uydurmaya degil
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

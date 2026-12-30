"""
Probe quality metrics: chrF and digit preservation.

chrF is re-implemented in stdlib on purpose: it pins the pack-acceptance
score to a fully specified, dependency-free formula. The implementation is
behavior-identical to sacreBLEU's default CHRF (char_order=6, word_order=0,
beta=2, no lowercasing, whitespace stripped before n-gram extraction,
effective-order smoothing), regression-tested against sacreBLEU reference
values in tests/test_probe_metrics.py — do not change the formula without
re-deriving those vectors.

Corpus chrF micro-averages: per-order match statistics sum over the corpus
and the f-score is computed once, matching sacreBLEU's corpus_chrf.
"""

import re

from collections import Counter
from typing import Dict, Iterable, List, Tuple

_CHAR_ORDER = 6
_BETA = 2

# Maximal ASCII digit runs, e.g. "18:45" -> ["18", "45"], "+44 7788-123456"
# -> ["44", "7788", "123456"].
_DIGIT_RUN = re.compile(r"\d+")

# Eastern Arabic-Indic (U+0660-U+0669) and Extended Arabic-Indic / Persian
# (U+06F0-U+06F9) digits carry the same values as ASCII digits; fa outputs
# legitimately keep the Persian script ("قیمت ۴۵۰۰ ریال"), so source and
# output compare values after transliteration (NEU-135).
_EASTERN_DIGITS = str.maketrans(
    {
        **{chr(0x0660 + d): str(d) for d in range(10)},
        **{chr(0x06F0 + d): str(d) for d in range(10)},
    }
)


def _normalize_digit_surface(text: str) -> str:
    """Transliterates Eastern Arabic/Persian digits to ASCII digits."""
    return text.translate(_EASTERN_DIGITS)


# --- Number-surface normalization --------------------------------------------
# Digit preservation in the NEU-30 sense is about *values*, not orthography:
# models legitimately localize "9" as "nine" (ja->en), "6:30" as "6時30分"
# (en->ja) or "12" as Persian "۱۲" (en->fa). The check therefore compares
# values after normalizing the output surface back to ASCII digit runs.
# Coverage: Eastern Arabic/Persian digit scripts, English + Catalan + Spanish
# + French cardinal number words, English ordinal words and month names,
# Japanese + Korean clock forms, and the Arabic, Finnish, Indonesian, Persian,
# German and Italian surfaces the traveler-v1 references use (REF-16). Extend
# the maps when a probed pair is seen to spell numbers in another language; do
# not accept lost/corrupted values by weakening the rule.

_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
}

_ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "twentieth": 20,
    "thirtieth": 30,
}

_MONTH_WORDS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

# Catalan, Spanish and French cardinals (NEU-135: en-ca / en-es / en-fr pairs
# legitimately spell number values in the target language). Cross-language
# homographs keep one entry only when all readings share the same value
# ("six" en/fr = 6, "onze" ca/fr = 11); no token maps to two values.
# English-looking tokens ("once" = 11 es, "set" = 7 ca) follow the existing
# "may" precedent: a false pass still requires the source to carry that value.
_NUMBER_WORDS_CA = {
    "zero": 0,
    "una": 1,
    "dos": 2,
    "tres": 3,
    "quatre": 4,
    "cinc": 5,
    "sis": 6,
    "set": 7,
    "vuit": 8,
    "nou": 9,
    "deu": 10,
    "onze": 11,
    "dotze": 12,
    "tretze": 13,
    "catorze": 14,
    "quinze": 15,
    "setze": 16,
    "disset": 17,
    "divuit": 18,
    "dinou": 19,
    "vint": 20,
    "trenta": 30,
    "quaranta": 40,
    "cinquanta": 50,
    "seixanta": 60,
    "setanta": 70,
    "vuitanta": 80,
    "noranta": 90,
    "cent": 100,
}

_NUMBER_WORDS_ES = {
    "cero": 0,
    "un": 1,
    "uno": 1,
    "dos": 2,
    "tres": 3,
    "cuatro": 4,
    "cinco": 5,
    "seis": 6,
    "siete": 7,
    "ocho": 8,
    "nueve": 9,
    "diez": 10,
    "once": 11,
    "doce": 12,
    "trece": 13,
    "catorce": 14,
    "quince": 15,
    "dieciséis": 16,
    "diecisiete": 17,
    "dieciocho": 18,
    "diecinueve": 19,
    "veinte": 20,
    "treinta": 30,
    "cuarenta": 40,
    "cincuenta": 50,
    "sesenta": 60,
    "setenta": 70,
    "ochenta": 80,
    "noventa": 90,
    "cien": 100,
    "ciento": 100,
}

_NUMBER_WORDS_FR = {
    "zéro": 0,
    "une": 1,
    "deux": 2,
    "trois": 3,
    "cinq": 5,
    "sept": 7,
    "huit": 8,
    "neuf": 9,
    "dix": 10,
    "douze": 12,
    "treize": 13,
    "quatorze": 14,
    "seize": 16,
    "vingt": 20,
    "trente": 30,
    "quarante": 40,
    "cinquante": 50,
    "soixante": 60,
}

# Arabic, Finnish, Indonesian, Persian, German and Italian surfaces from the
# traveler-v1 references (REF-16 corpus self-consistency). The Arabic duals
# "طفلان" / "طفلين" and the "for two people" surface "لشخصين" are exactly two,
# "واحد" is one, Finnish "kahdelle" is two, the Indonesian "ber-" numerals are
# four/five, the Persian ordinals are three/nine, and the German/Italian number
# words are the ones the marker-clock negatives below need. No token maps to two
# values. "nove" is also Croatian/Slovenian for "new" under the existing "may"
# precedent: a false pass still requires the source to carry that value.
_NUMBER_WORDS_AR = {
    "واحد": 1,
    "طفلان": 2,
    "طفلين": 2,
    "لشخصين": 2,
}

_NUMBER_WORDS_FA = {
    "سوم": 3,
    "نهم": 9,
}

_NUMBER_WORDS_FI = {
    "kahdelle": 2,
}

_NUMBER_WORDS_ID = {
    "berempat": 4,
    "berlima": 5,
}

_NUMBER_WORDS_DE = {
    "drei": 3,
    "neun": 9,
}

_NUMBER_WORDS_IT = {
    "nove": 9,
}

_WORD_TO_NUMBER: Dict[str, int] = {
    **_NUMBER_WORDS,
    **_ORDINAL_WORDS,
    **_MONTH_WORDS,
    **_NUMBER_WORDS_CA,
    **_NUMBER_WORDS_ES,
    **_NUMBER_WORDS_FR,
    **_NUMBER_WORDS_AR,
    **_NUMBER_WORDS_FA,
    **_NUMBER_WORDS_FI,
    **_NUMBER_WORDS_ID,
    **_NUMBER_WORDS_DE,
    **_NUMBER_WORDS_IT,
}

# Clock-like value carriers, compared as (hour % 12, minute) values rather
# than digit runs. Covers "18:45" / "6:45 pm", Japanese "18時45分" / "10時"
# and Korean "23시 30분" / "10시" (minutes omitted = :00; the negative
# lookaheads keep duration "9時間" / "9시간" out), bare meridiem forms "8pm",
# and English word-clock forms (NEU-145: ko "저녁 8시" -> "eight in the
# evening" legitimately lexicalizes the clock, but no extractor recognized
# the surface and the clock path had already consumed "8시"). Word-hours are
# one..twelve / digits 1-12 and only in the explicit clock contexts
# "N o'clock" / "N in the (morning|afternoon|evening)" — bare cardinals stay
# in the plain-run path, so counts ("two reservations") never enter clock
# matching. This first path's 12-hour normalization deliberately treats
# meridiem as locale style ("las 8 de la tarde" ≡ "8 pm" ≡ "20時" ≡ "오후
# 8시"): v1 guards value corruption (dropped/doubled/changed numbers), not
# am/pm choice. The reservation fallback below instead compares canonical
# 24-hour values. The marker clocks added for the REF-16 corpus are also
# 24-hour exact, not mod-12, and pair only against an explicit meridiem.
_CLOCK_COLON = re.compile(r"(\d{1,2})\s*[:：]\s*(\d{2})\s*(?:am|pm|a\.m\.|p\.m\.)?\b")
_CLOCK_JA = re.compile(r"(\d{1,2})\s*時(?!\s*間)(?:\s*(\d{1,2})\s*分)?")
_CLOCK_KO = re.compile(r"(\d{1,2})\s*시(?!\s*간)(?:\s*(\d{1,2})\s*분)?")
_CLOCK_MERIDIEM = re.compile(r"(?<![:：\d])(\d{1,2})\s*(?:am|pm|a\.m\.|p\.m\.)\b")
_CLOCK_EN_WORD = re.compile(
    r"\b([1-9]|1[0-2]|one|two|three|four|five|six|seven|eight|nine|ten"
    r"|eleven|twelve)\s+(o['’]clock|in\sthe\s(?:morning|afternoon|evening))\b",
    re.IGNORECASE,
)

# REF-16: localized references write a whole hour in a bare 24-hour surface
# ("klokken 20", "um 20 Uhr", "ob 20.00") that the mod-12 extractors above do
# not recognize. A marker carries its raw 24-hour value (hour 0-23, minute 0;
# dot minutes only behind a prefix marker) and stays out of the (hour % 12,
# minute) space. One alternation covers every ticket surface, so a written hour
# yields exactly one marker ("ob 20h" is not also read as "20 h"). The guards
# keep a marker off the digits of a colon clock, including spaces around the
# colon ("ob 18:45", "ob 18 : 45", "10 : 00 Uhr") and off the fractional part
# of a price ("20.15 Uhr"); the "h" form never fires when more digits follow
# ("18 h 45").
_MARKER_CLOCK = re.compile(
    r"(?:"
    r"\b(?:klokken|klockan|kello|kell|alle|ob)\s+"
    r"((?:[01]?\d|2[0-3]))(?!\s*[:：]|\d)(?:\.(\d{2}))?"
    r"|"
    r"(?<![\d.,:：])((?:[01]?\d|2[0-3]))\s*(?:Uhr|часа|sati)\b"
    r"|"
    r"(?<![\d.,:：])((?:[01]?\d|2[0-3]))\s*h\b(?!\s*\d)"
    r")",
    re.IGNORECASE,
)
# REF-17/WRK-18: French writes an hour-and-minute 24-hour clock as "H h MM"
# ("23 h 30", "23h30", no-break-spaced variants). No other extractor above
# recognizes that surface, so it enters the plain-run path and cannot be
# compared as a clock. The hour stays 0-23 and the minutes are two digits; the
# guards keep it off the tail of a longer number and off a following decimal
# fraction. \s covers the no-break and narrow no-break spaces French
# typography uses. The spaced-colon guard is deliberately not applied: the
# colon in "Départ : 23 h 30" belongs to the sentence, not the clock. A clock
# that carries its own 12-hour qualifier ("11 h 30 du soir", "3 h 15 de
# l'après-midi", "2 h 15 p.m.", Portuguese "8h00 da noite") is not this
# 24-hour surface: leave it to the plain-run path, which already preserves its
# digits (WRK-18 F2).
_FRENCH_CLOCK = re.compile(
    r"(?<![\d.,:：])([01]?\d|2[0-3])\s*h\s*([0-5]\d)(?!\d|[.,]\d)"
    r"(?!\s*(?:"
    r"du\s+soir|du\s+matin|de\s+l['’]après-midi|"
    r"da\s+noite|da\s+tarde|da\s+manhã|"
    r"de\s+la\s+tarde|de\s+la\s+noche|de\s+la\s+mañana|"
    r"de\s+la\s+tarda|del\s+matí|del\s+vespre|"
    r"am|pm|a\.m\.|p\.m\."
    r")(?!\w))",
    re.IGNORECASE,
)
_SPACED_COLON_LEFT = re.compile(r"[:：]\s*$")
# Explicit-meridiem clocks, the only surfaces a marker may pair with. They
# convert to canonical 24 hours (12 am = 0, 12 pm = 12); the trailing lookahead
# is (?!\w) rather than \b so a dotted "p.m." before a space still matches.
_MERIDIEM_COLON = re.compile(
    r"(?<![\d:：])((?:1[0-2]|[1-9]))\s*[:：]\s*(\d{2})\s*"
    r"((?:am|pm|a\.m\.|p\.m\.))(?!\w)",
    re.IGNORECASE,
)
_MERIDIEM_BARE = re.compile(
    r"(?<![\d:：])((?:1[0-2]|[1-9]))\s*((?:am|pm|a\.m\.|p\.m\.))(?!\w)",
    re.IGNORECASE,
)
_MERIDIEM_WORD = re.compile(
    r"\b([1-9]|1[0-2]|one|two|three|four|five|six|seven|eight|nine|ten"
    r"|eleven|twelve)\s+in\s+the\s+(morning|afternoon|evening)\b",
    re.IGNORECASE,
)
# A bare hour that is really the minutes of a neighbouring clock ("8: 10 pm",
# "8:10 in the evening", "8.10 pm") must not also be read as a clock of its
# own. Reuse the spaced-colon guard and add dot/comma minute separators; the
# colon clock itself is matched unguarded, so this only removes a second read.
_MINUTES_LEFT = re.compile(r"(?:[:：]\s*|\d[.,])$")

# REF-16 ja/ko per-unit idiom: "1人あたり" / "1인당" lexicalizes to "per
# person", which drops the literal 1. The release is paired one-for-one and
# never maps the bare English "per"/"person" tokens (they mean "for" in some
# Romance outputs). A digit that is the tail of a longer run ("11人あたり") is
# not the idiom.
_PER_PERSON_SOURCE = re.compile(r"(?<!\d)(?<!\d[.,])1(?:人あたり|인당)")
_PER_PERSON_OUTPUT = re.compile(r"\bper\s+person\b", re.IGNORECASE)

# WRK-18 weekly sweep 50743907229: nine time-04 pairs fail only because the
# same whole hour is written 12h with explicit PM on one side and a localized
# 24h form on the other, which the clock extractors above do not recognize.
# This is a conservative positive grammar, not an exclusion list: the whole
# sentence must match one supported surface, so extra clocks, ranges,
# quantities or any other digit content get no new pass.
_RESERVATION_12H = re.compile(
    r"I have a reservation at (1[0-2]|[1-9])(?: ?pm| p\.m\.) for (\d+) people\.?"
)
_RESERVATION_24H = (
    re.compile(r"Tinc una reserva a les (\d{1,2})h per a (\d+) persones\.?"),
    re.compile(r"Ich habe eine Reservierung um (\d{1,2}) Uhr für (\d+) Personen\.?"),
    re.compile(r"Minulla on varaus klo (\d{1,2}) (\d+) hengelle\.?"),
    re.compile(r"J'ai une réservation à (\d{1,2}) ?h pour (\d+) personnes\.?"),
    re.compile(r"Imam rezervaciju u (\d{1,2}) sati za (\d+) osobe\.?"),
    re.compile(r"Ho una prenotazione alle (\d{1,2}) per (\d+) persone\.?"),
    re.compile(r"Tenho uma reserva às (\d{1,2})h para (\d+) pessoas\.?"),
    re.compile(r"Imam rezervacijo ob (\d{1,2})\. uri za (\d+) osebi\.?"),
)


def _same_reservation(twelve_hour: str, twenty_four_hour: str) -> bool:
    """
    Checks an explicit-PM whole-hour reservation against a localized 24h one.

    Args:
        twelve_hour (str): candidate sentence with an explicit-PM 12h clock
            and a literal party size.
        twenty_four_hour (str): candidate sentence with a supported 24h clock
            and a literal party size.

    Returns:
        bool: True when both are supported reservation sentences with equal
        canonical clock hours and equal literal party sizes.
    """
    twelve = _RESERVATION_12H.fullmatch(twelve_hour)
    if twelve is None:
        return False
    for pattern in _RESERVATION_24H:
        twenty_four = pattern.fullmatch(twenty_four_hour)
        if twenty_four is None:
            continue
        hour = int(twelve.group(1))
        # 12 pm is noon; every other explicit-PM hour is the evening value.
        canonical_hour = 12 if hour == 12 else hour + 12
        same_hour = canonical_hour == int(twenty_four.group(1))
        same_party = twelve.group(2) == twenty_four.group(2)
        return same_hour and same_party
    return False


def _normalize_number_surface(text: str, skip: Iterable[str] = ()) -> str:
    """Replaces known number words (token-bounded) by their digit values.

    Args:
        text (str): text whose number words should become digits.
        skip (Iterable[str]): lowered tokens to leave untouched, e.g. the
            French articles "un"/"une" that are not counts.

    Returns:
        str: text with each recognizable number word replaced by its value.
    """
    skipped = set(skip)
    # Hyphenated compounds split first: "fifteen-minute" carries 15.
    tokens = text.replace("-", " ").split(" ")
    normalized = [
        str(_WORD_TO_NUMBER[token.lower().strip(",.;:!?؟،")])
        if token.lower().strip(",.;:!?؟،") in _WORD_TO_NUMBER
        and token.lower().strip(",.;:!?؟،") not in skipped
        else token
        for token in tokens
    ]
    return " ".join(normalized)


def _clock_values(text: str) -> List[Tuple[re.Match[str], Tuple[int, int]]]:
    """
    Extracts clock values as 12h-normalized (hour, minute) tuples plus their
    matches (so a caller can remove the exact span before the plain digit-run
    comparison).
    """
    values: List[Tuple[re.Match[str], Tuple[int, int]]] = []
    for match in _CLOCK_COLON.finditer(text):
        values.append((match, (int(match.group(1)) % 12, int(match.group(2)))))
    for match in _CLOCK_JA.finditer(text):
        values.append((match, (int(match.group(1)) % 12, int(match.group(2) or 0))))
    for match in _CLOCK_KO.finditer(text):
        values.append((match, (int(match.group(1)) % 12, int(match.group(2) or 0))))
    for match in _CLOCK_MERIDIEM.finditer(text):
        values.append((match, (int(match.group(1)) % 12, 0)))
    for match in _CLOCK_EN_WORD.finditer(text):
        token = match.group(1)
        hour = int(token) if token.isdigit() else _NUMBER_WORDS[token.lower()]
        values.append((match, (hour % 12, 0)))
    return values


def _without_spans(text: str, spans: List[str]) -> str:
    for span in spans:
        text = text.replace(span, " ", 1)
    return text


def _without_positions(text: str, spans: List[Tuple[int, int]]) -> str:
    """Blanks the exact matched ranges, so a paired clock cannot cut another.

    Each range is replaced by the same number of spaces, so overlapping spans
    stay valid: a shorter replacement would shift later offsets and could
    delete a neighbouring number.
    """
    for start, end in sorted(spans, reverse=True):
        text = text[:start] + " " * (end - start) + text[end:]
    return text


def _without_matches(text: str, matches: List[re.Match[str]]) -> str:
    """Blanks each matched range, so a paired clock cannot cut another number."""
    return _without_positions(text, [(match.start(), match.end()) for match in matches])


def digit_runs(text: str) -> List[str]:
    """
    Extracts maximal ASCII digit runs from text in reading order.

    Args:
        text (str): arbitrary input or output text.

    Returns:
        List[str]: every maximal run of digits, e.g. "18:45" -> ["18", "45"].
    """
    return _DIGIT_RUN.findall(text)


def _match_clock_values(
    left_clocks: List[Tuple[re.Match[str], Tuple[int, int]]],
    right_clocks: List[Tuple[re.Match[str], Tuple[int, int]]],
) -> Tuple[List[re.Match[str]], List[re.Match[str]]]:
    """
    Pairs equal 12h-normalized clock values one-for-one.

    Args:
        left_clocks (List[Tuple[re.Match[str], Tuple[int, int]]]): left-side
            clock matches and values.
        right_clocks (List[Tuple[re.Match[str], Tuple[int, int]]]): right-side
            clock matches and values.

    Returns:
        Tuple[List[re.Match[str]], List[re.Match[str]]]: the matched left and
        right matches, so the caller can drop them before the plain digit-run
        comparison. Unmatched matches are left in place.
    """
    unmatched_left = Counter(value for _, value in left_clocks)
    right_matches: List[re.Match[str]] = []
    for match, value in right_clocks:
        if unmatched_left.get(value, 0) > 0:
            unmatched_left[value] -= 1
            right_matches.append(match)

    matched_left = Counter(value for _, value in left_clocks) - unmatched_left
    left_matches: List[re.Match[str]] = []
    for match, value in left_clocks:
        if matched_left.get(value, 0) > 0:
            matched_left[value] -= 1
            left_matches.append(match)
    return left_matches, right_matches


def _release_per_person(source: str, output: str) -> Tuple[str, str]:
    """
    Releases paired ja/ko per-unit idioms against English "per person".

    Args:
        source (str): digit-normalized source.
        output (str): digit-normalized output.

    Returns:
        Tuple[str, str]: the source with the paired idioms removed and the
        output with the paired phrases removed. At most one idiom is released
        per phrase, and the rest keep their literal 1 in the run comparison.
    """
    idioms = len(_PER_PERSON_SOURCE.findall(source))
    phrases = len(_PER_PERSON_OUTPUT.findall(output))
    pairs = min(idioms, phrases)
    if pairs == 0:
        return source, output
    return (
        _PER_PERSON_SOURCE.sub(" ", source, count=pairs),
        _PER_PERSON_OUTPUT.sub(" ", output, count=pairs),
    )


def _marker_clocks(text: str) -> List[Tuple[int, int, Tuple[int, int]]]:
    """
    Extracts bare 24-hour marker clocks as (start, end, (hour 0-23, minute)).

    Args:
        text (str): text to scan.

    Returns:
        List[Tuple[int, int, Tuple[int, int]]]: matched spans and canonical
        24-hour values, in reading order.
    """
    values: List[Tuple[int, int, Tuple[int, int]]] = []
    for match in _MARKER_CLOCK.finditer(text):
        if match.group(1) is not None:
            hour_start = match.start(1)
            value = (int(match.group(1)), int(match.group(2) or 0))
        elif match.group(3) is not None:
            hour_start = match.start(3)
            value = (int(match.group(3)), 0)
        else:
            hour_start = match.start(4)
            value = (int(match.group(4)), 0)
        # The fixed-width lookbehind cannot see a spaced colon ("10 : 00 Uhr"),
        # so reject an hour whose preceding text ends in a colon and spaces.
        if _SPACED_COLON_LEFT.search(text[:hour_start]):
            continue
        values.append((match.start(), match.end(), value))
    return values


def _meridiem_hour(hour: int, meridiem: str) -> int:
    """
    Converts a 12-hour hour plus am/pm marker to a canonical 24-hour hour.

    Args:
        hour (int): hour on the 12-hour clock (1-12).
        meridiem (str): am/pm marker, dotted or not, any case.

    Returns:
        int: hour on the 24-hour clock (12 am = 0, 12 pm = 12).
    """
    marker = meridiem.replace(".", "").lower()
    if marker == "am":
        return 0 if hour == 12 else hour
    return 12 if hour == 12 else hour + 12


def _meridiem_clocks(text: str) -> List[Tuple[int, int, Tuple[int, int]]]:
    """
    Extracts clocks that carry an explicit am/pm value as 24-hour (h, m) pairs.

    Args:
        text (str): text to scan.

    Returns:
        List[Tuple[int, int, Tuple[int, int]]]: matched spans and canonical
        24-hour values, including colon clocks, bare "N am/pm" forms and
        English "N in the morning|afternoon|evening" word clocks.
    """
    values: List[Tuple[int, int, Tuple[int, int]]] = []
    for match in _MERIDIEM_COLON.finditer(text):
        values.append(
            (
                match.start(),
                match.end(),
                (
                    _meridiem_hour(int(match.group(1)), match.group(3)),
                    int(match.group(2)),
                ),
            )
        )
    for match in _MERIDIEM_BARE.finditer(text):
        if _MINUTES_LEFT.search(text[: match.start(1)]):
            continue
        values.append(
            (
                match.start(),
                match.end(),
                (_meridiem_hour(int(match.group(1)), match.group(2)), 0),
            )
        )
    for match in _MERIDIEM_WORD.finditer(text):
        if _MINUTES_LEFT.search(text[: match.start(1)]):
            continue
        token = match.group(1)
        hour = int(token) if token.isdigit() else _NUMBER_WORDS[token.lower()]
        meridiem = "am" if match.group(2).lower() == "morning" else "pm"
        values.append(
            (
                match.start(),
                match.end(),
                (_meridiem_hour(hour, meridiem), 0),
            )
        )
    return values


def _french_clocks(text: str) -> List[Tuple[int, int, Tuple[int, int]]]:
    """
    Extracts French "H h MM" clocks as (start, end, (hour 0-23, minute)).

    Args:
        text (str): text to scan.

    Returns:
        List[Tuple[int, int, Tuple[int, int]]]: matched spans and canonical
        24-hour values, in reading order.
    """
    return [
        (match.start(), match.end(), (int(match.group(1)), int(match.group(2))))
        for match in _FRENCH_CLOCK.finditer(text)
    ]


def _french_clock_fallback(french_side: str, other_side: str) -> bool:
    """
    Pairs French "H h MM" clocks with explicit am/pm clocks by 24h value.

    Every French clock (there must be at least one) pairs one-for-one with an
    explicit-meridiem clock of the same canonical 24-hour hour and minute
    (12 am = 0, 12 pm = 12, no modulo-12); whole-hour markers may pair the same
    way, while an unpaired marker stays a number. Leftover clocks are then
    matched on the existing 12h-normalized path, and any am/pm clock still
    unanswered fails. The remaining numbers must survive on both sides, so a
    changed hour, minute or meridiem, a lost clock, a reused clock and a
    changed, lost or added number still fail. The fallback runs only after the
    ordinary rule has failed, so it can turn a failure into a pass but never
    the reverse (WRK-30 owner decision).

    Args:
        french_side (str): side that may carry French "H h MM" clocks.
        other_side (str): side that may carry explicit am/pm clocks.

    Returns:
        bool: True when every French clock pairs and the remaining numbers
        survive on both sides.
    """
    french_clocks = _french_clocks(french_side)
    if not french_clocks:
        return False
    meridiem_clocks = _meridiem_clocks(other_side)
    if not meridiem_clocks:
        return False

    used_meridiem = [False] * len(meridiem_clocks)
    paired_french: List[Tuple[int, int]] = []
    paired_markers: List[Tuple[int, int]] = []
    paired_other: List[Tuple[int, int]] = []
    for french_start, french_end, french_value in french_clocks:
        for index, (other_start, other_end, other_value) in enumerate(meridiem_clocks):
            if not used_meridiem[index] and other_value == french_value:
                used_meridiem[index] = True
                paired_french.append((french_start, french_end))
                paired_other.append((other_start, other_end))
                break
        else:
            return False

    french_without_clocks = _without_positions(
        french_side, [(start, end) for start, end, _ in french_clocks]
    )
    for marker_start, marker_end, marker_value in _marker_clocks(french_without_clocks):
        for index, (other_start, other_end, other_value) in enumerate(meridiem_clocks):
            if not used_meridiem[index] and other_value == marker_value:
                used_meridiem[index] = True
                paired_markers.append((marker_start, marker_end))
                paired_other.append((other_start, other_end))
                break

    french_rest = _without_positions(french_side, paired_french + paired_markers)
    other_rest = _without_positions(other_side, paired_other)
    remaining_french, remaining_other = _match_clock_values(
        _clock_values(french_rest), _clock_values(other_rest)
    )
    french_rest = _without_matches(french_rest, remaining_french)
    other_rest = _without_matches(other_rest, remaining_other)

    if _meridiem_clocks(other_rest):
        return False

    french_numbers = Counter(
        digit_runs(_normalize_number_surface(french_rest, skip=("un", "une")))
    )
    other_normalized = Counter(digit_runs(_normalize_number_surface(other_rest)))
    if any(
        count > other_normalized.get(run, 0) for run, count in french_numbers.items()
    ):
        return False
    other_literal = Counter(digit_runs(other_rest))
    if any(count > french_numbers.get(run, 0) for run, count in other_literal.items()):
        return False
    return True


def _marker_clock_orientation(marker_side: str, other_side: str) -> bool:
    """
    Tries one orientation of the marker-clock fallback.

    Args:
        marker_side (str): the side that may carry localized 24-hour markers.
        other_side (str): the side that may carry explicit-meridiem clocks.

    Returns:
        bool: True when at least one marker pairs an explicit-meridiem clock
        of the same canonical 24-hour value and the remaining digit-run
        multisets are equal.
    """
    # Only the marker side is number-word normalized; the other side keeps its
    # words, so a spelled-out count cannot satisfy a different literal count.
    marker_text = _normalize_number_surface(marker_side)

    marker_existing = _clock_values(marker_text)
    other_existing = _clock_values(other_side)
    other_consumed, marker_consumed = _match_clock_values(
        other_existing, marker_existing
    )
    marker_rest = _without_matches(marker_text, marker_consumed)
    other_rest = _without_matches(other_side, other_consumed)

    markers = _marker_clocks(marker_rest)
    if not markers:
        return False
    meridiem_clocks = _meridiem_clocks(other_rest)

    used = [False] * len(meridiem_clocks)
    paired_markers: List[Tuple[int, int]] = []
    paired_meridiems: List[Tuple[int, int]] = []
    for marker_start, marker_end, marker_value in markers:
        for index, (meridiem_start, meridiem_end, meridiem_value) in enumerate(
            meridiem_clocks
        ):
            if not used[index] and meridiem_value == marker_value:
                used[index] = True
                paired_markers.append((marker_start, marker_end))
                paired_meridiems.append((meridiem_start, meridiem_end))
                break
    if not paired_markers:
        return False

    marker_final = _without_positions(marker_rest, paired_markers)
    other_final = _without_positions(other_rest, paired_meridiems)
    return Counter(digit_runs(marker_final)) == Counter(digit_runs(other_final))


def _marker_clock_fallback(source: str, output: str) -> bool:
    """
    Retries the digit rule with 24-hour marker clocks paired to am/pm clocks.

    Args:
        source (str): digit-normalized source.
        output (str): digit-normalized output.

    Returns:
        bool: True when either orientation pairs at least one marker and leaves
        equal digit-run multisets.
    """
    released_source, released_output = _release_per_person(source, output)
    return _marker_clock_orientation(
        released_source, released_output
    ) or _marker_clock_orientation(released_output, released_source)


def digit_preservation(source: str, output: str) -> bool:
    """
    Value-level digit preservation (the NEU-30 harm class): every number the
    source carries must survive the translation with its value intact. The
    first path compares clock values as 12h-normalized H:MM pairs ("10:00"
    -> "10時" passes, "6:30" -> "6 pm" fails); a source clock whose value no
    output clock carries falls back to the plain-run comparison, so a
    target-side clock surface with no matching extractor ("9 in the morning"
    -> "las 9 de la mañana") passes while a value change ("9" -> "10") still
    fails. All other digit runs compare as multisets after digit-script and
    number-word normalization ("3枚" -> "three" passes, "قیمت ۴۵۰۰ ریال" ->
    "4500" passes, "3" -> "4" fails).

    A failed check gets one conservative second chance (WRK-18): when each
    side is, in its entirety, a supported reservation sentence — an
    explicit-PM whole-hour 12h clock on one side and a localized 24h clock
    (Catalan, German, Finnish, French, Croatian, Italian, Portuguese or
    Slovenian) on the other, each with its literal party size — the clock
    hours compare as canonical 24-hour values (12 stays 12, every other PM
    hour adds 12, no modulo-12) and the party sizes as literal digit strings.
    The fallback applies no number-word normalization and admits no extra
    content, so changed hours, AM/PM mismatches, missing or changed counts,
    minute forms, ranges and additional clocks still fail.

    Ja/ko per-unit idioms ("1人あたり" / "1인당") release their literal 1
    one-for-one against an English "per person" phrase, so the idiom passes
    while every other digit still compares.

    A second fallback (REF-16) pairs a bare localized 24-hour marker
    ("klokken 20", "um 20 Uhr", "ob 20.30") with an explicit-meridiem clock
    on the other side only when both convert to the same 24-hour value, after
    the existing mod-12 matching has run. It is 24-hour exact and meridiem
    bound, never pairs two markers, and requires the remaining digit-run
    multisets to be equal, so changed hours, minutes or meridiems, extra
    clocks and dotted prices still fail.

    A French "H h MM" hour-and-minute 24-hour clock ("23 h 30", in either
    orientation) likewise pairs an explicit-meridiem clock only when both give
    the same canonical 24-hour hour and minute (12 am = 0, 12 pm = 12, no
    modulo-12), each written clock pairing at most once. Every French clock
    needs its own distinct partner and every am/pm clock must be answered,
    while whole-hour markers may pair the same way and an unpaired marker
    stays a number. Any remaining numbers must survive on both sides, so
    changed hours, minutes or meridiems, a 12-hour clock without am/pm, ranges
    with a changed end, reused clocks and changed, lost or added numbers still
    fail. This fallback runs only after the ordinary rule failed, so it can
    add a pass but never remove one (WRK-30 owner decision), and a clock
    carrying its own 12-hour qualifier ("11 h 30 du soir", "2 h 15 p.m.",
    Portuguese "8h00 da noite") is not this surface, so the digits of those
    forms still compare as plain runs.

    Args:
        source (str): probe source sentence.
        output (str): engine output for that sentence.

    Returns:
        bool: True when every source number value appears in the output.
    """
    source = _normalize_digit_surface(source)
    output = _normalize_digit_surface(output)
    normalized_output = _normalize_number_surface(output)
    released_source, released_output = _release_per_person(source, normalized_output)
    source_clocks = _clock_values(released_source)
    output_clocks = _clock_values(released_output)

    # A source clock that finds an output clock of the same value is compared
    # 12h-normalized and both spans leave the plain-run comparison. A source
    # clock WITHOUT an output match is not consumed: its span falls back to
    # the plain-run comparison, where the value must survive as plain digit
    # runs (NEU-145 follow-up: targets may lexicalize the clock in a surface
    # no extractor covers, e.g. es "las 9 de la mañana" for en "9 in the
    # morning" — treating that as an unmatched clock regressed every en->*
    # direction, while a genuine 9 -> 10 corruption still mismatches the
    # runs). Only matched source spans are excluded, so corruption ("8시" ->
    # "at nine in the evening") still fails: the source digits have no run to
    # match. Output clocks that match no source clock keep their digits in
    # the run comparison (the source may express the same value as plain
    # text).
    consumed_source_spans, consumed_output_spans = _match_clock_values(
        source_clocks, output_clocks
    )

    source_rest = _without_spans(
        released_source, [match.group(0) for match in consumed_source_spans]
    )
    output_rest = _without_spans(
        released_output, [match.group(0) for match in consumed_output_spans]
    )

    output_runs = Counter(digit_runs(output_rest))
    for run in digit_runs(source_rest):
        if output_runs.get(run, 0) <= 0:
            return (
                _same_reservation(source, output)
                or _same_reservation(output, source)
                or _marker_clock_fallback(source, output)
                or _french_clock_fallback(source, output)
                or _french_clock_fallback(output, source)
            )
        output_runs[run] -= 1
    return True


def _char_ngram_stats(hypothesis: str, reference: str) -> List[Tuple[int, int, int]]:
    """
    Builds per-order character n-gram match statistics for a sentence pair,
    with whitespace stripped (sacreBLEU CHRF default). Orders where the
    reference has no n-gram are recorded as (0, 0, 0) so the effective-order
    smoothing below drops them, exactly like sacreBLEU.
    """
    hyp = "".join(hypothesis.split())
    ref = "".join(reference.split())

    stats: List[Tuple[int, int, int]] = []
    for order in range(1, _CHAR_ORDER + 1):
        hyp_ngrams: Counter[str] = Counter(
            hyp[i : i + order] for i in range(len(hyp) - order + 1)
        )
        ref_ngrams: Counter[str] = Counter(
            ref[i : i + order] for i in range(len(ref) - order + 1)
        )
        if not ref_ngrams:
            stats.append((0, 0, 0))
            continue
        match = 0
        for ngram, count in hyp_ngrams.items():
            if ngram in ref_ngrams:
                match += min(count, ref_ngrams[ngram])
        stats.append((sum(hyp_ngrams.values()), sum(ref_ngrams.values()), match))
    return stats


def _f_score(stats: Iterable[Tuple[int, int, int]]) -> float:
    """
    Computes the chrF f-score (beta=2, effective-order smoothing) from
    per-order (hypothesis, reference, match) counts; identical to
    sacreBLEU's CHRF._compute_f_score with eps_smoothing=False.
    """
    factor = _BETA**2
    avg_prec = 0.0
    avg_rec = 0.0
    effective_order = 0
    for n_hyp, n_ref, n_match in stats:
        if n_hyp == 0 or n_ref == 0:
            continue
        prec = n_match / n_hyp
        rec = n_match / n_ref
        avg_prec += prec
        avg_rec += rec
        effective_order += 1

    if effective_order == 0:
        return 0.0

    avg_prec /= effective_order
    avg_rec /= effective_order
    if avg_prec + avg_rec == 0.0:
        return 0.0
    score = (1 + factor) * avg_prec * avg_rec
    score /= (factor * avg_prec) + avg_rec
    return 100.0 * score


def sentence_chrf(hypothesis: str, reference: str) -> float:
    """
    Computes sentence-level chrF (0–100), sacreBLEU-default configuration.

    Args:
        hypothesis (str): the engine's output.
        reference (str): the human reference translation.

    Returns:
        float: chrF score in [0, 100].
    """
    return _f_score(_char_ngram_stats(hypothesis, reference))


def corpus_chrf(hypotheses: List[str], references: List[str]) -> float:
    """
    Computes corpus-level chrF: per-order statistics summed across the
    corpus, one f-score at the end (sacreBLEU corpus_chrf aggregation).

    Args:
        hypotheses (List[str]): engine outputs, aligned with references.
        references (List[str]): human references.

    Returns:
        float: chrF score in [0, 100].

    Raises:
        ValueError: on length mismatch or an empty corpus.
    """
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must be aligned one-to-one")
    if not hypotheses:
        raise ValueError("cannot score an empty corpus")

    totals: List[List[int]] = [[0, 0, 0] for _ in range(_CHAR_ORDER)]
    for hypothesis, reference in zip(hypotheses, references):
        for order, (n_hyp, n_ref, n_match) in enumerate(
            _char_ngram_stats(hypothesis, reference)
        ):
            totals[order][0] += n_hyp
            totals[order][1] += n_ref
            totals[order][2] += n_match

    return _f_score((n_hyp, n_ref, n_match) for n_hyp, n_ref, n_match in totals)

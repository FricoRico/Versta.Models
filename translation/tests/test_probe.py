"""
Pack acceptance harness tests (NEU-60). Everything here is hermetic: bundles
are built through the production versta.bundle path from fake direction
fixtures, and scorecard assembly runs on canned leanmt-probe JSON — the real
engine path is exercised by the pack-acceptance CI workflow.
"""

import json
import tarfile

from pathlib import Path

import pytest

from versta.bundle.__main__ import main as bundle_main
from versta.probe.corpus import CorpusError, load_corpus, validate_corpus
from versta.probe.install import install_bundle, sha256_of
from versta.probe.metrics import corpus_chrf, digit_preservation, sentence_chrf
from versta.probe.scorecard import (
    EXPECT_DIRECTION_FAIL,
    EXPECT_PASS,
    acceptance_of,
    build_scorecard,
    score_direction,
)

from conftest import write_direction_dir


def _bundle(tmp_path: Path, directions: list, bidirectional: bool = True) -> Path:
    input_dirs = [
        write_direction_dir(tmp_path / "downloads", direction)
        for direction in directions
    ]
    result = bundle_main(
        version="v2.0.0",
        input_dirs=input_dirs,
        output_dir=tmp_path / "bundles",
        bidirectional=bidirectional,
        keep_intermediates=False,
        keep_input=True,
    )
    return result["bundle"]


# ---------------------------------------------------------------------------
# chrF parity with sacreBLEU (values derived from sacrebleu 2.6.0 defaults:
# char_order=6, word_order=0, beta=2, no lowercase, whitespace stripped,
# effective-order smoothing. Regenerate deliberately if the formula changes.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hypothesis,reference,expected",
    [
        (
            "Das Museumsticket kostet 12 Euro.",
            "Das Museumsticket kostet 12 Euro.",
            100.0,
        ),
        ("hello world", "completely different text", 5.761305),
        ("", "", 0.0),
        ("", "Something here.", 0.0),
        (
            "私の電車は18時45分に7番線から出ます。",
            "私の電車は18時45分に7番線から出ます。",
            100.0,
        ),
        (
            "私の電車は19時15分に出ます。",
            "私の電車は18時45分に7番線から出ます。",
            34.03925,
        ),
    ],
)
def test_sentence_chrf_matches_sacrebleu(hypothesis, reference, expected):
    assert sentence_chrf(hypothesis, reference) == pytest.approx(expected, abs=1e-4)


def test_corpus_chrf_matches_sacrebleu_micro_average():
    hypotheses = [
        "Das Museumsticket kostet 12 Euro.",
        "My train leaves at 18:45 from platform 7.",
        "hello world",
        "",
    ]
    references = [
        "Das Museumsticket kostet 12 Euro.",
        "My train leaves at 18:45 from platform 7.",
        "completely different text",
        "",
    ]
    # sacrebleu 2.6.0 corpus_score for this set.
    assert corpus_chrf(hypotheses, references) == pytest.approx(77.869388, abs=1e-4)


def test_corpus_chrf_rejects_misaligned_input():
    with pytest.raises(ValueError):
        corpus_chrf(["a"], [])


# ---------------------------------------------------------------------------
# Digit preservation (value-level; NEU-30 harm class)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source,output,expected",
    [
        # verbatim digit copy
        (
            "The museum ticket costs 12 euros.",
            "Das Museumsticket kostet 12 Euro.",
            True,
        ),
        ("Room 214 is on the second floor.", "214号室は2階です。", True),
        # locale clock rendering
        (
            "My train leaves at 18:45 from platform 7.",
            "私の電車は18時45分に7番線から出ます。",
            True,
        ),
        (
            "Breakfast is served from 6:30 to 10:00.",
            "朝食は6時30分から10時まで提供されます。",
            True,
        ),
        (
            "私の電車は18時45分に7番線から出発します。",
            "My train leaves at 6:45 pm from platform 7.",
            True,
        ),
        # number words / ordinals / months in English output
        (
            "子供2人を含めて、全部で5人です。",
            "There are five of us, including two children.",
            True,
        ),
        (
            "私の部屋は2階の214号室です。",
            "My room is the 214th room on the second floor.",
            True,
        ),
        (
            "10月3日に着いて、10月9日に出ます。",
            "I arrive on October 3 and leave on October 9.",
            True,
        ),
        ("博物館から徒歩15分です。", "The museum is a fifteen-minute walk away.", True),
        # Eastern Arabic / Persian digit scripts (fa; NEU-135)
        (
            "بلیط موزه ۱۲ یورو است.",
            "The museum ticket costs 12 euros.",
            True,
        ),
        (
            "بلیط موزه ۱۲ یورو است.",
            "The museum ticket costs ۱۲ euros.",
            True,
        ),
        (
            "قیمت ۴۵۰۰ ریال است.",
            "The fare is 4500 rials.",
            True,
        ),
        (
            "قطار من ساعت ۲۳:۳۰ حرکت می‌کند.",
            "My train leaves at 23:30.",
            True,
        ),
        # Korean clock forms (en-ko; NEU-135)
        (
            "My train leaves at 23:30.",
            "제 기차는 23시 30분에 출발합니다.",
            True,
        ),
        ("The museum opens at 10:00.", "박물관은 10시에 문을 엽니다.", True),
        # duration stays out of the clock extractor
        ("여행은 9시간 걸립니다.", "The journey takes 9 hours.", True),
        # English word-clock forms (ko-en time-04; NEU-145): word-hours 1-12
        # in explicit clock contexts only, compared as (h % 12, 0)
        (
            "저는 저녁 8시에 2명 예약을 했습니다.",
            "I made two reservations at eight in the evening.",
            True,
        ),
        ("저는 8시에 2명과 만납니다.", "I meet two people at eight o'clock.", True),
        # the word branch fires on a raw English source too (en -> ko)
        (
            "The pharmacy opens at nine in the morning.",
            "약국은 아침 9시에 문을 엽니다.",
            True,
        ),
        # an unmatched source clock falls back to the plain-run comparison:
        # es/fr lexicalize the clock in a surface no extractor covers, and
        # the digit value still has to survive as a plain run (NEU-145
        # follow-up — the en->* pack-sweep positive control gates on this)
        (
            "Does the pharmacy open before 9 in the morning?",
            "¿Abre la farmacia antes de las 9 de la mañana?",
            True,
        ),
        (
            "Does the pharmacy open before 9 in the morning?",
            "La pharmacie ouvre-t-elle avant 9 h du matin ?",
            True,
        ),
        # the fallback still checks the value: 9 -> 10 corruption stays
        # failing even without a target-side clock form
        (
            "Does the pharmacy open before 9 in the morning?",
            "¿Abre la farmacia antes de las 10 de la mañana?",
            False,
        ),
        # word-clock corruption stays failing
        (
            "저는 저녁 8시에 2명 예약을 했습니다.",
            "I made two reservations at nine in the evening.",
            False,
        ),
        # count corruption stays failing next to a word-clock
        (
            "저는 저녁 8시에 2명 예약을 했습니다.",
            "I made three reservations at eight in the evening.",
            False,
        ),
        # Catalan / Spanish / French number words (NEU-135)
        (
            "I need 5 tickets and 2 coffees.",
            "Necessito cinc bitllets i dos cafès.",
            True,
        ),
        ("I arrive on October 3.", "Llego el tres de octubre.", True),
        ("The ticket costs 12 euros.", "Le billet coûte douze euros.", True),
        # genuine corruption cases stay failing
        ("قیمت ۴۵۰۰ ریال است.", "The fare is 5400 rials.", False),
        ("The meeting starts at 8:30.", "회의는 8시 20분에 시작됩니다.", False),
        (
            "I need 5 tickets and 2 coffees.",
            "Necessito sis bitllets i dos cafès.",
            False,
        ),
        ("朝食は6時30分から10時までですか。", "Is breakfast from 6pm to 10pm?", False),
        (
            "The flight takes 9 hours and 25 minutes.",
            "El vuelo dura 9 horas y 5 minutos.",
            False,
        ),
        ("料金は4500円です。", "The fare is 5400 yen.", False),
        (
            "Someone stole my bag with 200 euros inside.",
            "Me robaron la bolsa con 20 euros dentro.",
            False,
        ),
        ("I need 3 tickets.", "Necesito 33 billetes.", False),
        ("Room 214.", "Habitación 1214.", False),
        ("Turn left and walk 200 meters.", "Gire a la izquierda.", False),
        # corpus reference gap classes: bare 24-hour hour vs "8 pm"
        (
            "Jeg har en reservation klokken 20 for 2 personer.",
            "I have a reservation at 8 pm for 2 people.",
            True,
        ),
        (
            "I have a reservation at 8 pm for 2 people.",
            "Jeg har en reservation klokken 20 for 2 personer.",
            True,
        ),
        # Slovenian dot clock
        (
            "Imam rezervacijo ob 20.00 za 2 osebi.",
            "I have a reservation at 8 pm for 2 people.",
            True,
        ),
        (
            "I have a reservation at 8 pm for 2 people.",
            "Imam rezervacijo ob 20.00 za 2 osebi.",
            True,
        ),
        # Arabic duals and "one", with ASCII and Arabic punctuation attached
        (
            "There are 5 of us, including 2 children.",
            "نحن 5 أشخاص، بيننا طفلان.",
            True,
        ),
        (
            "There are 5 of us, including 2 children.",
            "نحن 5 أشخاص، بما في ذلك طفلين.",
            True,
        ),
        (
            "Is there a discount for 2 adults and 1 child?",
            "هل يوجد خصم لشخصين بالغين وطفل واحد؟",
            True,
        ),
        (
            "I need a room for 2 people, please.",
            "أحتاج إلى غرفة لشخصين، من فضلك.",
            True,
        ),
        # Finnish allative, alone and on top of the bare 24-hour hour
        ("I need a table for 2 people.", "Tarvitsen pöydän kahdelle.", True),
        (
            "I have a reservation at 8 pm for 2 people.",
            "Minulla on varaus kello 20 kahdelle hengelle.",
            True,
        ),
        # Indonesian ber- numerals
        (
            "There are 5 of us, including 2 children.",
            "Kami berlima, termasuk 2 anak.",
            True,
        ),
        (
            "We are 4 people and we have 6 suitcases.",
            "Kami berempat dan membawa 6 koper.",
            True,
        ),
        # Persian ordinals
        (
            "I arrived on October 3 and I leave on October 9.",
            "من سوم اکتبر رسیدم و نهم اکتبر می‌روم.",
            True,
        ),
        # German / Italian number words
        ("I need 3 tickets.", "Ich brauche drei Tickets.", True),
        ("The flight takes 9 hours.", "Der Flug dauert neun Stunden.", True),
        ("The flight takes 9 hours.", "Il volo dura nove ore.", True),
        # Japanese / Korean per-unit idiom
        (
            "チケットは1人あたり12.50ユーロです。",
            "The ticket is 12.50 euros per person.",
            True,
        ),
        (
            "표는 1인당 12.50유로입니다.",
            "The ticket costs 12.50 euros per person.",
            True,
        ),
    ],
)
def test_digit_preservation(source, output, expected):
    assert digit_preservation(source, output) is expected


@pytest.mark.parametrize(
    "source,output",
    [
        # WRK-18 weekly sweep 50743907229, time-04: the same whole hour is
        # written 12h with explicit PM on one side and 24h on the other.
        (
            "I have a reservation at 8 pm for 2 people.",
            "Tinc una reserva a les 20h per a 2 persones.",
        ),
        (
            "Ich habe eine Reservierung um 20 Uhr für 2 Personen.",
            "I have a reservation at 8 p.m. for 2 people.",
        ),
        (
            "I have a reservation at 8 pm for 2 people.",
            "Minulla on varaus klo 20 2 hengelle.",
        ),
        (
            "I have a reservation at 8 pm for 2 people.",
            "J'ai une réservation à 20h pour 2 personnes.",
        ),
        (
            "J'ai une réservation à 20 h pour 2 personnes.",
            "I have a reservation at 8 p.m. for 2 people.",
        ),
        (
            "Imam rezervaciju u 20 sati za 2 osobe.",
            "I have a reservation at 8pm for 2 people.",
        ),
        (
            "I have a reservation at 8 pm for 2 people.",
            "Ho una prenotazione alle 20 per 2 persone.",
        ),
        (
            "Tenho uma reserva às 20h para 2 pessoas.",
            "I have a reservation at 8pm for 2 people.",
        ),
        (
            "I have a reservation at 8 pm for 2 people.",
            "Imam rezervacijo ob 20. uri za 2 osebi.",
        ),
    ],
)
def test_digit_preservation_whole_hour_fixtures(source, output):
    assert digit_preservation(source, output) is True


_WHOLE_HOUR_24H = [
    "Tinc una reserva a les 21h per a 4 persones.",
    "Ich habe eine Reservierung um 21 Uhr für 4 Personen.",
    "Minulla on varaus klo 21 4 hengelle.",
    "J'ai une réservation à 21 h pour 4 personnes.",
    "Imam rezervaciju u 21 sati za 4 osobe.",
    "Ho una prenotazione alle 21 per 4 persone.",
    "Tenho uma reserva às 21h para 4 pessoas.",
    "Imam rezervacijo ob 21. uri za 4 osebi.",
]


@pytest.mark.parametrize("translated", _WHOLE_HOUR_24H)
def test_digit_preservation_whole_hour_generalizes(translated):
    # Different hour and party size than the fixtures, in both directions.
    assert (
        digit_preservation("I have a reservation at 9 pm for 4 people.", translated)
        is True
    )
    assert (
        digit_preservation(translated, "I have a reservation at 9 pm for 4 people.")
        is True
    )


def test_digit_preservation_whole_hour_persian_digits():
    assert (
        digit_preservation(
            "I have a reservation at 8 pm for 2 people.",
            "Ich habe eine Reservierung um ۲۰ Uhr für ۲ Personen.",
        )
        is True
    )


@pytest.mark.parametrize(
    "source,output",
    [
        # changed hour
        (
            "I have a reservation at 8 pm for 2 people.",
            "Ich habe eine Reservierung um 21 Uhr für 2 Personen.",
        ),
        # leading zero: 08:00 is not 8 pm, so the fallback must not use % 12
        (
            "I have a reservation at 8 pm for 2 people.",
            "Ich habe eine Reservierung um 08 Uhr für 2 Personen.",
        ),
        # AM marker is outside the fallback
        (
            "I have a reservation at 8 am for 2 people.",
            "Ich habe eine Reservierung um 20 Uhr für 2 Personen.",
        ),
        (
            "Ich habe eine Reservierung um 20 Uhr für 2 Personen.",
            "I have a reservation at 8 a.m. for 2 people.",
        ),
        # changed or missing party size
        (
            "I have a reservation at 8 pm for 2 people.",
            "Ich habe eine Reservierung um 20 Uhr für 3 Personen.",
        ),
        (
            "I have a reservation at 8 pm for 2 people.",
            "Ich habe eine Reservierung um 20 Uhr für Personen.",
        ),
        (
            "I have a reservation at 8 pm for 3 people.",
            "Ho una prenotazione alle 20 per 2 persone.",
        ),
        (
            "I have a reservation at 8 pm for 1 person.",
            "Ho una prenotazione alle 20 per 2 persone.",
        ),
        # a spelled-out count must not satisfy the literal party size
        (
            "Ich habe eine Reservierung um 20 Uhr für 2 Personen.",
            "I have a reservation at 8 pm for two people.",
        ),
        # range
        ("I have a reservation from 8 pm to 10 pm.", "von 20 bis 22 Uhr."),
        # extra clock hidden in words, as source and as output
        (
            "Ich habe eine Reservierung um neun Uhr oder um 20 Uhr für 2 Personen.",
            "I have a reservation at 8 pm for 2 people.",
        ),
        (
            "I have a reservation at 8 pm for 2 people.",
            "Ich habe eine Reservierung um neun Uhr oder um 20 Uhr für 2 Personen.",
        ),
        (
            "Ho una prenotazione alle nove o alle 20 per 2 persone.",
            "I have a reservation at 8 pm for 2 people.",
        ),
        (
            "I have a reservation at 8 pm for 2 people.",
            "Ho una prenotazione alle nove o alle 20 per 2 persone.",
        ),
        # extra quantity
        (
            "I have a reservation at 8 pm for 2 people.",
            "Ich habe eine Reservierung um 20 Uhr für 2 Personen und drei Kinder.",
        ),
        # minutes are outside the whole-hour fallback
        (
            "I have a reservation at 8:30 pm for 2 people.",
            "Ich habe eine Reservierung um 20 Uhr für 2 Personen.",
        ),
        # no clock marker
        (
            "I have a reservation at 8 pm for 2 people.",
            "Ich habe 20 Tickets für 2 Personen.",
        ),
        # the party size is not reused as the hour
        (
            "I have a reservation at 8 pm for 20 people.",
            "Ich habe eine Reservierung für 20 Personen.",
        ),
    ],
)
def test_digit_preservation_whole_hour_negatives(source, output):
    assert digit_preservation(source, output) is False


@pytest.mark.parametrize(
    "source,output",
    [
        # every number token gets a source that carries a different value
        (
            "There are 5 of us, including 3 children.",
            "نحن 5 أشخاص، بيننا طفلان.",
        ),
        (
            "There are 5 of us, including 3 children.",
            "نحن 5 أشخاص، بما في ذلك طفلين.",
        ),
        (
            "How much is the airport shuttle for 3 people?",
            "كم تكلفة حافلة المطار لشخصين؟",
        ),
        (
            "Is there a discount for 2 adults and 2 children?",
            "هل يوجد خصم لشخصين بالغين وطفل واحد؟",
        ),
        ("I need a table for 3 people.", "Tarvitsen pöydän kahdelle."),
        (
            "I have a reservation at 8 pm for 3 people.",
            "Minulla on varaus kello 20 kahdelle hengelle.",
        ),
        ("There are 5 of us.", "Kami berempat."),
        ("There are 4 of us.", "Kami berlima."),
        ("I arrive on October 3.", "من چهارم اکتبر می‌رسم."),
        ("I arrive on October 3.", "من نهم اکتبر می‌رسم."),
        ("I arrive on October 9.", "من سوم اکتبر می‌رسم."),
        ("I need 4 tickets.", "Ich brauche drei Tickets."),
        ("The flight takes 8 hours.", "Der Flug dauert neun Stunden."),
        ("The flight takes 8 hours.", "Il volo dura nove ore."),
    ],
)
def test_digit_preservation_number_word_corruption(source: str, output: str) -> None:
    assert digit_preservation(source, output) is False


# One sentence per bare 24-hour surface of the time-04 references.
_MARKER_CLOCKS = [
    "Концертът започва в {hour} часа.",
    "Koncerten begynder klokken {hour}.",
    "Das Konzert beginnt um {hour} Uhr.",
    "Kontsert algab kell {hour} õhtul.",
    "Konsertti alkaa kello {hour}.",
    "Le concert commence à {hour} h.",
    "O concerto começa às {hour}h.",
    "Koncert počinje u {hour} sati.",
    "Il concerto inizia alle {hour}.",
    "Konserten börjar klockan {hour}.",
    "Koncert se začne ob {hour}.00.",
]


@pytest.mark.parametrize("sentence", _MARKER_CLOCKS)
def test_digit_preservation_marker_clock_is_24_hour_exact(sentence: str) -> None:
    english = "The concert starts at 8 pm."
    localized = sentence.format(hour=20)
    assert digit_preservation(localized, english) is True
    assert digit_preservation(english, localized) is True

    # Changed hour, then changed meridiem, in both directions.
    wrong_hour = sentence.format(hour=21)
    assert digit_preservation(wrong_hour, english) is False
    assert digit_preservation(english, wrong_hour) is False
    wrong_meridiem = "The concert starts at 8 am."
    assert digit_preservation(localized, wrong_meridiem) is False
    assert digit_preservation(wrong_meridiem, localized) is False


@pytest.mark.parametrize(
    "source,output",
    [
        # dot minutes behind a prefix marker
        ("Koncert se začne ob 20.30.", "The concert starts at 8:30 pm."),
        ("The concert starts at 8:30 p.m.", "Koncert se začne ob 20.30."),
        # midnight: 12 am is hour 0
        ("Der Zug fährt um 0 Uhr ab.", "The train leaves at 12 am."),
        ("The train leaves at 12 am.", "Der Zug fährt um 0 Uhr ab."),
        # dotted meridiem next to an unrelated number
        (
            "The concert starts at 8 p.m. in hall 3.",
            "Das Konzert beginnt um 20 Uhr in Saal 3.",
        ),
        # English word-clocks carry an explicit meridiem too
        (
            "Das Konzert beginnt um 20 Uhr.",
            "The concert starts at eight in the evening.",
        ),
        (
            "Das Konzert beginnt um 15 Uhr.",
            "The concert starts at 3 in the afternoon.",
        ),
        # colon clocks match first, leftover clocks pair one-for-one
        (
            "Breakfast is at 6:30 and dinner is at 8 pm.",
            "Frühstück gibt es um 6:30 Uhr und Abendessen um 20 Uhr.",
        ),
        (
            "The bar is open from 8 pm to 10 pm.",
            "Die Bar ist von 20 Uhr bis 22 Uhr offen.",
        ),
        # same-digit surfaces keep passing as plain runs
        ("Das Konzert beginnt um 20 Uhr.", "The concert starts at 20:00."),
        ("Let traje 9 sati.", "The flight takes 9 hours."),
        ("The bus leaves every 20 minutes.", "Der Bus fährt alle 20 Minuten."),
        ("Le train part à 18 h 45.", "The train leaves at 18:45."),
        ("Le musée ouvre à 10 h 00.", "The museum opens at 10:00."),
        # A paired clock is removed by position, so it cannot cut another
        # number ("2 pm" inside "12 pm").
        (
            "The pharmacy is closed from 12 pm to 2 pm.",
            "La farmacia è chiusa dalle 12 alle 14.",
        ),
        (
            "The pharmacy is closed from 12 pm to 2 pm.",
            "Die Apotheke ist von 12 bis 14 Uhr geschlossen.",
        ),
    ],
)
def test_digit_preservation_marker_clock_equivalents(source: str, output: str) -> None:
    assert digit_preservation(source, output) is True


@pytest.mark.parametrize(
    "source,output",
    [
        (
            "Imam rezervacijo ob 20.00 za 2 osebi.",
            "I have a reservation at 8 am for 2 people.",
        ),
        # changed minute, lost minute
        ("Koncert se začne ob 20.30.", "The concert starts at 8:31 pm."),
        ("Koncert se začne ob 20.30.", "The concert starts at 8 pm."),
        # midnight is not noon
        ("Der Zug fährt um 0 Uhr ab.", "The train leaves at 12 pm."),
        (
            "Das Konzert beginnt um 20 Uhr.",
            "The concert starts at eight in the morning.",
        ),
        # two markers never pair: neither modulo 12 nor as durations
        (
            "Let traje 9 sati i 25 minuta.",
            "The flight takes 21 h and 25 minutes.",
        ),
        ("Das Konzert beginnt um 20 Uhr.", "Il concerto inizia alle 8."),
        # a clock without a meridiem never pairs with a marker
        ("Das Konzert beginnt um 20 Uhr.", "The concert starts at 8:00."),
        ("Das Konzert beginnt um 20 Uhr.", "The concert starts at 8 o'clock."),
        ("Koncert počinje u 20 sati.", "コンサートは8時に始まります。"),
        # one meridiem clock pairs once, in either direction
        (
            "Einlass ist um 20 Uhr und Beginn ist um 20 Uhr.",
            "Entry and start are at 8 pm.",
        ),
        (
            "Einlass ist um 20:00 und Beginn ist um 20 Uhr.",
            "Entry and start are at 8 pm.",
        ),
        (
            "Entry is at 8 pm and the start is at 8 pm.",
            "Das Konzert beginnt um 20 Uhr.",
        ),
        (
            "The bar is open from 8 pm to 10 pm.",
            "Die Bar ist von 20 Uhr bis 23 Uhr offen.",
        ),
        # a paired clock does not excuse other changed, lost or added numbers
        (
            "I have a reservation at 8 pm for 2 people.",
            "Jeg har en reservation klokken 20 for 3 personer.",
        ),
        (
            "Jeg har en reservation klokken 20 for 2 personer.",
            "I have a reservation at 8 pm.",
        ),
        (
            "I have a reservation at 8 pm for 2 people.",
            "Jeg har en reservation klokken 20 for 2 personer og 3 børn.",
        ),
        # One written clock yields one marker, so it cannot pair twice.
        (
            "Entry is at 8 pm and the start is at 8 pm.",
            "Koncert se začne ob 20h.",
        ),
        (
            "Entry is at 8 pm and the start is at 8 pm.",
            "Einlass ist alle 20 h.",
        ),
        # A paired clock is removed by position, so it cannot cut another
        # number ("2 am" inside "12 am").
        (
            "The bar is open from 12 am to 2 am.",
            "Il bar è aperto dalle 21 alle 2.",
        ),
    ],
)
def test_digit_preservation_marker_clock_corruption(source: str, output: str) -> None:
    assert digit_preservation(source, output) is False


@pytest.mark.parametrize(
    "source,output",
    [
        # Dotted and comma prices. 0:50 is what 12.50 would become if it
        # entered the modulo-12 clock space.
        ("The ticket costs 12.50 euros.", "The ticket is valid until 0:50."),
        ("Der Eintritt kostet 12,50 Euro.", "The ticket is valid until 0:50."),
        ("Vstopnica stane 20.30 evra.", "The ticket is for 8:30 pm."),
        ("Vstopnica stane 20,30 evra.", "The ticket is for 8:30 pm."),
        # Digits of a longer clock are not a bare hour. The left-over part
        # reappears in the output, so only a misread clock could pass.
        ("Moj vlak odpelje ob 18:45.", "My train leaves at 6 pm from platform 45."),
        ("Mit tog afgår klokken 18:45.", "My train leaves at 6 pm from platform 45."),
        ("Das Museum öffnet um 10:00 Uhr.", "Museum 10 opens at 12 am."),
        ("Der Film beginnt um 20.15 Uhr.", "The film starts at 3 pm in room 20."),
        ("Le train part à 18 h 45.", "The train leaves at 6 pm from platform 45."),
        (
            "The concert starts at 6:08 pm.",
            "Das Konzert in Saal 6 beginnt um 20 Uhr.",
        ),
        # markers are whole words
        ("Das Konzert ist in Halle 20.", "The concert is at 8 pm."),
        ("The trip takes 20 hours.", "The trip starts at 8 pm."),
        # spaces around a colon still make a colon clock, not a bare hour
        (
            "Moj vlak odpelje ob 18 : 45.",
            "My train leaves at 6 pm from platform 45.",
        ),
        ("Das Museum öffnet um 10 : 00 Uhr.", "Museum 10 opens at 12 am."),
    ],
)
def test_digit_preservation_marker_clock_hygiene(source: str, output: str) -> None:
    assert digit_preservation(source, output) is False


@pytest.mark.parametrize(
    "source,output,expected",
    [
        # each output phrase releases one source idiom, in any letter case
        (
            "大人は1人あたり12ユーロ、子供は1人あたり8ユーロです。",
            "Adults pay 12 euros Per Person and children pay 8 euros per person.",
            True,
        ),
        (
            "大人は1人あたり12ユーロ、子供は1人あたり8ユーロです。",
            "Adults pay 12 euros per person and children pay 8 euros.",
            False,
        ),
        # only the idiom's own 1 is released
        ("チケットは1人あたり1枚です。", "One ticket per person.", True),
        ("チケットは1人あたり1枚です。", "Two tickets per person.", False),
        (
            "1人あたり12ユーロで、子供1人も同じです。",
            "It is 12 euros per person and the same per person for children.",
            False,
        ),
        ("子供1人は12ユーロです。", "Children pay 12 euros per person.", False),
        # an unpaired idiom keeps its 1
        (
            "チケットは1人あたり12.50ユーロです。",
            "The ticket is 12.50 euros for 2 people.",
            False,
        ),
        (
            "표는 1인당 12.50유로입니다.",
            "The ticket is 12.50 euros for 2 people.",
            False,
        ),
        # only the whole phrase counts, never a bare "per" or a longer word
        (
            "チケットは1人あたり12.50ユーロです。",
            "Il biglietto costa 12.50 euro per 2 persone.",
            False,
        ),
        (
            "チケットは1人あたり12.50ユーロです。",
            "The ticket is 12.50 euros per personal booking.",
            False,
        ),
        # the price still has to survive
        (
            "チケットは1人あたり12.50ユーロです。",
            "The ticket is 13.50 euros per person.",
            False,
        ),
        (
            "표는 1인당 12.50유로입니다.",
            "The ticket costs 13.50 euros per person.",
            False,
        ),
        # the tail of 11 is not the idiom (a stray 1 would hide the loss)
        (
            "11人あたり12.50ユーロです。",
            "1 ticket is 12.50 euros per person.",
            False,
        ),
        (
            "11인당 12.50유로입니다.",
            "1 ticket is 12.50 euros per person.",
            False,
        ),
        # no source idiom: the phrase contributes no value
        ("1 euro per person", "2 euros per person", False),
    ],
)
def test_digit_preservation_per_person(
    source: str, output: str, expected: bool
) -> None:
    assert digit_preservation(source, output) is expected


# ---------------------------------------------------------------------------
# Corpus loading / validation
# ---------------------------------------------------------------------------


def test_packaged_corpora_are_valid():
    corpus_dir = Path(__file__).parent.parent / "versta" / "probe" / "corpora"
    for path in sorted(corpus_dir.glob("*.json")):
        corpus = load_corpus(path)
        assert corpus["name"] == "traveler-v1"
        assert len(corpus["entries"]) == 40
        # filename and declared direction agree — a swapped corpus file is the
        # adversarial class in miniature.
        assert path.stem == f"{corpus['source_language']}-{corpus['target_language']}"


def test_packaged_references_pass_digit_preservation() -> None:
    # A vetted reference that fails against its own source is a checker gap,
    # and would make the same failure on a scorecard unreadable.
    corpus_dir = Path(__file__).parent.parent / "versta" / "probe" / "corpora"
    paths = sorted(corpus_dir.glob("*.json"))
    assert len(paths) == 63
    failures = [
        f"{path.stem} {entry['id']}"
        for path in paths
        for entry in load_corpus(path)["entries"]
        if not digit_preservation(entry["source"], entry["reference"])
    ]
    assert not failures, "references failing the digit rule:\n" + "\n".join(failures)


def test_corpus_rejects_missing_entries():
    bad = {
        "name": "traveler-v1",
        "version": 1,
        "source_language": "en",
        "target_language": "es",
        "chrf_floor": 20.0,
        "entries": [],
    }
    with pytest.raises(CorpusError):
        validate_corpus(bad)


def test_corpus_requires_digit_coverage():
    plain = {
        "id": "x",
        "tags": ["numbers"],
        "source": "plain words",
        "reference": "ref",
    }
    bad = {
        "name": "traveler-v1",
        "version": 1,
        "source_language": "en",
        "target_language": "es",
        "chrf_floor": 20.0,
        "entries": [plain, dict(plain, id="y")],
    }
    with pytest.raises(CorpusError, match="carry digits"):
        validate_corpus(bad)


# ---------------------------------------------------------------------------
# Install path (bundle -> versta.schema gate -> extraction)
# ---------------------------------------------------------------------------


def test_install_bundle_runs_the_archive_gate(tmp_path):
    bundle = _bundle(tmp_path, ["en-es", "es-en"])
    installed = install_bundle(bundle, tmp_path / "installed")
    assert installed.slug == "en-es"
    assert installed.sha256 == sha256_of(bundle)
    assert len(installed.directions) == 2
    forward = next(d for d in installed.directions if d.source_language == "en")
    assert forward.model.is_file()
    # Fixture models are two-vocabulary by default (mirroring en-ja).
    assert forward.target_vocabulary.name == "vocab.trg.spm"
    assert forward.encoder_layers == 6


def test_install_bundle_rejects_corrupt_archive(tmp_path):
    bundle = _bundle(tmp_path, ["en-es", "es-en"])
    blob = bytearray(bundle.read_bytes())
    blob[len(blob) // 2] ^= 0xFF
    corrupted = tmp_path / "corrupted.tar.gz"
    corrupted.write_bytes(bytes(blob))
    with pytest.raises(tarfile.ReadError):
        install_bundle(corrupted, tmp_path / "installed2")


def test_install_bundle_verifies_checksum_sidecar(tmp_path):
    bundle = _bundle(tmp_path, ["en-es", "es-en"])
    sidecar = bundle.parent / (bundle.name[: -len(".gz")] + ".sha256")
    assert sidecar.is_file()  # versta.bundle writes .tar.sha256 alongside

    # Tampered release artifact with an intact (now stale) sidecar must be
    # rejected before any schema or probing work runs.
    tampered = bundle.parent / "tampered-bundle.tar.gz"
    tampered.write_bytes(bundle.read_bytes() + b"\x00")
    tampered_sidecar = tampered.parent / (tampered.name[: -len(".gz")] + ".sha256")
    tampered_sidecar.write_text(sidecar.read_text(encoding="utf-8"), encoding="utf-8")

    with pytest.raises(Exception, match="sha256 mismatch"):
        install_bundle(tampered, tmp_path / "installed3")


# ---------------------------------------------------------------------------
# Adversarial pack builder (the NEU-19 negative control)
# ---------------------------------------------------------------------------


def test_adversarial_pack_claims_swapped_direction(tmp_path):
    from versta.probe.adversarial import build_mislabeled_bundle

    real = write_direction_dir(tmp_path / "downloads", "en-es")
    bundle = build_mislabeled_bundle(
        model_dir=real,
        output_dir=tmp_path / "adv",
        claimed_source="es",
        claimed_target="en",
        work_dir=tmp_path / "adv-work",
    )
    assert bundle.name == "es-en-mislabeled-bundle.tar.gz"

    # The artifact passes every shape/content gate the pipeline has — the
    # defect is purely directional, visible only to the probe's chrF check.
    installed = install_bundle(bundle, tmp_path / "adv-installed")
    assert installed.slug == "en-es"
    assert installed.bundle_version == "v0.0.0"
    assert [
        f"{d.source_language}-{d.target_language}" for d in installed.directions
    ] == ["es-en"]
    # Payload is untouched: the true en-es model bytes are still inside.
    source_dir = write_direction_dir(tmp_path / "again", "en-es")
    assert sha256_of(installed.directions[0].model) == sha256_of(
        source_dir / "model.bin"
    )


def test_adversarial_builder_refuses_truthful_labels(tmp_path):
    from versta.probe.adversarial import build_mislabeled_bundle

    real = write_direction_dir(tmp_path / "downloads", "en-es")
    with pytest.raises(ValueError, match="true direction"):
        build_mislabeled_bundle(
            model_dir=real,
            output_dir=tmp_path / "adv",
            claimed_source="en",
            claimed_target="es",
            work_dir=tmp_path / "adv-work",
        )


# ---------------------------------------------------------------------------
# Scorecard assembly + acceptance rules (canned probe output, no engine)
# ---------------------------------------------------------------------------


def _probe_output(arch: str = "aarch64", threads: int = 2) -> dict:
    sentences = [
        {
            "source": f"Source sentence {i} 12.",
            "target": f"Target sentence {i} 12.",
            "ms": 10.0 + i,
            "ok": True,
        }
        for i in range(40)
    ]
    return {
        "tool": "leanmt-probe",
        "arch": arch,
        "threads": threads,
        "decode": {"beam": 4, "max_seq": 256},
        "load_ok": True,
        "model_load_ms": 68.0,
        "rss_after_load_kib": 90_000,
        "sentences": sentences,
        "latency": {
            "n": 40,
            "min_ms": 10.0,
            "p50_ms": 29.0,
            "p95_ms": 48.0,
            "max_ms": 49.0,
        },
        "rss_peak_kib": 98_000,
    }


def _corpus(tmp_path: Path) -> Path:
    entries = [
        {
            "id": f"t-{i}",
            "tags": ["numbers"],
            "source": f"Source sentence {i} 12.",
            "reference": f"Target sentence {i} 12.",
        }
        for i in range(40)
    ]
    path = tmp_path / "en-es.json"
    path.write_text(
        json.dumps(
            {
                "name": "traveler-v1",
                "source_language": "en",
                "target_language": "es",
                "version": 1,
                "chrf_floor": 50.0,
                "chrf_floor_note": "test fixture",
                "entries": entries,
            }
        )
    )
    return path


def test_score_direction_clean_output(tmp_path):
    corpus = load_corpus(_corpus(tmp_path))
    score = score_direction("en-es", corpus, _probe_output())
    assert score["load_ok"] is True
    assert score["chrf"] == pytest.approx(100.0)
    assert score["direction_check"] == "pass"
    assert score["digit_preservation"]["passed"] == 40
    assert score["digit_failures"] == []
    assert acceptance_of([score]) == "pass"


def test_score_direction_records_digit_failure_evidence(tmp_path: Path) -> None:
    corpus = load_corpus(_corpus(tmp_path))
    output = _probe_output()
    sentences = output["sentences"]
    corrupted = "  Target `sentence` 3 – 99。\n"
    sentences[3]["target"] = corrupted
    sentences[7]["target"] = ""
    # A translation failure is counted on its own, never as digit evidence.
    sentences[9].update(ok=False, target="Target sentence 9 99.")

    score = score_direction("en-es", corpus, output)

    assert score["digit_failures"] == [
        {"id": "t-3", "source": "Source sentence 3 12.", "output": corrupted},
        {"id": "t-7", "source": "Source sentence 7 12.", "output": ""},
    ]
    # sweep-summary.json copies this object wholesale, so its shape is fixed.
    assert score["digit_preservation"] == {
        "passed": 37,
        "total": 39,
        "failing_ids": ["t-3", "t-7"],
    }
    assert score["translation_failures"] == 1


def test_score_direction_load_failure_has_no_digit_evidence(tmp_path: Path) -> None:
    corpus = load_corpus(_corpus(tmp_path))
    score = score_direction("en-es", corpus, {"load_ok": False, "load_error": "boom"})
    assert score["load_error"] == "boom"
    assert "digit_failures" not in score


def test_direction_floor_trips_on_garbage(tmp_path):
    corpus = load_corpus(_corpus(tmp_path))
    output = _probe_output()
    for sentence in output["sentences"]:
        sentence["target"] = "garbled nonsense 999"
    score = score_direction("en-es", corpus, output)
    assert score["chrf"] < 50.0
    assert score["direction_check"] == "fail"
    assert acceptance_of([score]) == "fail"


def _scorecard_bundle_and_environment():
    from versta.probe.install import InstalledBundle

    bundle = InstalledBundle(
        archive=Path("es-en-bundle.tar.gz"),
        sha256="0" * 64,
        slug="es-en",
        bundle_version="v2.0.0",
        leanmt_binary_version=1,
        bidirectional=False,
        directions=[],
    )
    environment = {
        "host_arch": "aarch64",
        "probe_arch": "aarch64",
        "threads": 2,
        "runner": "test",
        "leanmt_commit": "abc123",
        "corpus": "traveler-v1",
        "corpus_entries": 40,
        "corpus_sha256": "1" * 64,
    }
    return bundle, environment


def test_scorecard_expectation_rules(tmp_path):
    corpus = load_corpus(_corpus(tmp_path))
    bundle, environment = _scorecard_bundle_and_environment()

    clean = score_direction("es-en", corpus, _probe_output())
    broken_output = _probe_output()
    for sentence in broken_output["sentences"]:
        sentence["target"] = "garbled nonsense 999"
    broken = score_direction("es-en", corpus, broken_output)
    load_failed = score_direction(
        "es-en", corpus, {"load_ok": False, "load_error": "boom"}
    )

    passthrough = build_scorecard(bundle, [clean], environment, EXPECT_PASS)
    assert passthrough["acceptance"] == "pass"
    assert passthrough["expectation_met"] is True
    # Consumers dispatch on the named schema string; the numeric version
    # stays for arithmetic.
    assert passthrough["schema"] == "versta.pack-scorecard/1"
    assert passthrough["scorecard_version"] == 1

    negative = build_scorecard(bundle, [broken], environment, EXPECT_DIRECTION_FAIL)
    assert negative["acceptance"] == "fail"
    assert negative["directions"][0]["direction_check"] == "fail"
    assert negative["expectation_met"] is True

    # A clean pack under adversarial expectation: the control no longer
    # proves the gate works, so the run must not pass.
    bad_control = build_scorecard(bundle, [clean], environment, EXPECT_DIRECTION_FAIL)
    assert bad_control["expectation_met"] is False

    # A load failure fails acceptance but does not satisfy the adversarial
    # expectation — the control exists to prove the chrF direction check.
    load_failing = build_scorecard(
        bundle, [load_failed], environment, EXPECT_DIRECTION_FAIL
    )
    assert load_failing["acceptance"] == "fail"
    assert load_failing["expectation_met"] is False


# ---------------------------------------------------------------------------
# Metric provenance + corpus payload pinning (scorecard versta.pack-scorecard/1)
# ---------------------------------------------------------------------------


def test_scorecard_records_verbatim_sacrebleu_signature():
    import sacrebleu

    from sacrebleu.metrics import CHRF

    from versta.probe.scorecard import metric_provenance

    provenance = metric_provenance()

    # The card records the installed library's verbatim signature — the same
    # value a caller gets from the library itself.
    reference = CHRF()
    reference.corpus_score(["probe"], [["probe"]])
    assert provenance["chrf_signature"] == str(reference.get_signature())
    assert provenance["sacrebleu_version"] == sacrebleu.__version__

    # Pinned expectation for the pinned dependency (pyproject: sacrebleu
    # 2.x): default chrF2, char order 6, no word order, no lowercasing,
    # whitespace stripped, effective-order smoothing. A resolver bump that
    # changes this string changes the number space — re-pin deliberately,
    # in lockstep with the parity vectors above.
    assert provenance["chrf_signature"] == (
        "nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0"
    )


def test_corpus_chrf_live_parity_with_installed_sacrebleu():
    from sacrebleu.metrics import CHRF

    hypotheses = [
        "Das Museumsticket kostet 12 Euro.",
        "My train leaves at 18:45 from platform 7.",
        "hello world",
        "",
    ]
    references = [
        "Das Museumsticket kostet 12 Euro.",
        "My train leaves at 18:45 from platform 7.",
        "completely different text",
        "",
    ]
    library = CHRF().corpus_score(hypotheses, [references])
    # The stdlib re-implementation must match the reference library whose
    # signature the scorecard records — otherwise the recorded signature
    # would not describe the scored numbers.
    assert corpus_chrf(hypotheses, references) == pytest.approx(library.score, abs=1e-4)


def test_corpus_payload_sha256_is_order_independent_and_content_sensitive(tmp_path):
    from versta.probe.corpus import corpus_payload_sha256

    first = tmp_path / "en-es.json"
    second = tmp_path / "es-en.json"
    first.write_text('{"a": 1}\n', encoding="utf-8")
    second.write_text('{"b": 2}\n', encoding="utf-8")

    digest = corpus_payload_sha256([first, second])
    assert corpus_payload_sha256([second, first]) == digest

    first.write_text('{"a": 1} \n', encoding="utf-8")
    assert corpus_payload_sha256([first, second]) != digest


def test_corpus_payload_sha256_rejects_ambiguous_input(tmp_path):
    from versta.probe.corpus import corpus_payload_sha256

    with pytest.raises(ValueError):
        corpus_payload_sha256([])

    path = tmp_path / "en-es.json"
    path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        corpus_payload_sha256([path, path])

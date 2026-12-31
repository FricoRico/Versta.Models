"""
Marker-clock span regressions for digit preservation (REF-16).

A written clock pairs at most once, and removing a paired clock never alters
another number or frees a clock that is already matched. Each pair is checked
in both directions.
"""

import pytest

from versta.probe.metrics import digit_preservation


@pytest.mark.parametrize(
    "english,localized,expected",
    [
        # "ob 20h" / "alle 20 h" carry a prefix and a suffix marker around one
        # hour: still one clock, so the second "8 pm" is lost.
        (
            "Entry is at 8 pm and the start is at 8 pm.",
            "Koncert se začne ob 20h.",
            False,
        ),
        (
            "Entry is at 8 pm and the start is at 8 pm.",
            "Il concerto inizia alle 20 h.",
            False,
        ),
        # controls: two written clocks pair twice, one pairs once
        (
            "Entry is at 8 pm and the start is at 8 pm.",
            "Vstop je ob 20h in začetek je ob 20h.",
            True,
        ),
        ("The concert starts at 8 pm.", "Koncert se začne ob 20h.", True),
    ],
)
def test_written_marker_clock_pairs_once(
    english: str, localized: str, expected: bool
) -> None:
    assert digit_preservation(english, localized) is expected
    assert digit_preservation(localized, english) is expected


@pytest.mark.parametrize(
    "english,localized,expected",
    [
        # "2 am" is also the tail of "12 am", "alle 2" also starts "dalle 21"
        (
            "The bar is open from 12 am to 2 am.",
            "Il bar è aperto dalle 21 alle 2.",
            False,
        ),
        (
            "Rooms 1 and 2 open at 2 am.",
            "Le camere sono aperte dalle 21 alle 2.",
            False,
        ),
        # the same overlap must not reject a correct translation
        (
            "The pharmacy is closed from 12 pm to 2 pm.",
            "La farmacia è chiusa dalle 12 alle 14.",
            True,
        ),
        (
            "The pharmacy is closed from 12 pm to 2 pm.",
            "Die Apotheke ist von 12 bis 14 Uhr geschlossen.",
            True,
        ),
        # "2 pm" is matched by the colon clock before the markers are tried:
        # it must not pair again with "14 Uhr" while "12 pm" shrinks to "1"
        (
            "The shop is closed from 12 pm to 2 pm.",
            "Das Geschäft 1 ist von 2:00 bis 14 Uhr geschlossen.",
            False,
        ),
        # ... nor may that earlier match damage "12 pm" in a correct translation
        (
            "The shop is closed from 12 pm to 2 pm and opens again at 8 pm.",
            "Das Geschäft ist von 12 bis 14:00 Uhr geschlossen und öffnet um 20 Uhr.",
            True,
        ),
    ],
)
def test_paired_clock_removal_keeps_other_numbers(
    english: str, localized: str, expected: bool
) -> None:
    assert digit_preservation(english, localized) is expected
    assert digit_preservation(localized, english) is expected


# French "H h MM" clocks against explicit am/pm clocks: fr-en time-03 and time-06
# of the WRK-18 weekly sweep 50743907229. The recorded outputs are not in the
# repository, so those two pairs are the corpus references with only the clock
# replaced.


@pytest.mark.parametrize(
    "french,english",
    [
        # time-03 and time-06
        (
            "Le dernier bus part à 23 h 30 ce soir.",
            "The last bus leaves at 11:30pm tonight.",
        ),
        (
            "La visite commence à 14 h 15 et dure 3 heures.",
            "The tour starts at 2:15 p.m. and lasts 3 hours.",
        ),
        # spacing variants: none, no-break, narrow no-break, after a spaced colon
        ("Le bus part à 23h30.", "The bus leaves at 11:30 pm."),
        ("Le bus part à 23 h 30.", "The bus leaves at 11:30 pm."),
        ("Le bus part à 23 h 30.", "The bus leaves at 11:30 pm."),
        ("Départ : 23 h 30.", "Departure: 11:30 pm."),
        # midnight is hour 0, noon is hour 12
        ("Le bus part à 0 h 30.", "The bus leaves at 12:30 am."),
        ("Le bus part à 12 h 30.", "The bus leaves at 12:30 pm."),
        # a full hour may drop its zero minutes: same value
        ("Le bus part à 23 h 00.", "The bus leaves at 11 pm."),
        # a whole-hour duration beside the clock stays a number
        (
            "La visite commence à 14 h 15 et dure 3 h.",
            "The tour starts at 2:15 p.m. and lasts 3 hours.",
        ),
        # the other numbers keep matching as digits or as number words
        (
            "Mon train part à 18 h 45 du quai 7.",
            "My train leaves at 6:45 pm from platform 7.",
        ),
        (
            "La visite commence à 14 h 15 et dure 3 heures.",
            "The tour starts at 2:15 p.m. and lasts three hours.",
        ),
        (
            "La visite commence à 14 h 15 et dure trois heures.",
            "The tour starts at 2:15 p.m. and lasts 3 hours.",
        ),
        # "une" is an article here, not a count that English must repeat
        (
            "J'ai une réservation à 20 h 30 pour 2 personnes.",
            "I have a reservation at 8:30 pm for 2 people.",
        ),
    ],
)
def test_french_minute_clock_equals_meridiem_clock(french: str, english: str) -> None:
    assert digit_preservation(french, english) is True
    assert digit_preservation(english, french) is True


@pytest.mark.parametrize(
    "french,english",
    [
        (
            "Le musée est ouvert de 9 h 30 à 17 h 30.",
            "The museum is open from 9:30 am to 5:30 pm.",
        ),
        (
            "Le petit-déjeuner est servi de 6 h 30 à 10 h 00.",
            "Breakfast is served from 6:30 am to 10:00 am.",
        ),
        # a whole-hour clock beside an hour-and-minute clock
        (
            "Le musée est ouvert de 14 h à 15 h 30.",
            "The museum is open from 2 pm to 3:30 pm.",
        ),
        (
            "Le musée est ouvert de 9 h à 17 h 30.",
            "The museum is open from 9 am to 5:30 pm.",
        ),
        # equal clocks written twice on both sides
        (
            "Le bus part à 23 h 30 et le train part à 23 h 30.",
            "The bus leaves at 11:30 pm and the train leaves at 11:30 pm.",
        ),
        # the colon clock must not take the pm partner of "23 h 30", whatever
        # the order of the English clocks
        (
            "Les bus partent à 23 h 30 puis à 11:30.",
            "The buses leave at 11:30 pm and then at 11:30 am.",
        ),
        (
            "Les bus partent à 23 h 30 puis à 11:30.",
            "The buses leave at 11:30 am and then at 11:30 pm.",
        ),
        # preservation: a duration in the same surface is not a changed clock
        (
            "Le vol part à 9 heures et dure 1 h 30.",
            "The flight leaves at 9 am and lasts 1 hour 30.",
        ),
        (
            "Le concert commence à 20 h et dure 1 h 30.",
            "The concert starts at 8 pm and lasts 1 hour 30.",
        ),
    ],
)
def test_french_minute_clocks_pair_one_for_one(french: str, english: str) -> None:
    assert digit_preservation(french, english) is True
    assert digit_preservation(english, french) is True


@pytest.mark.parametrize(
    "french,english",
    [
        # changed hour, changed minute, wrong meridiem, lost minutes, no meridiem
        ("Le bus part à 23 h 30.", "The bus leaves at 10:30 pm."),
        ("Le bus part à 23 h 30.", "The bus leaves at 11:35 pm."),
        ("Le bus part à 23 h 30.", "The bus leaves at 11:30 am."),
        ("Le bus part à 23 h 30.", "The bus leaves at 11 pm."),
        ("Le bus part à 23 h 30.", "The bus leaves at 11:30."),
        (
            "La visite commence à 14 h 15 et dure 3 heures.",
            "The tour starts at 2:15 a.m. and lasts 3 hours.",
        ),
        # midnight is not noon
        ("Le bus part à 0 h 30.", "The bus leaves at 12:30 pm."),
    ],
)
def test_french_minute_clock_corruption(french: str, english: str) -> None:
    assert digit_preservation(french, english) is False
    assert digit_preservation(english, french) is False


# Owner decision on WRK-30: nothing that passes today may break. A French clock
# up to 12 h shares its digits with the 12-hour clock, so the plain-run rule
# already accepts the pairs below; the clock comparison only adds passes.


@pytest.mark.parametrize(
    "french,english",
    [
        ("Le bus part à 6 h 30.", "The bus leaves at 6:30 pm."),
        ("Le bus part à 12 h 30.", "The bus leaves at 12:30 am."),
        ("Le train part à 6 h 45.", "The train leaves at 6 am from platform 45."),
        # one am/pm marker shared by both ends of a range
        (
            "Le petit-déjeuner est servi de 6 h 30 à 10 h 00.",
            "Breakfast is served from 6:30 to 10:00 a.m.",
        ),
    ],
)
def test_french_minute_clock_keeps_existing_passes(french: str, english: str) -> None:
    assert digit_preservation(french, english) is True
    assert digit_preservation(english, french) is True


@pytest.mark.parametrize(
    "french,english,french_to_english,english_to_french",
    [
        # every source number must survive, so content lost from the French side
        # fails from French and passes, as today, from English
        ("Le bus part à 11 h 30.", "The bus leaves at 11 am.", False, True),
        (
            "La visite commence à 9 h 15 et dure 3 heures.",
            "The tour starts at 9:15 a.m.",
            False,
            True,
        ),
        (
            "Le bus part à 9 h 30 et le train part à 9 h 30.",
            "The bus leaves at 9:30 am.",
            False,
            True,
        ),
        (
            "Le musée est ouvert de 9 h 30 à 17 h 30.",
            "The museum is open from 9:30 am.",
            False,
            True,
        ),
        # content added on the English side is the mirror image
        (
            "La visite commence à 9 h 15 et dure 3 heures.",
            "The tour starts at 9:15 a.m. in room 5 and lasts 3 hours.",
            True,
            False,
        ),
        (
            "Le bus part à 9 h 30.",
            "The bus leaves at 9:30 am and the train leaves at 9:30 am.",
            True,
            False,
        ),
    ],
)
def test_french_morning_clock_keeps_directional_verdicts(
    french: str, english: str, french_to_english: bool, english_to_french: bool
) -> None:
    assert digit_preservation(french, english) is french_to_english
    assert digit_preservation(english, french) is english_to_french


@pytest.mark.parametrize(
    "french,english",
    [
        # changed, lost and added number beside an afternoon clock
        (
            "La visite commence à 14 h 15 et dure 3 heures.",
            "The tour starts at 2:15 p.m. and lasts 4 hours.",
        ),
        (
            "La visite commence à 14 h 15 et dure trois heures.",
            "The tour starts at 2:15 p.m. and lasts four hours.",
        ),
        (
            "La visite commence à 14 h 15 et dure 3 heures.",
            "The tour starts at 2:15 p.m.",
        ),
        (
            "La visite commence à 14 h 15 et dure 3 heures.",
            "The tour starts at 2:15 p.m. in room 5 and lasts 3 hours.",
        ),
        # the article "une" does not supply an added count
        (
            "J'ai une réservation à 20 h 30.",
            "I have a reservation at 8:30 pm for 1 person.",
        ),
    ],
)
def test_french_minute_clock_keeps_other_numbers(french: str, english: str) -> None:
    assert digit_preservation(french, english) is False
    assert digit_preservation(english, french) is False


@pytest.mark.parametrize(
    "french,english",
    [
        # a range with one end changed, both meridiems swapped, or one end lost
        (
            "Le musée est ouvert de 9 h 30 à 17 h 30.",
            "The museum is open from 8:30 am to 5:30 pm.",
        ),
        (
            "Le musée est ouvert de 9 h 30 à 17 h 30.",
            "The museum is open from 9:30 am to 6:30 pm.",
        ),
        (
            "Le musée est ouvert de 9 h 30 à 17 h 30.",
            "The museum is open from 9:30 am to 5:45 pm.",
        ),
        (
            "Le musée est ouvert de 9 h 30 à 17 h 30.",
            "The museum is open from 9:30 pm to 5:30 am.",
        ),
        (
            "Le musée est ouvert de 14 h 30 à 17 h 30.",
            "The museum is open from 2:30 pm.",
        ),
        # one end moved by twelve hours keeps its digits but not its value
        (
            "Le musée est ouvert de 9 h 30 à 17 h 30.",
            "The museum is open from 9:30 pm to 5:30 pm.",
        ),
        (
            "Le musée est ouvert de 9 h à 17 h 30.",
            "The museum is open from 9 pm to 5:30 pm.",
        ),
        # "2 h 15 p.m." is not 02:15, so it cannot answer "2:15 am"
        (
            "Les bus partent à 2 h 15 p.m. et à 23 h 30.",
            "The buses leave at 2:15 am and 11:30 pm.",
        ),
        # one written clock never answers two
        (
            "Le bus part à 23 h 30.",
            "The bus leaves at 11:30 pm and the train leaves at 11:30 pm.",
        ),
        (
            "Le bus part à 23 h 30 et le train part à 23 h 30.",
            "The bus leaves at 11:30 pm.",
        ),
        # a changed colon clock beside a paired French clock
        (
            "Les bus partent à 23 h 30 puis à 11:30.",
            "The buses leave at 11:30 pm and then at 11:35 am.",
        ),
        # equal digits overall, but the second clock changed and its old digits
        # moved to the platform and the seat
        (
            "Départs à 23 h 30 et 14 h 15, voie 3, siège 20.",
            "Departures at 11:30 pm and 3:20 pm, platform 14, seat 15.",
        ),
    ],
)
def test_french_minute_clocks_reject_changed_or_reused_clock(
    french: str, english: str
) -> None:
    assert digit_preservation(french, english) is False
    assert digit_preservation(english, french) is False

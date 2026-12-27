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

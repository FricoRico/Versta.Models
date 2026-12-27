"""
Tests for the weekly-sweep regression evaluator (NEU-60): a sweep's
scorecards are judged against the pinned golden bands + publish rules and
condensed into the defect census the weekly workflow files from.
"""

import json
import re
import subprocess
import sys
import textwrap

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

from versta.probe.bands import derive_bands, write_bands
from versta.probe.regress import DEFECTS_SCHEMA, evaluate_sweep, write_defects

from test_bands import TRANSLATION_ROOT, _card, _direction

WEEKLY_WORKFLOW = (
    TRANSLATION_ROOT.parent / ".github" / "workflows" / "pack-sweep-weekly.yml"
)
RUN_URL = "https://example.invalid/runs/1"

# Stands in for the gh CLI: logs its arguments and reports the slugs listed in
# open_slugs.json as already having an open issue.
GH_STUB = """
import json
import sys

from pathlib import Path

home = Path(__file__).parent
args = sys.argv[1:]
with (home / "calls.jsonl").open("a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\\n")
if args[:2] == ["issue", "list"]:
    search = args[args.index("--search") + 1]
    slugs = json.loads((home / "open_slugs.json").read_text(encoding="utf-8"))
    found = [slug for slug in slugs if search.endswith(f': {slug}"')]
    print(json.dumps([{"number": 7, "title": slug} for slug in found]))
"""


def _sweep_env(tmp_path: Path, cards: dict, summary: dict = None):
    scorecards_dir = tmp_path / "sweep" / "scorecards"
    scorecards_dir.mkdir(parents=True)
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    for name, card in cards.items():
        (scorecards_dir / f"{name}.json").write_text(json.dumps(card, indent=2) + "\n")
        # Negative controls are evaluated but never anchor baseline bands.
        if card["expectation"] != "pass":
            continue
        # The baseline cards derive bands; use clean full-digit versions.
        import copy

        baseline = copy.deepcopy(card)
        for direction in baseline["directions"]:
            direction["digit_preservation"] = {
                "passed": 40,
                "total": 40,
                "failing_ids": [],
            }
        (baseline_dir / f"{name}.json").write_text(
            json.dumps(baseline, indent=2) + "\n"
        )
    bands_file = tmp_path / "bands.json"
    write_bands(derive_bands(baseline_dir), bands_file)
    summary_path = None
    if summary is not None:
        summary_path = tmp_path / "sweep" / "sweep-summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return scorecards_dir, bands_file, summary_path


def test_sweep_without_regressions_yields_empty_census(tmp_path: Path) -> None:
    cards = {"en-es": _card("en-es", [_direction("en-es"), _direction("es-en")])}
    scorecards_dir, bands_file, _ = _sweep_env(tmp_path, cards)
    census = evaluate_sweep(scorecards_dir, bands_file)

    assert census["schema"] == DEFECTS_SCHEMA
    assert census["cards_checked"] == 1
    assert census["defects_total"] == 0

    output = tmp_path / "defects.json"
    write_defects(census, output)
    assert json.loads(output.read_text())["defects_total"] == 0


def test_digit_and_band_regressions_become_defects(tmp_path: Path) -> None:
    clean_fr = _card(
        "en-fr", [_direction("en-fr", 80.0, 36.0), _direction("fr-en", 84.0, 38.0)]
    )
    cards = {
        "en-es": _card("en-es", [_direction("en-es"), _direction("es-en")]),
        "en-fr": clean_fr,
        "es-en.adversarial": _card(
            "en-es",
            [_direction("es-en", 22.3, 37.3)],
            acceptance="fail",
            expectation="direction-fail",
            expectation_met=True,
        ),
    }
    scorecards_dir, bands_file, _ = _sweep_env(tmp_path, cards)

    # The fresh sweep then observes the pack regressed below its baseline.
    degraded = json.loads((scorecards_dir / "en-fr.json").read_text())
    degraded["directions"][0]["digit_preservation"] = {
        "passed": 37,
        "total": 40,
        "failing_ids": ["num-02", "time-04", "price-01"],
    }
    degraded["directions"][1]["chrf"] = 70.0  # band breach (golden 84, min 81)
    (scorecards_dir / "en-fr.json").write_text(json.dumps(degraded, indent=2) + "\n")

    census = evaluate_sweep(scorecards_dir, bands_file)

    assert census["cards_checked"] == 2  # adversarial control is not counted
    assert census["defects_total"] == 1
    defect = census["defects"][0]
    assert defect["slug"] == "en-fr"
    blob = "\n".join(defect["failures"])
    assert "digit preservation 37/40" in blob
    assert "golden band" in blob


def test_hard_sweep_failure_is_a_defect(tmp_path: Path) -> None:
    """A bundle that errored before a card could be written still surfaces."""
    cards = {"en-es": _card("en-es", [_direction("en-es"), _direction("es-en")])}
    summary = {
        "schema": "versta.pack-sweep/1",
        "bundles_total": 2,
        "bundles_passing": 1,
        "bundles_hard_failing": 1,
        "bundles": [
            {
                "slug": "en-es",
                "acceptance": "pass",
                "expectation_met": True,
                "directions": [],
            },
            {
                "slug": "en-lv",
                "acceptance": "fail",
                "expectation_met": False,
                "error": "SweepError: checksum gate failed",
            },
        ],
    }
    scorecards_dir, bands_file, summary_path = _sweep_env(tmp_path, cards, summary)
    census = evaluate_sweep(scorecards_dir, bands_file, summary_path)

    assert census["defects_total"] == 1
    defect = census["defects"][0]
    assert defect["slug"] == "en-lv"
    assert "checksum gate failed" in defect["failures"][0]


# ---------------------------------------------------------------------------
# Failing probe outputs in the defect census
# ---------------------------------------------------------------------------


def _digit_failing_direction(
    key: str, evidence: Optional[List[Dict[str, str]]]
) -> Dict[str, Any]:
    """Two digit failures; evidence=None is a card from before the field."""
    direction = _direction(key)
    direction["digit_preservation"] = {
        "passed": 38,
        "total": 40,
        "failing_ids": ["num-02", "time-04"],
    }
    if evidence is not None:
        direction["digit_failures"] = evidence
    return direction


def _evidence(source: str, output: str) -> List[Dict[str, str]]:
    return [
        {"id": "num-02", "source": source, "output": output},
        {"id": "time-04", "source": "Table at 8 pm for 2.", "output": ""},
    ]


def _census_of(
    tmp_path: Path, card: Dict[str, Any], summary: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Evaluates one card against bands derived from its clean counterpart."""
    slug = card["slug"]
    clean = _card(slug, [_direction(d["direction"]) for d in card["directions"]])
    scorecards_dir, bands_file, summary_path = _sweep_env(
        tmp_path, {slug: clean}, summary
    )
    (scorecards_dir / f"{slug}.json").write_text(json.dumps(card) + "\n")
    return evaluate_sweep(scorecards_dir, bands_file, summary_path)


def test_defect_carries_probe_outputs_of_every_direction(tmp_path: Path) -> None:
    forward = _evidence("Room 214.", "Chambre `241`.\n")
    backward = _evidence("Il coûte 12 €.", "It costs 21 €.")
    card = _card(
        "en-fr",
        [
            _digit_failing_direction("en-fr", forward),
            _digit_failing_direction("fr-en", backward),
        ],
    )
    census = _census_of(tmp_path, card)
    output = tmp_path / "defects.json"
    write_defects(census, output)

    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["schema"] == "versta.pack-defects/1"
    assert written["defects_total"] == 1
    assert written["defects"][0]["digit_failures"] == [
        *({"direction": "en-fr", **entry} for entry in forward),
        *({"direction": "fr-en", **entry} for entry in backward),
    ]


def test_probe_outputs_do_not_change_failure_strings(tmp_path: Path) -> None:
    """Older cards still evaluate, and the census never clips a failure."""
    load_error = "x" * 25_000
    unloadable = {
        "direction": "fr-en",
        "load_ok": False,
        "load_error": load_error,
        "direction_check": "fail",
    }
    defects = {}
    for name, evidence in (("new", _evidence("Room 214.", "Room 2.")), ("old", None)):
        card = _card("en-fr", [_digit_failing_direction("en-fr", evidence), unloadable])
        defects[name] = _census_of(tmp_path / name, card)["defects"][0]

    assert defects["old"]["digit_failures"] == []
    assert len(defects["new"]["digit_failures"]) == 2
    assert defects["new"]["failures"] == defects["old"]["failures"]
    digits, load = defects["new"]["failures"]
    assert "digit preservation 38/40 (failing: num-02, time-04)" in digits
    assert load_error in load


def test_hard_failure_keeps_probe_outputs_of_the_card(tmp_path: Path) -> None:
    summary = {
        "schema": "versta.pack-sweep/1",
        "bundles": [
            {"slug": slug, "expectation_met": False, "error": "boom"}
            for slug in ("en-fr", "en-lv")
        ],
    }
    evidence = _evidence("Room 214.", "Room 2.")
    card = _card("en-fr", [_digit_failing_direction("en-fr", evidence)])
    with_card, without_card = _census_of(tmp_path, card, summary)["defects"]

    assert with_card["slug"] == "en-fr"
    assert with_card["failures"][-1] == "hard sweep failure: boom"
    assert [entry["id"] for entry in with_card["digit_failures"]] == [
        "num-02",
        "time-04",
    ]
    assert without_card["slug"] == "en-lv"
    assert not without_card.get("digit_failures")


# ---------------------------------------------------------------------------
# Defect filing: the live inline script of the weekly workflow, with a stub gh
# ---------------------------------------------------------------------------


def _filing_script() -> str:
    """Extracts the "File defects" heredoc; raises when a marker is missing."""
    lines = WEEKLY_WORKFLOW.read_text(encoding="utf-8").splitlines()
    stripped = [line.strip() for line in lines]
    step = next(
        index
        for index, line in enumerate(stripped)
        if line.startswith("- name: File defects")
    )
    start = stripped.index("python3 - <<'EOF'", step) + 1
    end = stripped.index("EOF", start)
    return textwrap.dedent("\n".join(lines[start:end])) + "\n"


def _file_defects(
    tmp_path: Path, defects: List[Dict[str, Any]], open_slugs: Sequence[str] = ()
) -> List[List[str]]:
    """Runs the filing script and returns its create/comment gh calls."""
    census_path = tmp_path / "translation" / "output" / "sweep" / "defects.json"
    write_defects({"schema": DEFECTS_SCHEMA, "defects": defects}, census_path)
    before = census_path.read_bytes()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "open_slugs.json").write_text(json.dumps(open_slugs), encoding="utf-8")
    stub = bin_dir / "gh"
    stub.write_text(f"#!{sys.executable}\n{GH_STUB}", encoding="utf-8")
    stub.chmod(0o755)

    result = subprocess.run(
        [sys.executable, "-"],
        input=_filing_script(),
        cwd=tmp_path,
        env={"REPO": "owner/repo", "RUN_URL": RUN_URL, "PATH": str(bin_dir)},
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert census_path.read_bytes() == before

    log = (bin_dir / "calls.jsonl").read_text(encoding="utf-8")
    calls = [json.loads(line) for line in log.splitlines()]
    return [call for call in calls if call[:2] != ["issue", "list"]]


def _filing_defect(slug: str, failures: List[str], **extra: Any) -> Dict[str, Any]:
    return {
        "slug": slug,
        "card": f"{slug}.json",
        "bundle_sha256": "ab" * 32,
        "failures": failures,
        **extra,
    }


def _option(call: List[str], name: str) -> str:
    return call[call.index(name) + 1]


def _rendered(text: str) -> str:
    """The inert one-line form of a probe text inside the code block."""
    return json.dumps(text, ensure_ascii=False).replace("`", "\\u0060")


def _evidence_block(body: str) -> str:
    """Returns the content of the only code block, which nothing may close."""
    assert "Failing probe outputs" in body
    lines = body.split("\n")
    fences = [i for i, line in enumerate(lines) if line.startswith("```")]
    assert len(fences) == 2
    block = "\n".join(lines[fences[0] + 1 : fences[1]])
    assert "`" not in block
    return block


def _assert_fits(body: str) -> None:
    # Bytes bound characters too, so this also keeps GitHub's 65,536 limit.
    # Encoding raises on a split code point that survived as a surrogate.
    assert len(body.encode("utf-8")) < 60_000
    assert "�" not in body
    assert "sweep/defects.json" in body
    assert "PACK-ACCEPTANCE-RUNBOOK.md" in body


def test_filed_issue_and_comment_show_probe_outputs(tmp_path: Path) -> None:
    hostile = "Room 12\n```\n@someone `x` \x00 <b>"
    entries = [
        {
            "direction": "fr-en",
            "id": "num-02",
            "source": "Il coûte 12 €.",
            "output": hostile,
        },
        {"direction": "en-fr", "id": "time-04", "source": hostile, "output": ""},
    ]
    failure = 'digit preservation "38/40"'
    created, commented = _file_defects(
        tmp_path,
        [
            _filing_defect("en-es", [failure], digit_failures=entries),
            _filing_defect("en-fr", [failure], digit_failures=entries),
        ],
        open_slugs=["en-fr"],
    )

    assert created[:2] == ["issue", "create"]
    assert _option(created, "--title") == (
        "Pack acceptance defect: en-es — digit preservation '38/40'"
    )
    assert commented[:3] == ["issue", "comment", "7"]
    for call in (created, commented):
        body = _option(call, "--body")
        block = _evidence_block(body)
        for entry in entries:
            assert entry["direction"] in block
            assert entry["id"] in block
            assert _rendered(entry["source"]) in block
            assert _rendered(entry["output"]) in block
        assert "@someone" not in body.replace(block, "")
        assert f"- {failure}" in body
        assert RUN_URL in body
        _assert_fits(body)


def test_defects_without_probe_outputs_still_file(tmp_path: Path) -> None:
    missing_fetch = {
        "slug": "en-lv",
        "card": "",
        "bundle_sha256": None,
        "failures": ["published artifact not served"],
    }
    calls = _file_defects(
        tmp_path,
        [
            _filing_defect("en-es", ["chrF below the band"], digit_failures=[]),
            missing_fetch,
        ],
    )

    assert [call[:2] for call in calls] == [["issue", "create"]] * 2
    bodies = [_option(call, "--body") for call in calls]
    for body in bodies:
        assert "Failing probe outputs" not in body
        assert "```" not in body
        _assert_fits(body)
    assert "- published artifact not served" in bodies[1]
    assert "Scorecard: `not emitted`" in bodies[1]
    assert "Bundle sha256: `n/a`" in bodies[1]


@pytest.mark.parametrize(
    "filler",
    ["数", "`", "\x00"],
    ids=["multibyte", "escaped-backtick", "escaped-nul"],
)
def test_oversized_probe_outputs_are_capped(tmp_path: Path, filler: str) -> None:
    entries = [
        {
            "direction": "en-zh",
            "id": f"row-{index:03d}",
            "source": filler * 5_000,
            "output": filler * 5_000,
        }
        for index in range(80)
    ]
    # Both the failure list and the evidence are over budget at once.
    failures = ["digit preservation 0/80", "失" * 60_000]
    oversized, following = _file_defects(
        tmp_path,
        [
            _filing_defect("en-zh", failures, digit_failures=entries),
            _filing_defect("lv-en", ["chrF below the band"]),
        ],
    )

    body = _option(oversized, "--body")
    _assert_fits(body)
    assert "- digit preservation 0/80" in body
    block = _evidence_block(body)
    assert _rendered(filler * 50)[1:-1] in block
    shown = [entry["id"] for entry in entries if entry["id"] in block]
    assert shown
    assert shown == [entry["id"] for entry in entries[: len(shown)]]
    omitted = len(entries) - len(shown)
    assert omitted > 0
    assert re.search(rf"\b{omitted}\b", body), "the omitted count must be stated"
    assert "lv-en" in _option(following, "--title")


def test_oversized_failure_does_not_block_later_defects(tmp_path: Path) -> None:
    failure = 'pack does not load ("boom"): ' + "失" * 60_000
    oversized, following = _file_defects(
        tmp_path,
        [
            _filing_defect("en-es", [failure]),
            _filing_defect("en-fr", ["chrF below the band"]),
        ],
    )

    first = failure[:72].replace('"', "'")
    assert _option(oversized, "--title") == f"Pack acceptance defect: en-es — {first}"
    body = _option(oversized, "--body")
    _assert_fits(body)
    assert f"- {failure[:72]}" in body
    assert "- chrF below the band" in _option(following, "--body")

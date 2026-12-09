"""The web demo's recorded answers must still be grounded in the files they cite.

`web/src/data/demo-fallback.json` is what the UI shows when the brain API is not
reachable: three recorded answers per corpus, each with the source excerpts a
real retrieval would have returned. The excerpts are copies of repository text,
so editing a cited document leaves the demo quoting a passage that is no longer
there — and this project's whole claim is that an answer cites something real.
Nothing caught that: the excerpts are data, no test read them, and the drift is
invisible in the UI because the demo renders whatever the file says.

Found while editing docs/design.md during the 2026-12-09 clean-up: one line of
that file moved and a demo citation became fiction in the same commit.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FALLBACK = REPO_ROOT / "web" / "src" / "data" / "demo-fallback.json"


def _answers() -> list[tuple[str, str, dict]]:
    data = json.loads(FALLBACK.read_text(encoding="utf-8"))
    return [(corpus, question, answer) for corpus, body in data.items() for question, answer in body["answers"].items()]


def _ids(cases: list[tuple[str, str, dict]]) -> list[str]:
    return [f"{corpus}:{question}" for corpus, question, _ in cases]


CASES = _answers()


def test_the_fallback_offers_an_answer_for_every_prompt_it_advertises() -> None:
    data = json.loads(FALLBACK.read_text(encoding="utf-8"))
    for corpus, body in data.items():
        assert sorted(body["prompts"]) == sorted(body["answers"]), corpus


@pytest.mark.parametrize(("corpus", "question", "answer"), CASES, ids=_ids(CASES))
def test_every_excerpt_is_verbatim_in_the_file_it_names(corpus: str, question: str, answer: dict) -> None:
    """A cited file that is in this repository must really contain the quoted text."""
    for source in answer["sources"]:
        path = REPO_ROOT / source["source"]
        if not path.is_file():
            # Some corpora are seeded from outside the repository; this test can
            # only speak for the files that are in it.
            continue
        assert source["text"].strip() in path.read_text(encoding="utf-8"), (
            f"{corpus}: the recorded answer to {question!r} quotes {source['source']} as "
            f"{source['text'][:60]!r}, which that file no longer contains"
        )


@pytest.mark.parametrize(("corpus", "question", "answer"), CASES, ids=_ids(CASES))
def test_every_citation_marker_resolves_to_a_source(corpus: str, question: str, answer: dict) -> None:
    """`[2]` in a recorded answer with one source is the invalid citation this project flags."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer["answer"])}
    available = {source["n"] for source in answer["sources"]}
    assert cited <= available, f"{corpus}: {question!r} cites {sorted(cited - available)}"
    assert cited, f"{corpus}: {question!r} is a recorded answer with no citation at all"

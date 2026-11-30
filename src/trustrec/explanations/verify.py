"""LLM verification of display passages (ADR-0020).

Each displayed claim keeps candidate passages from both sides. A verifier
model rates every candidate for aspect, polarity, and product, without seeing
the labeler's polarity. Only verified passages are shown. A claim with no
verified passage on its side abstains with ``no_verified_passage``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .batch import DISPLAY_EVIDENCE, claim_side
from .judge import ASPECT_DEFINITIONS, POLARITIES

VERIFY_PROMPT_VERSION = "adr0020-passage-verify-v1"
VERIFY_PROMPT = f"""You check review passages before they are shown as evidence for a video game.

You receive one aspect, its definition, and numbered passages from reviews of one product.
For each passage decide:
- `about_aspect`: does the passage discuss this aspect as defined? Generic praise or
  complaints about the whole product ("love it", "great game", "hate it") are not about the
  aspect unless they name something the definition covers.
- `polarity`: the passage's opinion on the aspect: one of {", ".join(POLARITIES)}.
- `about_product`: does the passage describe the reviewed product, not another product?

Return one JSON object:
{{"passages": [{{"id": <id>, "about_aspect": <bool>, "polarity": <polarity>,
"about_product": <bool>}}]}}"""

VERIFY_BATCH_PROMPT_VERSION = "adr0020-passage-verify-batch-v1"
VERIFY_BATCH_PROMPT = f"""You check review passages before they are shown for video games.

You receive a JSON object with `claims`: a list of independent claims, each for a separate
video game product, with `claim_id`, `aspect`, `aspect_definition`, and numbered `passages`
from reviews of that claim's product.
For each passage in each claim decide:
- `about_aspect`: does the passage discuss that claim's aspect as defined? Generic praise or
  complaints about the whole product ("love it", "great game", "hate it") are not about the
  aspect unless they name something the definition covers.
- `polarity`: the passage's opinion on that aspect: one of {", ".join(POLARITIES)}.
- `about_product`: does the passage describe that claim's reviewed product, not another one?

Return one JSON object:
{{"claims": [{{"claim_id": <id>, "passages": [{{"id": <id>, "about_aspect": <bool>,
"polarity": <polarity>, "about_product": <bool>}}]}}]}}"""


def verify_prompt_hash() -> str:
    return hashlib.sha256(f"{VERIFY_PROMPT_VERSION}\n{VERIFY_PROMPT}".encode()).hexdigest()


def verify_batch_prompt_hash() -> str:
    """Hash the batched ADR-0020 verification prompt text and version."""

    return hashlib.sha256(
        f"{VERIFY_BATCH_PROMPT_VERSION}\n{VERIFY_BATCH_PROMPT}".encode()
    ).hexdigest()


def passage_key(aspect: str, passage: Mapping[str, Any]) -> str:
    return f"{passage['review_id']}|{aspect}|{passage['start']}|{passage['end']}"


def _extract_json_payload(content: str) -> Any:
    """Parse JSON directly, stripping markdown fences or leading prose if needed."""

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass
    stripped = content.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        inner = fence_match.group(1).strip()
        try:
            return json.loads(inner)
        except json.JSONDecodeError:
            stripped = inner
    brace = stripped.find("{")
    if brace >= 0:
        try:
            payload, _ = json.JSONDecoder().raw_decode(stripped, brace)
            return payload
        except json.JSONDecodeError:
            pass
    raise ValueError("verdicts are not JSON")


def verify_input(aspect: str, passages: Sequence[Mapping[str, Any]]) -> str:
    """Return the user message for one aspect. Labeler polarities are withheld."""

    return json.dumps(
        {
            "aspect": aspect,
            "aspect_definition": ASPECT_DEFINITIONS[aspect],
            "passages": [
                {"id": position, "text": passage["text"]}
                for position, passage in enumerate(passages)
            ],
        },
        ensure_ascii=False,
    )


def verify_batch_input(items: Sequence[tuple[str, Sequence[Mapping[str, Any]]]]) -> str:
    """Return the user message for a batch of independent (aspect, passages) claims."""

    return json.dumps(
        {
            "claims": [
                {
                    "claim_id": claim_id,
                    "aspect": aspect,
                    "aspect_definition": ASPECT_DEFINITIONS[aspect],
                    "passages": [
                        {"id": position, "text": passage["text"]}
                        for position, passage in enumerate(passages)
                    ],
                }
                for claim_id, (aspect, passages) in enumerate(items)
            ]
        },
        ensure_ascii=False,
    )


def _validate_passages(entries: Any, count: int) -> list[dict[str, Any]]:
    if not isinstance(entries, list):
        raise ValueError("verdicts have no passages list")
    by_id = {
        entry["id"]: entry
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("id"), int)
    }
    verdicts = []
    for position in range(count):
        entry = by_id.get(position)
        if entry is None or entry.get("polarity") not in POLARITIES:
            raise ValueError(f"missing or invalid verdict for passage {position}")
        verdicts.append(
            {
                "about_aspect": bool(entry.get("about_aspect")),
                "polarity": entry["polarity"],
                "about_product": bool(entry.get("about_product")),
            }
        )
    return verdicts


def parse_verdicts(content: str, count: int) -> list[dict[str, Any]]:
    """Validate a verifier response; raise ValueError when it is incomplete."""

    payload = _extract_json_payload(content)
    entries = payload.get("passages") if isinstance(payload, dict) else None
    return _validate_passages(entries, count)


def parse_batch_verdicts(
    content: str, expected_counts: Sequence[int]
) -> list[list[dict[str, Any]]]:
    """Validate a batched verifier response for multiple independent claims."""

    payload = _extract_json_payload(content)
    claim_entries = payload.get("claims") if isinstance(payload, dict) else None
    if not isinstance(claim_entries, list):
        raise ValueError("batch verdicts have no claims list")
    by_claim = {
        entry["claim_id"]: entry
        for entry in claim_entries
        if isinstance(entry, dict) and isinstance(entry.get("claim_id"), int)
    }
    results: list[list[dict[str, Any]]] = []
    for claim_id, count in enumerate(expected_counts):
        entry = by_claim.get(claim_id)
        if entry is None:
            raise ValueError(f"missing or invalid verdict for claim {claim_id}")
        results.append(_validate_passages(entry.get("passages"), count))
    return results


def select_verified(
    claim: Mapping[str, Any], verdicts: Mapping[str, Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], bool]:
    """Return the passages to show and whether the claim keeps its support.

    ``verdicts`` maps ``passage_key`` to a verdict for every candidate.
    """

    aspect = claim["aspect"]
    candidates = claim.get("candidate_evidence") or []
    positive = sum(1 for passage in candidates if passage["sentiment"] == "positive")
    negative = sum(1 for passage in candidates if passage["sentiment"] == "negative")
    side = claim_side(claim["sentiment_direction"], positive, negative)
    if side is None:
        return [], False
    opposite = "negative" if side == "positive" else "positive"

    def passing(polarity: str) -> list[dict[str, Any]]:
        chosen = []
        for passage in candidates:
            verdict = verdicts[passage_key(aspect, passage)]
            if (
                verdict["about_aspect"]
                and verdict["about_product"]
                and verdict["polarity"] == polarity
            ):
                chosen.append({**passage, "verified_polarity": verdict["polarity"]})
        return chosen

    main = passing(side)[:2]
    other = passing(opposite)[:1]
    shown = (main + other)[:DISPLAY_EVIDENCE]
    if claim["sentiment_direction"] == "conflicting":
        return shown, bool(main) and bool(other)
    return shown, bool(main)

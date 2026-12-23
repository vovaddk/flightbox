"""Render self-contained HTML pages.

Everything from a log is untrusted: Jinja escapes text, and the JSON for the charts escapes
"<" so that it cannot close its script element. A content security policy blocks any other
script and every network request, as a second line of defence.
"""

from __future__ import annotations

import base64
import hashlib
import json
from importlib import resources
from typing import Any

from jinja2 import Environment, PackageLoader, StrictUndefined
from markupsafe import Markup

from flightbox import __version__
from flightbox.fleet import History, Trend
from flightbox.report.charts import display_unit, fleet_payload, flight_payload
from flightbox.report.json_output import version_text
from flightbox.rules import ALL_CHECKS, Diagnosis, Evidence
from flightbox.thresholds import Threshold, Thresholds

VERDICTS = {
    "ground": ("critical", "Do not fly before the critical findings are cleared"),
    "inspect": ("warning", "Inspect before the next flight"),
    "ok": ("good", "No problem found by the checks that ran"),
    "unknown": ("unknown", "Nothing could be checked"),
}
FIRMWARE = {"ardupilot": "ArduPilot", "px4": "PX4"}


def _number(value: float) -> str:
    if value == int(value) and abs(value) < 1e6:
        return str(int(value))
    if abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}" if abs(value) >= 10 else f"{value:.2f}"


def _quantity(value: float, unit: str) -> str:
    if unit == "share":
        return f"{value * 100:.0f} %"
    unit = display_unit(unit)
    return _number(value) + ("" if unit in {"", "°"} else " ") + unit


def _evidence_value(evidence: Evidence) -> str:
    return _quantity(evidence.value, evidence.unit)


def _limit_value(limit: Threshold) -> str:
    return _quantity(limit.value, limit.unit)


def _clock(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}:{rest:02d}"


def trend_text(trend: Trend) -> str:
    if trend.over_limit:
        return "Over the limit on the last flight."
    if trend.worsening and trend.flights_to_limit:
        return (
            f"Getting worse. At this rate the limit is about {trend.flights_to_limit} flights away."
        )
    if trend.worsening:
        return "Getting worse, but still far from the limit."
    if len(trend.values) < 6:
        return "Not enough flights for a trend."
    return "No clear trend."


def _environment() -> Environment:
    environment = Environment(
        loader=PackageLoader("flightbox", "report"),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters.update(
        clock=_clock, evidence_value=_evidence_value, limit_value=_limit_value, trend=trend_text
    )
    return environment


def _asset(name: str) -> str:
    return resources.files("flightbox.report").joinpath(name).read_text(encoding="utf-8")


def _hash(text: str) -> str:
    digest = hashlib.sha256(text.encode()).digest()
    return f"'sha256-{base64.b64encode(digest).decode()}'"


def embed_json(payload: dict[str, Any]) -> Markup:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    escaped = text.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return Markup(escaped)  # noqa: S704  escaped for a script element above


def _render(template: str, payload: dict[str, Any], **values: Any) -> str:
    style, script = _asset("report.css"), _asset("report.js")
    policy = (
        f"default-src 'none'; style-src {_hash(style)}; script-src {_hash(script)}; "
        "base-uri 'none'; form-action 'none'"
    )
    return (
        _environment()
        .get_template(template)
        .render(
            style=Markup(style),  # noqa: S704  our own file
            script=Markup(script),  # noqa: S704  our own file
            policy=policy,
            payload=embed_json(payload),
            version=__version__,
            verdicts=VERDICTS,
            firmware_names=FIRMWARE,
            **values,
        )
    )


def render_flight(diagnosis: Diagnosis, thresholds: Thresholds) -> str:
    return _render(
        "flight.html",
        flight_payload(diagnosis, thresholds),
        d=diagnosis,
        log=diagnosis.log,
        firmware_version=version_text(diagnosis.log.firmware_version),
        check_count=len(ALL_CHECKS),
    )


def render_fleet(histories: list[History]) -> str:
    return _render("fleet.html", fleet_payload(histories), histories=histories)

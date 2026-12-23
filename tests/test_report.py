from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from flightbox.fleet import open_fleet
from flightbox.model import Event, EventKind
from flightbox.report.charts import MAX_BUCKETS, downsample
from flightbox.report.html import render_fleet, render_flight
from flightbox.report.json_output import to_dict
from flightbox.rules import Diagnosis
from flightbox.thresholds import load_thresholds
from tests import helpers as h

THRESHOLDS = load_thresholds()
EVIL = "</script><script>alert(1)</script><img src=x onerror=alert(1)>"


def _evil_diagnosis() -> Diagnosis:
    events = (
        Event(20, EventKind.MODE, "mode", EVIL),
        Event(50, EventKind.FAILSAFE, "radio", EVIL),
    )
    return h.diagnose_with(name=EVIL, events=events, notes=(EVIL,))


def _payload(page: str) -> dict[str, Any]:
    match = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.DOTALL)
    assert match
    return json.loads(match[1])


def test_text_from_the_log_cannot_become_markup() -> None:
    page = render_flight(_evil_diagnosis(), THRESHOLDS)
    assert "<script>alert" not in page
    assert "<img" not in page
    assert page.count("<script") == 2
    assert EVIL in json.dumps(_payload(page), ensure_ascii=False)


def test_names_in_the_fleet_page_are_escaped(tmp_path: Path) -> None:
    with open_fleet(tmp_path / "f.sqlite", create=True) as fleet:
        fleet.add(_evil_diagnosis(), EVIL, EVIL)
        page = render_fleet(fleet.histories(THRESHOLDS))
    assert "<script>alert" not in page
    assert page.count("<script") == 2


def test_page_is_self_contained_and_its_policy_matches() -> None:
    page = render_flight(h.diagnose_with(), THRESHOLDS)
    assert not re.search(r'(?:src|href)="(?!https://)', page)
    assert "<link" not in page
    assert "default-src &#39;none&#39;" in page
    assert ' style="' not in page  # would be blocked by the policy
    for tag in ("style", "script"):
        match = re.search(rf"<{tag}>(.*?)</{tag}>", page, re.DOTALL)
        assert match
        digest = base64.b64encode(hashlib.sha256(match[1].encode()).digest()).decode()
        assert f"&#39;sha256-{digest.replace('+', '&#43;')}&#39;" in page or digest in page


def test_payload_has_a_chart_for_every_signal() -> None:
    (group,) = _payload(render_flight(h.diagnose_with(), THRESHOLDS))["groups"]
    titles: set[str] = {c["title"] for c in group["charts"]}
    assert {"Vibration", "Cell voltage", "Motor output", "EKF test ratios", "HDOP"} <= titles


def test_downsampling_keeps_peaks_and_marks_holes() -> None:
    t = np.arange(0, 1000, 0.01)
    values = np.zeros(t.size)
    values[43_210], values[77_777] = 9.0, -5.0
    keep = (t < 300) | (t > 400)
    out_t, out_v = downsample(t[keep], values[keep])
    assert len(out_t) <= 2 * MAX_BUCKETS + 5
    assert max(v for v in out_v if v is not None) == 9
    assert min(v for v in out_v if v is not None) == -5
    (hole,) = (out_t[i] for i, v in enumerate(out_v) if v is None)
    assert 300 < hole < 400
    assert downsample(t, np.full(t.size, np.nan)) == ([], [])


def test_json_lists_findings_with_their_limits() -> None:
    output = to_dict(h.diagnose_with(motors=h.motors(0.4, 0.4, 0.48, 0.4)))
    assert output["verdict"] == "inspect"
    (finding,) = output["findings"]
    assert finding["check"] == "motors.imbalance"
    assert finding["evidence"][0]["value"] == 0.2
    assert finding["evidence"][0]["limit"]["value"] == 0.15
    assert finding["evidence"][0]["limit"]["basis"] == "estimate"
    json.dumps(output, allow_nan=False)

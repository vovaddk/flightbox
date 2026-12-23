from __future__ import annotations

import json
from pathlib import Path

import pytest

from flightbox.cli import main
from flightbox.synth.faults import Fault
from flightbox.synth.simulate import Scenario, simulate
from flightbox.synth.ulog import write_ulog


@pytest.fixture
def faulty(tmp_path: Path) -> Path:
    path = tmp_path / "faulty.ulg"
    path.write_bytes(
        write_ulog(simulate(Scenario(3, duration=120.0, faults={Fault.WEAK_MOTOR: 0.25})))
    )
    return path


def test_analyze_writes_both_outputs(faulty: Path, tmp_path: Path) -> None:
    page, data = tmp_path / "r.html", tmp_path / "r.json"
    assert main(["analyze", str(faulty), "--html", str(page), "--json", str(data)]) == 0
    assert "Uneven motor load" in page.read_text(encoding="utf-8")
    assert json.loads(data.read_text(encoding="utf-8"))["verdict"] == "inspect"


def test_json_on_standard_output_is_pure(faulty: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["analyze", str(faulty), "--json", "-"]) == 0
    assert json.loads(capsys.readouterr().out)["findings"][0]["check"] == "motors.imbalance"


def test_fail_on_sets_the_exit_code(faulty: Path) -> None:
    assert main(["analyze", str(faulty), "--fail-on", "warning"]) == 1
    assert main(["analyze", str(faulty), "--fail-on", "critical"]) == 0


def test_errors_are_one_line_with_exit_code_2(
    faulty: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cut = tmp_path / "cut.ulg"
    cut.write_bytes(faulty.read_bytes()[:50_000])
    assert main(["analyze", str(cut)]) == 2
    error = capsys.readouterr().err
    assert error.startswith("flightbox: cut.ulg: the log is truncated")
    assert "--allow-damaged" in error
    assert error.count("\n") == 1
    assert main(["analyze", str(faulty), "--html", str(tmp_path / "no" / "r.html")]) == 2


def test_fleet_commands(faulty: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = ["--db", str(tmp_path / "f.sqlite")]
    bad = tmp_path / "bad.ulg"
    bad.write_bytes(b"nothing")
    add = ["fleet", "add", str(bad), str(faulty), "--airframe", "A", "--battery", "P", *db]
    assert main(add) == 2  # the good file is stored all the same
    assert "faulty.ulg: added" in capsys.readouterr().out
    assert main(["fleet", "show", *db]) == 0
    assert "battery P: 1 flights" in capsys.readouterr().out
    page = tmp_path / "fleet.html"
    assert main(["fleet", "report", "--html", str(page), *db]) == 0
    assert "Airframe A" in page.read_text(encoding="utf-8")
    assert main(["fleet", "show", "--db", str(tmp_path / "missing.sqlite")]) == 2


def test_demo(tmp_path: Path) -> None:
    assert main(["demo", str(tmp_path / "demo")]) == 0
    names = {p.name for p in (tmp_path / "demo").iterdir()}
    assert {"demo-weak-motor.html", "demo-many-faults.html", "fleet.html"} <= names

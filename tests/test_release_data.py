from __future__ import annotations

import csv
import math
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "main5_lambda0"
SYSTEM_SLUGS = ("fese_fevac", "fese_sevac", "fese_cu", "fete_fevac", "fete_tevac")
LATEST_PRODUCTION = {
    "FeSe Fe vacancy": (
        -1.2162309679687553,
        -1.2320970452037727,
        0.015866077235012988,
        -1.3574335953650092,
        1.1933807036066498e-4,
    ),
    "FeSe Se vacancy": (
        -5.99392808377263,
        -6.030873638565026,
        0.03694555479240336,
        -1.4573806202169521,
        1.2812486120247627e-4,
    ),
    "FeSe Cu substitution": (
        -1.3524782256375545,
        -1.2906690942600108,
        -0.061809131377543736,
        -0.41103816087115774,
        3.6136206684770096e-5,
    ),
    "FeTe Fe vacancy": (
        -6.361545688903817,
        -6.336803381827849,
        -0.024742307075984016,
        -4.902083925040699,
        3.8836057240005127e-4,
    ),
    "FeTe Te vacancy": (
        -8.552291491263617,
        -8.598909418878975,
        0.04661792761538486,
        -4.852378644467251,
        3.844227427932991e-4,
    ),
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_release_data_index_and_checksums_are_current() -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "release_data_index.py")],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "19 CSV records" in completed.stdout


def test_release_data_has_no_private_absolute_paths() -> None:
    forbidden = ("/public/home/", "shihaozhe", "file://")
    for path in DATA.rglob("*"):
        if path.is_file() and path.suffix in {".csv", ".md"}:
            text = path.read_text(encoding="utf-8")
            assert not any(token in text for token in forbidden), path


@pytest.mark.parametrize("slug", SYSTEM_SLUGS)
def test_symmetric_nambu_dos_contract(slug: str) -> None:
    path = DATA / "dos" / f"{slug}_four_case_legacy_symmetric_nambu_dos.csv"
    rows = read_rows(path)
    assert len(rows) == 2001
    columns = list(rows[0])
    assert len(columns) == 6
    energies = [float(row["energy_eV"]) for row in rows]
    assert energies[0] == pytest.approx(-1.0, rel=0.0, abs=1.0e-14)
    assert energies[-1] == pytest.approx(1.0, rel=0.0, abs=1.0e-14)
    for left, right in zip(rows, reversed(rows)):
        assert float(left["energy_eV"]) == pytest.approx(
            -float(right["energy_eV"]), rel=0.0, abs=1.0e-14
        )
        for column in columns[2:]:
            assert float(left[column]) == pytest.approx(
                float(right[column]), rel=0.0, abs=1.0e-12
            )


@pytest.mark.parametrize("slug", SYSTEM_SLUGS)
def test_cutoff_energy_components_close(slug: str) -> None:
    path = DATA / "cutoff" / f"{slug}_cutoff_qp_ct_upin_curves_to_1eV.csv"
    rows = read_rows(path)
    assert len(rows) == 21
    assert sum(row["target_count"] == "5200" for row in rows) == 1
    for row in rows:
        qp = float(row["U_qp_meV"])
        counterterm = float(row["U_ct_meV"])
        total = float(row["U_pin_meV"])
        assert float(row["U_cond_meV"]) == counterterm
        assert total == pytest.approx(qp + counterterm, rel=0.0, abs=2.0e-12)
        assert math.isfinite(total)


def test_latest_five_system_production_results() -> None:
    path = DATA / "impurity_gap_suppression" / "main5_impurity_gap_suppression.csv"
    production = {
        row["System"]: row
        for row in read_rows(path)
        if row["s_a_mode"] == "production_impurity_suppressed"
    }
    assert set(production) == set(LATEST_PRODUCTION)
    for system, expected in LATEST_PRODUCTION.items():
        row = production[system]
        observed = (
            float(row["U_pin_meV"]),
            float(row["U_pin_qp_meV"]),
            float(row["U_pin_ct_meV"]),
            float(row["U33_22_total_meV"]),
            float(row["f_p_loc_N_per_m"]),
        )
        assert observed == pytest.approx(expected, rel=0.0, abs=1.0e-14)
        assert observed[0] == pytest.approx(
            observed[1] + observed[2], rel=0.0, abs=1.0e-12
        )


def test_source_validations_are_passed() -> None:
    rows = read_rows(DATA / "validation_summary.csv")
    assert len(rows) == 5
    assert {row["system_slug"] for row in rows} == set(SYSTEM_SLUGS)
    assert all(row["status"] == "passed" for row in rows)
    assert all(row["production_use_allowed"] == "true" for row in rows)

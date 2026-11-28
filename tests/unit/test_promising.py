from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from solo import cli
from solo.config import SoloConfig
from solo.report import (
    PROMISING_COLUMNS,
    candidate_sentence,
    noise_columns,
    promising_candidates,
)
from solo.stages.s4_vetting.tier0 import RJUP_PER_RSUN

STRICT = (
    "variability",
    "bkg_excursion",
    "sap_concordance",
    "dump_jitter",
    "codip",
    "flux_recovery",
    "asteroid",
    "known_object",
)
TOLERATED = (
    "secondary",
    "systematics_window",
    "flare_artifact",
    "centroid",
    "pixel_blur",
    "periodic_wave",
)
CLEAN = {f"status_{test}": "pass" for test in (*STRICT, *TOLERATED, "neighbours")}


def make_row(event_id: str = "100-S002-01", **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "event_id": event_id,
        "tic_id": int(event_id.split("-")[0]),
        "t0": 1360.25,
        "duration_h": 5.2,
        "depth_ppm": 1500.0,
        "snr_emp": 12.0,
        "tmag": 9.5,
        "radius_rsun": 1.0,
        "verdict": "survivor",
        "spoc_tce": False,
        "toi_at_time": False,
        "qlp_public": False,
        "partial": False,
        "gap_adjacent": False,
        "periodic_would_detect": False,
        "l1_trap_ingress_frac": 0.2,
        "l1_dbic_u_v": -5.0,
        "psf_min_required_depth": 0.8,
        **CLEAN,
    }
    row.update(overrides)
    return row


def table(*rows: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def test_a_clean_new_survivor_is_promising_and_described_in_plain_english(
    cfg: SoloConfig,
) -> None:
    result = promising_candidates(table(make_row()), cfg)
    assert list(result.columns) == list(PROMISING_COLUMNS)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["rank"] == 1 and row["event_id"] == "100-S002-01"
    text = row["description"]
    assert text.startswith("TIC 100: a 5.2-hour dip of 1,500 ppm at BTJD 1360.25")
    assert "signal-to-noise 12" in text and "NASA's pipeline did not flag it." in text
    assert "No caveats from the automatic checks." in text
    assert "Earth radii" in text


@pytest.mark.parametrize(
    "overrides",
    [
        {"verdict": "known"},
        {"verdict": "rejected"},
        {"spoc_tce": True},
        {"toi_at_time": True},
        {"qlp_public": True},
        {"snr_emp": 7.9},
        {"status_systematics_window": "fail"},
        {"status_flare_artifact": "fail"},
        {"status_centroid": "fail"},
        {"status_asteroid": "fail"},
        {"status_variability": "fail"},
        {"status_variability": "uncertain"},
        {"status_bkg_excursion": "uncertain"},
        {"status_sap_concordance": "uncertain"},
        {"status_secondary": "fail"},
        {"l1_trap_ingress_frac": 0.35},
        {"l1_dbic_u_v": 12.0},
        {"radius_rsun": None},
    ],
)
def test_events_that_fail_any_condition_are_not_promising(
    cfg: SoloConfig, overrides: dict[str, Any]
) -> None:
    assert promising_candidates(table(make_row(**overrides)), cfg).empty


def test_an_uncertain_secondary_check_does_not_exclude_a_lead(cfg: SoloConfig) -> None:
    result = promising_candidates(table(make_row(status_secondary="uncertain")), cfg)
    assert len(result) == 1


def test_the_signal_to_noise_margin_sits_above_the_search_threshold(cfg: SoloConfig) -> None:
    edge = cfg.search.snr_threshold + 1.0
    assert len(promising_candidates(table(make_row(snr_emp=edge)), cfg)) == 1
    assert promising_candidates(table(make_row(snr_emp=edge - 0.01)), cfg).empty


@pytest.mark.parametrize("test", STRICT)
@pytest.mark.parametrize("status", ["not_run", "uncertain", "fail", "", None])
def test_the_strict_checks_must_have_passed(cfg: SoloConfig, test: str, status: str | None) -> None:
    row = make_row(**{f"status_{test}": status})
    assert promising_candidates(table(row), cfg).empty


@pytest.mark.parametrize("test", STRICT)
def test_a_strict_check_that_was_never_recorded_excludes_the_event(
    cfg: SoloConfig, test: str
) -> None:
    row = make_row()
    del row[f"status_{test}"]
    assert promising_candidates(table(row), cfg).empty


@pytest.mark.parametrize("test", TOLERATED)
@pytest.mark.parametrize("status", ["pass", "not_run", "uncertain", "", None])
def test_the_tolerated_checks_only_exclude_an_event_when_they_fail(
    cfg: SoloConfig, test: str, status: str | None
) -> None:
    row = make_row(**{f"status_{test}": status})
    assert len(promising_candidates(table(row), cfg)) == 1


@pytest.mark.parametrize("test", TOLERATED)
def test_a_tolerated_check_that_was_never_recorded_does_not_exclude_the_event(
    cfg: SoloConfig, test: str
) -> None:
    row = make_row()
    del row[f"status_{test}"]
    assert len(promising_candidates(table(row), cfg)) == 1


@pytest.mark.parametrize("status", ["pass", "uncertain", "fail", "not_run", ""])
def test_the_neighbour_check_and_the_old_shape_and_radius_statuses_are_not_gates(
    cfg: SoloConfig, status: str
) -> None:
    row = make_row(status_neighbours=status, status_shape=status, status_depth_radius=status)
    assert len(promising_candidates(table(row), cfg)) == 1


@pytest.mark.parametrize(
    ("overrides", "kept"),
    [
        ({"l1_trap_ingress_frac": 0.30}, True),
        ({"l1_trap_ingress_frac": 0.3001}, False),
        ({"l1_dbic_u_v": 10.0}, True),
        ({"l1_dbic_u_v": 10.01}, False),
        ({"l1_dbic_u_v": -400.0}, True),
        ({"l1_trap_ingress_frac": None}, False),
        ({"l1_trap_ingress_frac": float("nan")}, False),
        ({"l1_dbic_u_v": None}, False),
        ({"l1_dbic_u_v": float("nan")}, False),
        ({"l1_dbic_u_v": float("inf")}, False),
    ],
)
def test_the_dip_must_be_flat_bottomed(
    cfg: SoloConfig, overrides: dict[str, Any], kept: bool
) -> None:
    assert (len(promising_candidates(table(make_row(**overrides)), cfg)) == 1) is kept


def depth_for_radius(rjup: float, radius_rsun: float = 1.0) -> float:
    return (rjup / (radius_rsun * RJUP_PER_RSUN)) ** 2 * 1.0e6


@pytest.mark.parametrize(
    ("rjup", "radius_rsun", "kept"),
    [
        (1.99, 1.0, True),
        (2.0 - 1e-6, 1.0, True),
        (2.01, 1.0, False),
        (1.99, 0.4, True),
        (2.05, 3.0, False),
    ],
)
def test_the_minimum_planet_radius_may_reach_two_jupiter_radii(
    cfg: SoloConfig, rjup: float, radius_rsun: float, kept: bool
) -> None:
    row = make_row(depth_ppm=depth_for_radius(rjup, radius_rsun), radius_rsun=radius_rsun)
    assert (len(promising_candidates(table(row), cfg)) == 1) is kept


@pytest.mark.parametrize("radius", [None, float("nan"), 0.0, -1.0])
def test_an_unknown_or_impossible_stellar_radius_cannot_become_a_lead(
    cfg: SoloConfig, radius: float | None
) -> None:
    assert promising_candidates(table(make_row(radius_rsun=radius)), cfg).empty


@pytest.mark.parametrize(
    ("overrides", "grade"),
    [
        ({"status_centroid": "pass", "psf_min_required_depth": 0.01}, "A"),
        ({"status_centroid": "uncertain", "psf_min_required_depth": 0.51}, "A"),
        ({"status_centroid": "not_run", "psf_min_required_depth": 0.51}, "A"),
        ({"status_centroid": "uncertain", "psf_min_required_depth": 0.5}, "B"),
        ({"status_centroid": "not_run", "psf_min_required_depth": 0.2}, "B"),
        ({"status_centroid": "not_run", "psf_min_required_depth": None}, "B"),
        ({"status_centroid": "not_run", "psf_min_required_depth": float("nan")}, "B"),
        ({"status_centroid": "not_run", "status_neighbours": "uncertain"}, "A"),
        ({"status_centroid": "not_run", "status_neighbours": "not_run"}, "B"),
        (
            {"status_centroid": "not_run", "status_neighbours": "", "psf_min_required_depth": None},
            "B",
        ),
        ({"status_centroid": "pass", "status_neighbours": "not_run"}, "A"),
    ],
)
def test_the_grade_is_a_when_the_pixels_or_the_neighbour_geometry_clear_a_blend(
    cfg: SoloConfig, overrides: dict[str, Any], grade: str
) -> None:
    result = promising_candidates(table(make_row(**overrides)), cfg)
    assert list(result["grade"]) == [grade]


def test_the_grade_and_its_metrics_are_columns_and_the_description_says_it_in_words(
    cfg: SoloConfig,
) -> None:
    result = promising_candidates(
        table(
            make_row("101-S002-01", status_centroid="pass"),
            make_row(
                "102-S002-01", status_centroid="not_run", psf_min_required_depth=0.1, snr_emp=11.0
            ),
        ),
        cfg,
    )
    first, second = result.iloc[0], result.iloc[1]
    assert first["grade"] == "A" and second["grade"] == "B"
    assert first["trap_ingress_frac"] == 0.2 and first["dbic_u_v"] == -5.0
    assert second["psf_min_required_depth"] == pytest.approx(0.1)
    assert first["centroid"] == "pass" and second["centroid"] == "not_run"
    assert "Grade A" in first["description"] and "unlikely" in first["description"]
    assert "Grade B" in second["description"] and "not been ruled out" in second["description"]
    assert "pixel check was not run" in second["caveats"]
    assert "pixel check" not in first["caveats"]


def test_uncertain_tolerated_checks_become_caveats(cfg: SoloConfig) -> None:
    row = make_row(
        status_centroid="uncertain",
        status_systematics_window="uncertain",
        status_flare_artifact="uncertain",
    )
    caveats = promising_candidates(table(row), cfg).iloc[0]["caveats"]
    assert "pixel check was not clear" in caveats
    assert "data dump" in caveats and "flare" in caveats


def test_an_event_with_every_check_passed_has_no_check_caveats(cfg: SoloConfig) -> None:
    result = promising_candidates(table(make_row()), cfg)
    assert len(result) == 1
    assert result.iloc[0]["caveats"] == ""
    assert "No caveats from the automatic checks." in result.iloc[0]["description"]


def test_data_gaps_and_periodic_detectability_are_reported_as_caveats(cfg: SoloConfig) -> None:
    result = promising_candidates(
        table(
            make_row("101-S002-01", partial=True),
            make_row("102-S002-01", gap_adjacent=True),
            make_row("103-S002-01", periodic_would_detect=True),
        ),
        cfg,
    )
    by_id = dict(zip(result["event_id"], result["caveats"], strict=True))
    assert by_id["101-S002-01"] == "partly covered by a data gap"
    assert by_id["102-S002-01"] == "close to a data gap"
    assert by_id["103-S002-01"] == "a periodic search might also see it"


def test_results_are_ranked_by_signal_to_noise(cfg: SoloConfig) -> None:
    result = promising_candidates(
        table(
            make_row("101-S002-01", snr_emp=9.0),
            make_row("102-S002-01", snr_emp=15.0),
            make_row("103-S002-01", snr_emp=11.0),
        ),
        cfg,
    )
    assert list(result["event_id"]) == ["102-S002-01", "103-S002-01", "101-S002-01"]
    assert list(result["rank"]) == [1, 2, 3]


def test_an_empty_or_fully_rejected_table_gives_an_empty_result(cfg: SoloConfig) -> None:
    assert list(promising_candidates(pd.DataFrame(), cfg).columns) == list(PROMISING_COLUMNS)
    assert promising_candidates(table(make_row(verdict="rejected")), cfg).empty


def test_radius_is_a_minimum_from_the_depth_and_stellar_radius() -> None:
    small = {**make_row(), "rp_min_rjup": 0.2, "rp_min_rearth": 2.2, "caveats": ""}
    assert "at least about 2.2 Earth radii" in candidate_sentence(small)
    large = {**make_row(), "rp_min_rjup": 1.2, "rp_min_rearth": 13.0, "caveats": ""}
    assert "at least about 1.2 Jupiter radii" in candidate_sentence(large)
    unknown = {**make_row(), "rp_min_rjup": None, "rp_min_rearth": None, "caveats": ""}
    assert "planet" not in candidate_sentence(unknown)


def test_radius_values_follow_the_stellar_radius(cfg: SoloConfig) -> None:
    result = promising_candidates(
        table(
            make_row(depth_ppm=10000.0, radius_rsun=1.0), make_row("101-S002-01", radius_rsun=None)
        ),
        cfg,
    )
    first = result[result["event_id"] == "100-S002-01"].iloc[0]
    assert first["rp_min_rjup"] == pytest.approx(0.1 * 9.731, rel=1e-3)
    assert first["rp_min_rearth"] == pytest.approx(0.1 * 109.08, rel=1e-3)
    assert "101-S002-01" not in set(result["event_id"])


def test_the_terminal_says_plainly_when_nothing_is_promising(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli._print_promising({"vetted": True, "n_promising": 0, "promising": []})
    out = " ".join(capsys.readouterr().out.split())
    assert "Promising candidates: none." in out


def test_the_terminal_lists_leads_and_warns_they_are_not_discoveries(
    capsys: pytest.CaptureFixture[str],
) -> None:
    items = [{"rank": i, "description": f"TIC {i}: lead number {i}."} for i in range(1, 8)]
    cli._print_promising({"vetted": True, "n_promising": 7, "promising": items})
    out = " ".join(capsys.readouterr().out.split())
    assert "Promising candidates: 7." in out and "leads, not discoveries" in out
    assert "5. TIC 5: lead number 5." in out and "TIC 6" not in out
    assert "and 2 more in promising.csv" in out


def test_the_terminal_stays_quiet_before_vetting(capsys: pytest.CaptureFixture[str]) -> None:
    cli._print_promising({"vetted": False})
    assert capsys.readouterr().out == ""


def test_an_event_that_does_not_stand_out_of_its_stars_own_noise_is_not_promising(
    cfg: SoloConfig,
) -> None:
    assert promising_candidates(table(make_row(snr_emp=24.0, star_noise_snr=77.8)), cfg).empty
    assert promising_candidates(table(make_row(snr_emp=12.0, star_noise_snr=9.7)), cfg).empty
    assert len(promising_candidates(table(make_row(snr_emp=12.0, star_noise_snr=9.5)), cfg)) == 1
    assert len(promising_candidates(table(make_row(snr_emp=12.0, star_noise_snr=0.0)), cfg)) == 1


def test_a_big_opposite_sign_excursion_right_next_to_the_event_excludes_it(
    cfg: SoloConfig,
) -> None:
    assert promising_candidates(table(make_row(snr_emp=24.0, nearby_bump_snr=20.0)), cfg).empty
    assert promising_candidates(table(make_row(snr_emp=24.0, nearby_bump_snr=12.0)), cfg).empty
    assert len(promising_candidates(table(make_row(snr_emp=24.0, nearby_bump_snr=11.0)), cfg)) == 1


def test_noise_columns_find_each_stars_flipped_peaks_and_the_nearby_one() -> None:
    events = pd.DataFrame({"tic_id": [1, 2, 3], "t0": [1360.0, 1370.0, 1380.0]})
    inverted = pd.DataFrame(
        {
            "tic_id": [1, 1, 2],
            "t0": [1360.2, 1375.0, 1360.0],
            "snr_emp": [30.0, 8.0, 15.0],
        }
    )
    out = noise_columns(events, inverted)
    assert list(out["star_noise_snr"]) == [30.0, 15.0, 0.0]
    assert list(out["nearby_bump_snr"]) == [30.0, 0.0, 0.0]
    assert list(noise_columns(events, None)["star_noise_snr"]) == [0.0, 0.0, 0.0]

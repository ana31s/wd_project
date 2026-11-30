from dataclasses import replace

import numpy as np
import pytest

from src.config import PSGConfig
from src.models.psg_labels import EventAnnotation, PSGLabels, StageInterval


def test_stage_exclusion_unknown_and_grouping():
    labels = PSGLabels([0, 1, 2, 3, 4], ["P", "W", "N1", "R", "Missing"],
                       storage_sampling_rate=1)
    assert [item.stage for item in labels.get_valid_intervals()] == ["W", "N1", "R", "Missing"]
    assert [item.stage for item in labels.get_stage_intervals("NREM")] == ["N1"]
    assert [item.stage for item in labels.get_stage_intervals("REM")] == ["R"]
    assert labels.get_stage(1) == "W"
    assert labels.get_stage_for_window(1, 2) == "W"
    exclude_wake = PSGConfig(excluded_stages={"P", "W"})
    assert labels.get_stage_for_window(1, 2, exclude_wake) is None
    assert labels.get_stage(4) == "Missing"
    assert labels.get_stage_for_window(4, 5) is None
    assert labels.get_stage_for_window(4, 5, PSGConfig(unknown_stage_policy="allow")) == "Missing"
    assert labels.get_stage_for_window(1, 1) is None
    assert labels.get_stage(5) is None


def test_explicit_boundaries_and_transition_policies():
    labels = PSGLabels.from_intervals([
        StageInterval(2.5, 3.5, "P"), StageInterval(3.5, 7.5, "N2"),
        StageInterval(7.5, 8.5, "R"), StageInterval(10, 11, "R"),
    ])
    assert labels.get_stage_for_window(4, 8) is None
    majority = PSGConfig(transition_policy="majority_stage")
    assert labels.get_stage_for_window(4, 8, majority) == "N2"
    assert labels.get_stage_for_window(3, 7, majority) is None
    assert labels.get_stage_for_window(7, 8, majority) is None
    assert labels.get_stage_for_window(4, 8, replace(majority, transition_policy="allow_mixed")) == "Mixed"
    assert labels.get_stage_for_window(8, 11, majority) is None
    with pytest.raises(ValueError, match="known constant origin"):
        labels.epoch_bounds(8)
    assert labels.epoch_bounds(32.5, PSGConfig(epoch_origin_seconds=2.5)) == (32.5, 62.5)
    assert labels.epoch_bounds(0, PSGConfig(epoch_origin_seconds=2.5)) == (-27.5, 2.5)
    with pytest.raises(ValueError, match="non-overlapping"):
        PSGLabels.from_intervals([StageInterval(0, 4, "W"), StageInterval(3, 5, "R")])


def test_epoch_bounds_and_membership_use_configured_origin():
    timestamps = list(range(10, 70))
    labels = PSGLabels(
        timestamps, ["N2"] * len(timestamps), storage_sampling_rate=1,
        config=PSGConfig(epoch_origin_seconds=10),
    )
    assert labels.epoch_bounds(10) == (10, 40)
    assert labels.epoch_bounds(40) == (40, 70)
    assert labels.get_epoch_index(39.9) == 0
    assert labels.get_epoch_index(40) == 1
    assert labels.get_epoch_stage(15) == "N2"
    assert labels.get_epoch_stage(45) == "N2"


@pytest.mark.parametrize("origin", [float("nan"), float("inf"), "10", True])
def test_psg_config_rejects_invalid_epoch_origins(origin):
    with pytest.raises(ValueError, match="epoch_origin_seconds"):
        PSGConfig(epoch_origin_seconds=origin)


def test_explicit_epoch_intervals_support_inconsistent_alignment():
    labels = PSGLabels.from_epoch_intervals([
        StageInterval(2.5, 32.5, "N2"),
        StageInterval(32.5, 62.5, "N2"),
        StageInterval(64, 94, "R"),
    ])
    assert labels.epoch_bounds(3) == (2.5, 32.5)
    assert labels.get_epoch_index(40) == 1
    assert labels.get_epoch_index(63) is None
    assert labels.get_epoch_stage(40) == "N2"
    assert labels.epoch_bounds(70) == (64, 94)
    with pytest.raises(ValueError, match="explicitly supplied"):
        labels.epoch_bounds(63)


def test_blank_annotation_remains_in_source_samples():
    labels = PSGLabels([0, 1], ["", "Missing"], storage_sampling_rate=1)
    assert labels.stages.tolist() == ["", "Missing"]
    assert labels.get_stages(0, 2) == (StageInterval(0, 2, "Missing"),)


def test_event_annotations_validate_sample_level_flags_and_are_read_only():
    annotation = EventAnnotation("Hypopnea", [0, 1, 2], [0, 1, np.nan])
    assert annotation.values[1] == 1
    with pytest.raises(ValueError):
        annotation.values[0] = 1
    with pytest.raises(ValueError):
        annotation.timestamps[0] = 2
    for timestamps, values in [
        ([0, 1], [1]),
        ([0, 0], [0, 1]),
        ([0, np.inf], [0, 1]),
        (["0", "1"], [0, 1]),
        ([0, 1], [0, 2]),
        ([0, 1], [0, "event"]),
    ]:
        with pytest.raises(ValueError):
            EventAnnotation("Hypopnea", timestamps, values)

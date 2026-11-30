import numpy as np
import pandas as pd
import pytest

from src.config import DataConfig
from src.io.patient_repository import PatientRepository
from src.models.psg_labels import PSGLabels, StageInterval


def test_lazy_selected_interval_and_batch_read(synthetic_data, monkeypatch):
    config, _ = synthetic_data
    reads = []
    read_csv = pd.read_csv

    def spy(*args, **kwargs):
        reads.append((kwargs["usecols"], kwargs["chunksize"]))
        return read_csv(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    repository = PatientRepository(config)
    assert repository.get_patient_ids() == ("synthetic",)
    patient = repository.get_patient("synthetic")
    assert patient.info.age == 36
    assert patient.info.sex == "F"
    assert patient.info.bmi is None
    assert patient.info.ahi == 15
    assert patient.info.oahi == 4
    assert patient.info.medical_history == "history, as entered"
    assert patient.info.additional_metadata["Mean_SaO2"] == "95"
    recording = patient.recording
    assert set(recording.get_available_signals()) == {"ACC", "BVP", "EDA", "HR", "IBI", "TEMP"}
    assert reads == []

    eda = recording.get_signal_interval("EDA", 12.139081789012345, 12.170331789012345)
    assert reads == [(["TIMESTAMP", "EDA"], 2)]
    np.testing.assert_array_equal(eda.timestamps, [12.139081789012345, 12.154706789012345])
    np.testing.assert_array_equal(eda.values, [1, np.nan])
    signals = recording.get_signals(["ACC", "IBI", "HR"], interval=(12.12, 12.16))
    assert reads[1:] == [(["TIMESTAMP", "ACC_X", "ACC_Y", "ACC_Z", "IBI", "HR"], 2)]
    np.testing.assert_array_equal(signals["ACC"].values, [[1, 2, 3]] * 3)
    np.testing.assert_array_equal(signals["IBI"].values, [820] * 3)
    np.testing.assert_array_equal(signals["HR"].values, [73] * 3)
    assert signals["IBI"].representation == "grid_aligned"
    assert signals["IBI"].original_sampling_rate is None
    assert signals["HR"].original_sampling_rate == 1
    recording.release()
    np.testing.assert_array_equal(eda.values, [1, np.nan])


def test_lazy_annotations_and_source_event_names(synthetic_data):
    config, _ = synthetic_data
    recording = PatientRepository(config).get_patient("synthetic").recording
    assert recording.psg_labels.epoch_bounds(20) == (12.5, 42.5)
    assert recording.psg_labels.get_stage(12.185956789012345) == "Missing"
    assert recording.psg_labels.get_stage(12.9) is None
    assert recording.get_stage_intervals("W")[0].start == 12.139081789012345
    annotations = recording.respiratory_events
    assert set(annotations) == {"Hypopnea", "Multiple_Events", "Mixed_Apnea"}
    np.testing.assert_array_equal(annotations["Hypopnea"].values, [0, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(annotations["Multiple_Events"].values, [0, 0, 1, 0, 0, 0])


def test_annotation_caching_and_release(synthetic_data, monkeypatch):
    config, _ = synthetic_data
    reads = []
    read_csv = pd.read_csv

    def spy(*args, **kwargs):
        reads.append(tuple(kwargs["usecols"]))
        return read_csv(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    recording = PatientRepository(config).get_patient("synthetic").recording
    first_labels = recording.psg_labels
    assert recording.psg_labels is first_labels
    first_events = recording.respiratory_events
    assert recording.respiratory_events is first_events
    assert len(reads) == 2

    recording.release()
    assert recording.psg_labels is not first_labels
    assert recording.respiratory_events is not first_events
    assert len(reads) == 4


@pytest.mark.parametrize("origin", [float("nan"), float("inf"), "12.5", True, None])
def test_invalid_epoch_origins_are_rejected(origin):
    with pytest.raises(ValueError, match="finite number"):
        DataConfig(epoch_origins={"synthetic": origin})


def test_epoch_origin_participant_id_is_filename_safe():
    assert DataConfig(epoch_origins={"synthetic": 12.5}).epoch_origins["synthetic"] == 12.5
    with pytest.raises(ValueError, match="participant ID"):
        DataConfig(epoch_origins={"../synthetic": 12.5})


def test_repository_rejects_negative_and_preserves_missing_ahi(synthetic_data):
    config, _ = synthetic_data
    metadata = config.participant_info_path
    metadata.write_text("SID,AHI\nsynthetic,-1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="AHI must be nonnegative"):
        PatientRepository(config)

    metadata.write_text("SID,AHI\nsynthetic,\n", encoding="utf-8")
    patient = PatientRepository(config).get_patient("synthetic")
    assert patient.info.ahi is None
    assert patient.info.classify_ahi() is None


def test_repository_accepts_explicit_epoch_intervals(synthetic_data):
    config, _ = synthetic_data
    labels = PSGLabels.from_epoch_intervals([
        StageInterval(12.5, 42.5, "N2"),
        StageInterval(42.5, 72.5, "R"),
    ])
    recording = PatientRepository(config).get_patient(
        "synthetic", psg_labels=labels
    ).recording
    assert recording.psg_labels is labels
    assert recording.psg_labels.epoch_bounds(50) == (42.5, 72.5)
    recording.release()
    assert recording.psg_labels is labels


def test_missing_and_corrupt_recordings(synthetic_data):
    config, path = synthetic_data
    repository = PatientRepository(config)
    with pytest.raises(KeyError, match="Unknown participant"):
        repository.get_patient("unknown")
    with pytest.raises(FileNotFoundError):
        repository.get_patient("no_recording")
    path.write_text("wrong_header,EDA\n0,2\n")
    with pytest.raises(ValueError, match="TIMESTAMP"):
        repository.get_patient("synthetic")
    path.write_text("TIMESTAMP,EDA\n0,1\n1,2\n0.5,3\n")
    with pytest.raises(ValueError, match="chunk boundaries"):
        repository.get_patient("synthetic").recording.get_signal("EDA")
    path.write_text("TIMESTAMP,EDA,BVP\n0,1,broken\n")
    recording = repository.get_patient("synthetic").recording
    np.testing.assert_array_equal(recording.get_signal("EDA").values, [1])
    with pytest.raises(ValueError, match=path.name):
        recording.get_signal("BVP")


def test_duplicate_participant_ids(synthetic_data):
    config, _ = synthetic_data
    with config.participant_info_path.open("a") as stream:
        stream.write("synthetic,,,,,,\n")
    with pytest.raises(ValueError, match="duplicate SID"):
        PatientRepository(config)

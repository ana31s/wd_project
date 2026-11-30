import numpy as np
import pytest

from src.config import AHIClassificationConfig
from src.models.patient_info import PatientInfo
from src.models.signals import ACCSignal, BVPSignal, EDASignal, HRSignal, IBISignal, TemperatureSignal


@pytest.mark.parametrize(
    "signal_type,rate,unit",
    [(BVPSignal, 64, "arbitrary"), (EDASignal, 4, "µS"), (TemperatureSignal, 4, "°C"),
     (HRSignal, 1, "bpm"), (IBISignal, None, "ms")],
)
def test_scalar_signal_contract(signal_type, rate, unit):
    signal = signal_type([2, 3, 5], [7, np.nan, 9], metadata={"nested": {"key": "source"}})
    assert signal.n_samples == 3
    assert signal.duration == 3
    assert signal.original_sampling_rate == rate
    assert signal.storage_sampling_rate == 64
    assert signal.unit == unit
    subset = signal.get_interval(3, 5)
    assert type(subset) is signal_type
    np.testing.assert_array_equal(subset.timestamps, [3])
    assert np.isnan(subset.values[0])
    copied = signal.copy()
    copied.values[0] = -1
    copied.metadata["nested"]["key"] = "changed"
    assert signal.values[0] == 7
    assert signal.metadata["nested"]["key"] == "source"


def test_acc_and_invalid_construction():
    signal = ACCSignal([0, 1], [[1, 2, 3], [4, 5, 6]])
    assert signal.get_interval(1, 2).values.shape == (1, 3)
    assert signal.get_interval(2, 2).values.shape == (0, 3)
    for times, values in [([1, 1], [2, 3]), ([2, 1], [2, 3]), ([np.nan], [2]),
                          ([0], ["two"]), ([0], [1, 2])]:
        with pytest.raises(ValueError):
            EDASignal(times, values)
    with pytest.raises(ValueError):
        ACCSignal([0], [[1, 2]])


@pytest.mark.parametrize("ahi,category", [(None, None), (4.99, "low"), (5, "moderate"),
                                          (14.99, "moderate"), (15, "high")])
def test_ahi_boundaries(ahi, category):
    assert PatientInfo("synthetic", ahi=ahi).classify_ahi() == category


@pytest.mark.parametrize("ahi", [-0.01, np.nan, np.inf, -np.inf])
def test_invalid_ahi_values_are_rejected(ahi):
    with pytest.raises(ValueError, match="AHI"):
        PatientInfo("synthetic", ahi=ahi)


def test_custom_ahi_and_validated_ibi_representation():
    assert PatientInfo("synthetic", ahi=5).classify_ahi(AHIClassificationConfig(6, 20)) == "low"
    ibi = IBISignal([0, 0.82], [820, 820], storage_sampling_rate=None)
    assert ibi.representation == "validated_beats"
    assert ibi.get_interval(0, 1).representation == "validated_beats"

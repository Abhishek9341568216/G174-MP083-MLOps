import pandas as pd
import pytest

from src.mp083.config import COLUMNS
from src.mp083.monitoring import drift_report


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "age": [20, 25, 30, 35],
            "screen_hours": [3, 4, 5, 6],
            "apps_installed": [10, 15, 20, 25],
            "plan_gb_limit": [10, 20, 30, 40],
            "video_minutes": [30, 60, 90, 120],
            "wifi_hours": [1, 2, 3, 4],
            "phone_tier": ["basic", "mid", "flagship", "mid"],
            "circle": ["A", "B", "A", "B"],
        }
    )


@pytest.fixture
def thresholds():
    return {
        "numeric_ks": 0.2,
        "categorical_tv": 0.2,
        "missing_delta": 0.1,
    }


def test_identical_samples_have_no_drift(sample_data, thresholds):
    report = drift_report(sample_data, sample_data.copy(), thresholds)

    assert report["reference_rows"] == 4
    assert report["later_rows"] == 4
    assert report["flagged_features"] == []


def test_empty_reference_sample_is_rejected(sample_data, thresholds):
    with pytest.raises(ValueError, match="Both drift samples must contain rows"):
        drift_report(sample_data.iloc[0:0], sample_data, thresholds)


def test_empty_later_sample_is_rejected(sample_data, thresholds):
    with pytest.raises(ValueError, match="Both drift samples must contain rows"):
        drift_report(sample_data, sample_data.iloc[0:0], thresholds)
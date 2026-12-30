from dental_ae.config import SimulationConfig
from dental_ae.tracking import generate_track_study


def test_temporal_track_study_returns_two_classes():
    records, summary, representative = generate_track_study(
        SimulationConfig(), seed=15, tracks_per_class=1, stages=3
    )
    assert len(records) == 2
    assert set(r["true_track_class"] for r in records) == {
        "tool_contact_track", "internal_crack_track"
    }
    assert summary["stages_per_track"] == 3
    assert set(representative) == {"tool_contact_track", "internal_crack_track"}

import pickle

from video_physical.phyco_normalize import normalize_sample


def test_normalize_sample_uses_training_and_source_timebases(tmp_path):
    metadata = {
        "ball_restitution": 0.7,
        "object_data": {
            "type": ["platform", "ball"],
            "mass": [1.0, 2.0],
            "friction": [1.0, 0.3],
            "restitution": [0.0, 0.7],
            "position": [[0, 0, 0], [0, 0, 1]],
            "scale": [[1, 1, 1], [1, 1, 1]],
            "segmentation_id": [1, 2],
            "segmentation_color": [[0, 0, 0], [255, 0, 0]],
        },
    }
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(__import__("json").dumps(metadata))
    animation_path = tmp_path / "animation_data.pkl"
    with animation_path.open("wb") as handle:
        pickle.dump({"ball": {"position": [(0, 0, 1), (0, 0, 0.5), (0, 0, 0.2), (0, 0, 0.5)]}}, handle)

    result = normalize_sample({
        "sample_id": "ball_drop_v2:date:uuid",
        "scenario": "ball_drop_v2",
        "split": "gravity",
        "files": {"metadata.json": str(metadata_path), "animation_data.pkl": str(animation_path)},
    })

    assert result["video_timing"]["training_fps"] == 12.0
    assert result["trajectory"]["time_source_seconds"][1] == 1 / 24
    assert result["trajectory"]["time_training_seconds"][1] == 1 / 12
    assert result["physics_target"]["ball"]["restitution"] == 0.7

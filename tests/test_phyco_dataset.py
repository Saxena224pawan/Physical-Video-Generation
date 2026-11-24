import io
import tarfile
from pathlib import Path

from video_physical.phyco_dataset import (
    REQUIRED_SAMPLE_FILES,
    SampleRef,
    extract_selection,
    samples_in_archive,
    select_disjoint_samples,
)


def _make_archive(path: Path, uuids: list[str]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for uuid in uuids:
            for filename in REQUIRED_SAMPLE_FILES:
                payload = b"test"
                member = tarfile.TarInfo(f"2025-09-04/{uuid}/{filename}")
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))


def test_selection_is_deterministic_and_disjoint(tmp_path: Path):
    archive = tmp_path / "2025-09-04.tar.gz"
    _make_archive(archive, ["a1", "b2", "c3", "d4"])
    samples = samples_in_archive("ball_drop_v2", archive)

    selected = select_disjoint_samples(samples, gravity_count=1, bounce_count=1, evaluator_count=2)
    ids = [sample.sample_id for refs in selected.values() for sample in refs]

    assert len(ids) == len(set(ids)) == 4
    assert selected == select_disjoint_samples(samples, gravity_count=1, bounce_count=1, evaluator_count=2)


def test_extraction_is_bounded_to_selected_complete_samples(tmp_path: Path):
    archive = tmp_path / "2025-09-04.tar.gz"
    _make_archive(archive, ["chosen", "not-selected"])
    chosen = SampleRef("ball_drop_v2", str(archive), "2025-09-04", "chosen")

    records = extract_selection({"gravity": [chosen]}, tmp_path / "output")

    assert len(records) == 1
    sample_dir = tmp_path / "output" / "extracted" / "gravity" / "2025-09-04" / "chosen"
    assert {path.name for path in sample_dir.iterdir()} == set(REQUIRED_SAMPLE_FILES)
    assert not (tmp_path / "output" / "extracted" / "gravity" / "2025-09-04" / "not-selected").exists()

import json
import pytest
from video_physical.lora_composition_study.run_composition_method import diverse_validation_records


def test_diverse_validation_uses_only_eligible_pool_table(tmp_path):
    path = tmp_path / 'validation.jsonl'
    row = {'sample_id':'x', 'split':'validation', 'scenario':'pool_table_force',
           'bands':{'force':'low','friction':'mid','restitution':'high'},
           'video':'example.mp4', 'direction_image':'left'}
    path.write_text(json.dumps(row)+'\n')
    result = diverse_validation_records(path, 2)
    assert len(result) == 1
    assert result[0]['force_band'] == 'low'
    assert 'left' in result[0]['caption']


def test_diverse_validation_rejects_test_rows(tmp_path):
    path = tmp_path / 'test.jsonl'
    path.write_text(json.dumps({'split':'test'})+'\n')
    with pytest.raises(ValueError, match='validation'):
        diverse_validation_records(path, 1)

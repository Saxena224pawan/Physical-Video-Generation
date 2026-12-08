from collections import Counter
import numpy as np
import pytest
from video_physical.lora_composition_study.prepare_diverse_v2 import (
    SCENARIOS, convert_video, direction_image, make_caption, select_records, summarize_meta, train_thresholds,
)

def test_direction_uses_image_projection_not_world():
    m={'applied_forces_image':[{'visible':True,'image_coordinates':[1,1],'force_end_image_coordinates':[1,5]}]}
    assert direction_image(m)=='down'
    m['applied_forces_image'][0]['visible']=False
    assert direction_image(m) is None

def test_gravity_does_not_invent_strength():
    meta={'object_data':{'type':['ball_0'],'restitution':[.5]}}
    row=summarize_meta('ball_drop_v3',meta)
    assert row['gravity_acceleration'] is None and 'gravity' in row['expert_candidates']
    assert row['restitution'] is None and row['event_verified'] is False
    row.update({'scenario':'ball_drop_v3','bands':{}})
    assert 'high gravity' not in make_caption(row,'gravity').lower()

def test_disjoint_excluded_and_train_only_thresholds():
    rows=[]
    for scenario in SCENARIOS:
        for n in range(7):
            rows.append({'scenario':scenario,'sample_id':f'{scenario}:{n}','index_usable':True,'expert_candidates':['force'],
                         'force':n,'friction':None,'restitution':None})
    excluded={f'{s}:0' for s in SCENARIOS}
    result=select_records(rows,excluded,(4,1,1))
    assert not ({r['sample_id'] for r in result}&excluded)
    assert len({r['sample_id'] for r in result})==36
    assert Counter(r['split'] for r in result)=={'train':24,'validation':6,'test':6}
    first=train_thresholds(result)
    for row in result:
        if row['split']!='train': row['force']=100000
    assert train_thresholds(result)==first

def test_49_frame_conversion_preserves_source_timing(tmp_path):
    cv2=pytest.importorskip('cv2')
    source=tmp_path/'source.mp4'; target=tmp_path/'output.mp4'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),24,(64,48))
    assert writer.isOpened()
    for i in range(98): writer.write(np.full((48,64,3),i,dtype=np.uint8))
    writer.release()
    details=convert_video(source,target)
    assert details['source_frame_indices']==list(range(0,97,2))
    assert details['frame_count']==49 and details['fps']==12

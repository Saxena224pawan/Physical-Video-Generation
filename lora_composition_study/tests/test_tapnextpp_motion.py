import unittest
from video_physical.lora_composition_study.tapnextpp_motion import query_points, track_frames

class FakeFrame:
    shape=(100,200,3)

class FakeModel:
    def __init__(self): self.calls=[]
    def track_frame(self, frame, query_points_xy=None, state=None):
        import numpy as np
        self.calls.append((query_points_xy,state))
        if query_points_xy is not None: return np.array([[10.,20.],[30.,40.]]),np.array([True,False]),1
        return np.array([[12.,21.],[250.,40.]]),np.array([True,True]),2

class TAPNextPPTests(unittest.TestCase):
    def test_grid_and_custom_points(self):
        self.assertEqual(query_points(200,100,2,None),[(50,25),(150,25),(50,75),(150,75)])
        self.assertEqual(query_points(200,100,2,[[10,20]]),[(10,20)])
        with self.assertRaises(ValueError): query_points(200,100,2,[[200,10]])
    def test_recurrent_state_visibility_and_bounds(self):
        model=FakeModel(); tracks=track_frames(model,[FakeFrame(),FakeFrame()],[(10,20),(30,40)])
        self.assertIsNotNone(model.calls[0][0]); self.assertIsNone(model.calls[1][0]); self.assertEqual(model.calls[1][1],1)
        self.assertFalse(tracks[1][0]['visible']); self.assertFalse(tracks[1][1]['in_frame'])
        self.assertEqual(tracks[0][1]['x'],12.)

if __name__=='__main__': unittest.main()

import unittest
from video_physical.lora_composition_study.a14b_motion_score import motion_score

class MotionScoreTests(unittest.TestCase):
    def test_speed_and_visibility(self):
        def point(x, y, visible=True):
            return {'x': x, 'y': y, 'visible': visible, 'in_frame': True}
        track = [point(0, 0), point(3, 4), point(6, 8, False)]
        result = motion_score([track], 3, 4, 2)
        self.assertEqual(result['motion_score_percent_frame_diagonal_per_second'], 200)
        self.assertEqual(result['visible_pair_fraction'], .5)
        self.assertEqual(result['visible_adjacent_pairs'], 1)
    def test_no_visible_pairs_is_not_zero_motion(self):
        p = {'x': 0, 'y': 0, 'visible': False, 'in_frame': True}
        result = motion_score([[p, p]], 448, 256, 12)
        self.assertIsNone(result['motion_score_percent_frame_diagonal_per_second'])
        self.assertEqual(result['visible_pair_fraction'], 0)

if __name__ == '__main__': unittest.main()

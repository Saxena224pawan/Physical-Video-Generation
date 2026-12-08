import unittest
from video_physical.lora_composition_study.motion_tracker_evaluator import compare_annotations, trajectory_stats

class TestMotionEvaluation(unittest.TestCase):
    def test_comparison_counts_wrong_missing_and_absent_separately(self):
        track=[{'x':10,'y':10}, {'x':40,'y':40}, None, {'x':3,'y':4}, None]
        ref={'video_sha256':'abc','frame_size':[100,100],'annotations':[
            {'frame':0,'visible':True,'x':13,'y':14},
            {'frame':1,'visible':True,'x':10,'y':10},
            {'frame':2,'visible':True,'x':5,'y':5},
            {'frame':3,'visible':False}, {'frame':4,'visible':False}]}
        r=compare_annotations(track,ref,'abc',[100,100],10)
        self.assertEqual((r['visible_frames'],r['visible_frames_detected'],r['correct_within_threshold']),(3,2,1))
        self.assertAlmostEqual(r['localized_recall'],1/3)
        self.assertEqual(r['false_detections_on_invisible_frames'],1)
        self.assertEqual([x['status'] for x in r['per_frame']],['hit','wrong_location','missed','false_detection','correct_absence'])
    def test_reference_checks(self):
        points=[None]; base={'video_sha256':'abc','frame_size':[20,20],'annotations':[{'frame':0,'visible':False}]}
        with self.assertRaises(ValueError): compare_annotations(points,base,'different',[20,20],10)
        with self.assertRaises(ValueError): compare_annotations(points,base,'abc',[21,20],10)
        with self.assertRaises(ValueError): compare_annotations(points,base|{'annotations':base['annotations']*2},'abc',[20,20],10)
        with self.assertRaises(ValueError): compare_annotations(points,base|{'annotations':[{'frame':0,'visible':True,'x':50,'y':0}]},'abc',[20,20],10)
    def test_unannotated_frames_not_scored(self):
        result=compare_annotations([None,{'x':1,'y':1}],{'video_sha256':'a','frame_size':[10,10],'annotations':[{'frame':0,'visible':False}]},'a',[10,10],2)
        self.assertEqual(result['annotated_frames'],1); self.assertEqual(result['false_detections_on_invisible_frames'],0)
        self.assertIsNone(result['localized_recall'])
    def test_speed_does_not_bridge_missing_frames(self):
        stats=trajectory_stats([{'x':0,'y':0},None,{'x':10,'y':0}],12)
        self.assertEqual(stats['displacement_pixels'],10); self.assertIsNone(stats['median_adjacent_speed_pixels_per_second'])

if __name__=='__main__': unittest.main()

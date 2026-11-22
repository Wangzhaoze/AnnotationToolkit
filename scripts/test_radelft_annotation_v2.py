"""Regression checks for semantic subclassing without geometry edits."""
import copy,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from radelft_annotation_v2_fuse import fuse,projected_bbox
from radelft_annotation_v2_track import choose_class,prune_synthetic_duplicates
from tracking.offline import OfflineLidarTracker,Track,Observation

def box(kind='truck',score=.8):return dict(id='a',class_name=kind,score=score,center=dict(x=20,y=0,z=0),size=dict(x=6,y=2,z=2.5),yaw=.03,source_model='test')

class AnnotationV2Test(unittest.TestCase):
    def test_camera_tags_van_but_never_changes_lidar_geometry(self):
        b=box();cal=dict(camera_rgb_lidar_to_camera=[[0,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]],camera_rgb_intrinsics={'K':[[800,0,968],[0,800,608],[0,0,1]]})
        rng=np.random.default_rng(42);points=rng.uniform([-2.8,-.9,-1.05],[2.8,.9,1.05],(500,3))+[20,0,0]
        cue=dict(boxes=[projected_bbox(b,cal).tolist()],scores=[.9]);before=copy.deepcopy(b)
        rows=fuse({'centerpoint':[b],'voxelnext':[box('bus',.7),box('car',.5)]},points,cue,cal,np.eye(4))
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['class_name'],'van')
        for key in ['center','size','yaw','score']:self.assertEqual(rows[0][key],before[key])
        self.assertEqual(b,before);self.assertEqual(rows[0]['detection']['raw_class'],'truck')
        self.assertFalse(rows[0]['detection']['geometry_edited']);self.assertEqual(rows[0]['detection']['alternatives'][0]['class_name'],'bus')

    def test_car_only_tracks_are_not_published_as_trucks(self):
        obs=[(i,box('car')) for i in range(15)]
        self.assertIsNone(choose_class(obs,dict(x=4,y=2,z=2),'commercial')[0])
        obs += [(20+i,dict(box('van'),detection={'van_evidence':{'score':.9}})) for i in range(6)]
        self.assertEqual(choose_class(obs,dict(x=6,y=2,z=2.5),'commercial')[0],'van')
        self.assertIsNone(choose_class([(i,box('bicycle')) for i in range(5)],dict(x=2,y=1,z=1),'motor')[0])

    def test_long_bus_uses_explicit_bounds_without_changing_defaults(self):
        frames=[]
        for i in range(12):
            b=box('Vehicle');b['size']['x']=20
            frames.append(dict(frame_index=i,timestamp=i*.1,ego_pose=np.eye(4).tolist(),annotations=[b]))
        support=lambda f,r:dict(points=100,extent=[15,2,2],extent_box=[15,2,2])
        _,default=OfflineLidarTracker().run(frames,support_provider=support)
        self.assertEqual(len(default['tracks']),0)
        _,custom=OfflineLidarTracker().run(frames,dict(class_size_bounds={'Vehicle':([1,.5,.5],[25,4,5])}),support_provider=support)
        self.assertEqual(len(custom['tracks']),1)

    def test_measurement_suppresses_competing_synthetic_vehicle(self):
        observed=dict(box('van'),track_id='A',source_stage='detected')
        ghost=dict(box('bus'),track_id='B',source_stage='predicted')
        frames={0:[ghost,observed]};summaries=[dict(track_id='A',supported_observations=8),dict(track_id='B',supported_observations=30)]
        kept,rejections=prune_synthetic_duplicates(frames,summaries)
        self.assertEqual([b['track_id'] for b in frames[0]],['A'])
        self.assertEqual(rejections[0]['retained_track'],'A');self.assertEqual(len(kept),1)

if __name__=='__main__':unittest.main()

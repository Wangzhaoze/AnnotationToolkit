import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from tracking.yaw import smooth_track_yaw,axis_delta

class HeadingTest(unittest.TestCase):
    def test_noisy_dynamic_axis_is_smoothed_and_world_tilt_preserved(self):
        t=np.arange(40)*.1;yaw=.15+np.deg2rad(12)*np.sin(np.arange(40)*2.1)
        R=Rotation.from_euler('xyz',np.column_stack([np.full(40,.08),np.full(40,-.04),yaw])).as_matrix()
        states=np.tile([0,0,0,5,.75,0],(40,1));out,info=smooth_track_yaw(t,R,states,np.ones(40),'Vehicle',True,{})
        angles=Rotation.from_matrix(out).as_euler('xyz')
        np.testing.assert_allclose(angles[:,:2],[ [.08,-.04] ]*40,atol=1e-10)
        self.assertLess(info['after_p95_deg_s'],info['before_p95_deg_s']*.6)
        self.assertTrue(info['trajectory_used'].all())
        self.assertLessEqual(max(abs(info['delta'])),np.deg2rad(25)+1e-10)

    def test_static_and_sideways_motion_do_not_force_velocity_heading(self):
        t=np.arange(12)*.1;R=np.repeat(np.eye(3)[None],12,axis=0);states=np.tile([0,0,0,0,5,0],(12,1))
        out,info=smooth_track_yaw(t,R,states,np.ones(12),'Vehicle',False,{})
        self.assertIsNone(info);np.testing.assert_allclose(out,R)
        out,info=smooth_track_yaw(t,R,states,np.ones(12),'Vehicle',True,{})
        self.assertFalse(info['trajectory_used'].any());np.testing.assert_allclose(out,R)

    def test_pi_wrap_is_a_continuous_axis(self):
        t=np.arange(12)*.1;y=np.where(np.arange(12)%2,3.13,-.01);R=Rotation.from_euler('z',y).as_matrix();states=np.tile([0,0,0,5,0,0],(12,1))
        out,info=smooth_track_yaw(t,R,states,np.ones(12),'Vehicle',True,{})
        self.assertLess(max(abs(axis_delta(np.diff(np.arctan2(np.array(out)[:,1,0],np.array(out)[:,0,0]))))),.02)

if __name__=='__main__':unittest.main()

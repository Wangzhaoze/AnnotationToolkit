"""Verify conversion against upstream vis4d corners, without loading weights."""
import unittest
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
from vis4d.data.const import AxisMode
from vis4d.op.box.box3d import boxes3d_to_corners
from WildDet3D.infer import _camera_box_to_lidar, _tensor_to_numpy


class GeometryTest(unittest.TestCase):
    def test_bfloat16_inference_outputs_convert_without_score_clipping(self):
        values=torch.tensor([1.265625,.859375,.80859375],dtype=torch.bfloat16)
        np.testing.assert_allclose(_tensor_to_numpy(values),[1.265625,.859375,.80859375])

    def test_exact_cuboid_under_full_se3(self):
        rng=np.random.default_rng(663)
        for _ in range(30):
            T=np.eye(4);T[:3,:3]=Rotation.random(random_state=rng).as_matrix();T[:3,3]=rng.normal(size=3)
            q=Rotation.random(random_state=rng).as_quat();raw=np.r_[rng.normal(size=3)*20,[2.1,6.2,2.8],q[3],q[:3]]
            box=_camera_box_to_lidar(raw,T)
            R=Rotation.from_euler('xyz',[box['roll'],box['pitch'],box['yaw']]).as_matrix()
            signs=np.array([[x,y,z] for x in [-.5,.5] for y in [-.5,.5] for z in [-.5,.5]])
            actual=(signs*np.array([box['size'][a] for a in 'xyz']))@R.T+np.array([box['center'][a] for a in 'xyz'])
            camera=boxes3d_to_corners(torch.tensor(raw[None],dtype=torch.float64),AxisMode.OPENCV).numpy()[0]
            inv=np.linalg.inv(T);expected=camera@inv[:3,:3].T+inv[:3,3]
            self.assertLess(cdist(actual,expected).min(axis=1).max(),1e-9)
            np.testing.assert_allclose([box['size'][a] for a in 'xyz'],[6.2,2.1,2.8])

    def test_road_aligned_vehicle_heading_uses_length_axis(self):
        T=np.array([[0.,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]])
        basis=np.array([[1.,0,0],[0,0,-1],[0,1,0]])
        target=Rotation.from_euler('xyz',[.08,-.05,.35]).as_matrix()
        qc=Rotation.from_matrix(T[:3,:3]@target@basis.T).as_quat()
        raw=np.r_[[-3.,1.,13.],[2.,5.8,2.7],qc[3],qc[:3]]
        b=_camera_box_to_lidar(raw,T)
        np.testing.assert_allclose([b['roll'],b['pitch'],b['yaw']],[.08,-.05,.35],atol=1e-10)


if __name__=='__main__':unittest.main()

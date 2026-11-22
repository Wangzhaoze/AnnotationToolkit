"""Camera lifting must use the selected exposure's effective transform."""
from types import SimpleNamespace
import unittest
from app.services.job_manager import JobManager
from app.models import Box3D


class CameraCalibrationTest(unittest.TestCase):
    def test_frame_transform_is_used_instead_of_static_metadata(self):
        K=[[1400.,0,940],[0,1400,608],[0,0,1]]
        static=[[1.,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
        dynamic=[row[:] for row in static];dynamic[0][3]=.12
        class Adapter:
            def get_metadata(self):return SimpleNamespace(calibration={'camera_rgb_intrinsics':{'K':K},'camera_rgb_lidar_to_camera':static})
            def get_frame_calibration(self,index):
                assert index==663
                return {'camera_rgb_intrinsics':{'K':K},'camera_rgb_lidar_to_camera':dynamic}
        manager=JobManager.__new__(JobManager)
        self.assertEqual(manager._resolve_camera_3d_calibration(Adapter(),663),(K,dynamic))
        self.assertEqual(manager._resolve_camera_3d_calibration(Adapter()),(K,static))

    def test_camera_provenance_and_full_rotation_survive_api_validation(self):
        raw=dict(id='van',class_name='Vehicle',score=1.265625,center=dict(x=16,y=-2.6,z=-.4),size=dict(x=5.45,y=2.16,z=2.3),
                 yaw=-3.12,roll=-.008,pitch=.089,source_model='WildDet3D Camera Only',
                 camera_detection=dict(score_combined=1.265625,score_2d=.859375,score_3d=.808594,camera_only=True))
        box=Box3D.model_validate(raw).model_dump()
        self.assertEqual(box['pitch'],raw['pitch']);self.assertEqual(box['roll'],raw['roll'])
        self.assertEqual(box['camera_detection'],raw['camera_detection'])
        self.assertEqual(box['score'],raw['score'])


if __name__=='__main__':unittest.main()

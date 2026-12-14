import unittest

from app.models import Box3D


def box(**extra):
    return dict(id='b1', class_name='car', score=0.9, center=dict(x=1, y=2, z=0), size=dict(x=4, y=2, z=1.5),
                yaw=0.1, source_model='pv_rcnn', **extra)


class Box3DTest(unittest.TestCase):
    def test_every_stored_source_stage_is_accepted(self):
        # stages written by detection, tracking, camera review and the Studio static-object pipeline
        for stage in ('manual', 'detected', 'interpolated', 'predicted', 'static_fill'):
            self.assertEqual(Box3D.model_validate(box(source_stage=stage)).source_stage, stage)

    def test_missing_stage_defaults_from_the_model(self):
        self.assertEqual(Box3D.model_validate(box()).source_stage, 'detected')
        self.assertEqual(Box3D.model_validate(dict(box(), source_model='manual')).source_stage, 'manual')


if __name__ == '__main__':
    unittest.main()

"""Check model input units and organized-row identity without network weights."""
from pathlib import Path
import tempfile,unittest
import numpy as np
from app.main import _normalize_points
from app.radelft_preprocess import select_organized_channels
from app.model_profiles import _spec_key_for_config


class PreprocessTest(unittest.TestCase):
    def test_native_nuscenes_intensity_and_time_feature_without_hidden_cap(self):
        x=np.zeros((150001,4),dtype=np.float32);x[:,0]=10;x[:,3]=np.arange(len(x))%256
        result=_normalize_points(x,target_num_point_features=5,normalize_intensity=False,max_points=None)
        self.assertEqual(len(result),len(x));np.testing.assert_array_equal(result[:,3],x[:,3]);np.testing.assert_array_equal(result[:,4],0)
        legacy=_normalize_points(x,target_num_point_features=4)
        self.assertEqual(len(legacy),120000);self.assertAlmostEqual(float(legacy[:,3].max()),1.,places=5)

    def test_native_channel_identity_survives_nan_filter_and_deskew(self):
        raw=np.zeros(512,dtype=[(a,'f4') for a in ['x','y','z','intensity']]);raw['x']=10;raw['intensity']=np.arange(512)%256
        raw['x'][[1,130,259]]=np.nan;valid=np.isfinite(raw['x']);points=np.column_stack([raw[a][valid] for a in ['x','y','z','intensity']]);points[:,:3]+=.2
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'raw.npy';np.save(p,raw)
            selected=select_organized_channels(points,p,[0,2,3,4])
            np.testing.assert_array_equal(selected,points[np.isin(np.flatnonzero(valid)%128,[0,2,3,4])])
            with self.assertRaisesRegex(ValueError,'rows'):select_organized_channels(points[:-1],p,[0])
            points[:,3]/=255
            with self.assertRaisesRegex(ValueError,'intensity/order'):select_organized_channels(points,p,[0])

    def test_missing_organized_source_fails_instead_of_guessing_rings(self):
        with self.assertRaisesRegex(ValueError,'original organized'):select_organized_channels(np.zeros((2,4)),None,[0])

    def test_voxelnext_is_not_mapped_to_pointpillar_checkpoint(self):
        self.assertEqual(_spec_key_for_config(Path('voxelnext_nuscenes_radelft32.yaml')),'voxelnext_nuscenes')


if __name__=='__main__':unittest.main()

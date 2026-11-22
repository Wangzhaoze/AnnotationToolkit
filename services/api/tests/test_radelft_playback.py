"""Playback metadata must never wait for radar decoding or sequence-wide I/O."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np

from app.models import SemanticAvailability
from app.routers.datasets import _layer_availability


class PlaybackTest(unittest.TestCase):
    def test_frame_layers_do_not_scan_radar_cache(self):
        adapter = Mock()
        adapter.get_layer_defaults.return_value = {}
        adapter.get_radar_preview_path.return_value = '/cache/planned.npy'
        adapter.get_ramap_cache_status.side_effect = AssertionError('Sequence scan on playback path')
        result = _layer_availability(adapter, 0,
            {'lidar_path':'points.npy','camera':{},'radar':{'heatmap':{}}},
            SemanticAvailability(lidar=False,camera={},radar={}))
        self.assertTrue(result.radar['heatmap'].intensity)

    def test_radar_is_only_materialized_by_asset_request(self):
        plugin = Path(os.environ['DATASET_PLUGIN_ROOT'])/'radelft/dataset.py'
        spec = importlib.util.spec_from_file_location('radelft_playback_test',plugin)
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'RADELFT_RAMAP_PREPROCESS_ON_LOAD':'0'}):
            adapter = module.RaDelftAdapter.__new__(module.RaDelftAdapter)
            adapter.ramap_root = Path(directory)/'RAMaps'
            adapter.radar_files = [Path(directory)/'Pow_Frame_1.mat']
            adapter.timeline = [{'radar':{'heatmap':{'available':True,'index':0}}}]
            def convert(source, output):
                output.parent.mkdir(parents=True,exist_ok=True)
                np.save(output,np.ones((16,16),dtype=np.float32))
            with patch.object(module,'convert_cube_to_ramap',side_effect=convert) as conversion:
                planned = adapter.get_radar_preview_path(0,'heatmap')
                self.assertFalse(planned.exists());conversion.assert_not_called()
                self.assertEqual(adapter.get_radar_preview_asset_path(0,'heatmap'),planned)
                self.assertEqual(adapter.get_radar_preview_asset_path(0,'heatmap'),planned)
                conversion.assert_called_once()


if __name__=='__main__':unittest.main()

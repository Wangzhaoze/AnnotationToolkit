"""Register pinned upstream VoxelNeXt modules without replacing older models.

Source and checksums are recorded in vendor/voxelnext/PROVENANCE.json.
Private utility module names prevent changing CenterPoint's existing utilities.
"""
import importlib.util
from pathlib import Path
import sys


def register_voxelnext():
    from pcdet.models import backbones_3d,dense_heads,detectors
    if 'VoxelNeXt' in detectors.__all__:return
    root=Path(__file__).resolve().parent/'vendor/voxelnext'
    def load(name,file):
        spec=importlib.util.spec_from_file_location(name,root/file)
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
        return module
    center=load('pcdet.models.model_utils._voxelnext_centernet_utils','centernet_utils.py')
    loss=load('pcdet.utils._voxelnext_loss_utils','loss_utils.py')
    backbone=load('pcdet.models.backbones_3d._voxelnext_backbone','backbone.py')
    head=load('pcdet.models.dense_heads._voxelnext_head','head.py');head.centernet_utils=center;head.loss_utils=loss
    detector=load('pcdet.models.detectors._voxelnext_detector','detector.py')
    backbones_3d.__all__['VoxelResBackBone8xVoxelNeXt']=backbone.VoxelResBackBone8xVoxelNeXt
    dense_heads.__all__['VoxelNeXtHead']=head.VoxelNeXtHead
    class CompatibleVoxelNeXt(detector.VoxelNeXt):
        def build_dense_head(self, model_info_dict):
            # Older Toolkit templates assume a dense BEV map. VoxelNeXt's
            # sparse head gets the upstream config's explicit INPUT_FEATURES.
            model_info_dict['num_bev_features']=self.model_cfg.DENSE_HEAD.INPUT_FEATURES
            return super().build_dense_head(model_info_dict)
    detectors.__all__['VoxelNeXt']=CompatibleVoxelNeXt

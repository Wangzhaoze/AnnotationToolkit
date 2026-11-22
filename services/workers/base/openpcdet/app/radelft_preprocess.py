"""Explicit native-intensity and organized-channel input for LiDAR detectors."""
from pathlib import Path
import numpy as np


def select_organized_channels(points, organized_path, channels, channels_per_firing=128):
    if not organized_path:
        raise ValueError('This profile requires the original organized point-cloud path for channel selection')
    raw=np.load(Path(organized_path),allow_pickle=False)
    if not raw.dtype.names or not set('xyz').issubset(raw.dtype.names):
        raise ValueError('Expected an organized XYZ structured cloud; channel identity cannot be guessed from a filtered cloud')
    xyz=np.column_stack([raw[a].reshape(-1) for a in 'xyz'])
    if len(xyz)%channels_per_firing:
        raise ValueError('Organized cloud length does not match channels_per_firing')
    valid=np.isfinite(xyz).all(axis=1);indices=np.flatnonzero(valid)
    if len(indices)!=len(points):
        raise ValueError('Deskewed cloud rows do not match the original finite firing rows')
    if 'intensity' in raw.dtype.names and points.shape[1]>=4:
        expected=np.nan_to_num(raw['intensity'].reshape(-1)[valid],nan=0.,posinf=0.,neginf=0.)
        if not np.allclose(points[:,3],expected,atol=1e-5,rtol=0):
            raise ValueError('Input intensity/order differs from the unmodified deskewed firing rows')
    selected=np.asarray(channels,dtype=int)
    if len(np.unique(selected))!=len(selected) or np.any(selected<0) or np.any(selected>=channels_per_firing):
        raise ValueError('Invalid native channel selection')
    return points[np.isin(indices%channels_per_firing,selected)]


def preprocess_points(points, options, organized_path=None):
    if getattr(points.dtype,'names',None):
        from numpy.lib.recfunctions import structured_to_unstructured
        points=structured_to_unstructured(points)
    points=np.asarray(points,dtype=np.float32).copy()
    if options.get('keep_channels'):
        points=select_organized_channels(points,organized_path,options['keep_channels'],options.get('channels_per_firing',128))
    radius=float(options.get('remove_ego_radius',0))
    if radius:points=points[~((abs(points[:,0])<radius)&(abs(points[:,1])<radius))]
    return points

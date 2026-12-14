#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Time    : 2026-04-15
# @Author  : Zhaoze Wang
# @Site    : https://github.com/Wangzhaoze/AnnotationToolkit
# @File    : services/workers/base/vendor/openpcdet/pcdet/models/backbones_3d/vfe/image_vfe_modules/ffn/__init__.py
# @IDE     : vscode

# Reference: adapted from OpenPCDet.
# Source: https://github.com/open-mmlab/OpenPCDet/blob/master/pcdet/models/backbones_3d/vfe/image_vfe_modules/ffn/__init__.py

from .depth_ffn import DepthFFN

__all__ = {
    'DepthFFN': DepthFFN
}

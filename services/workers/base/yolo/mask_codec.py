"""Lossless binary instance masks and indexed semantic PNGs."""
import base64,io,zlib
import numpy as np
from PIL import Image

SEMANTIC_CLASSES=[dict(id=i+1,name=n,color=c) for i,(n,c) in enumerate([
    ('car',[245,150,100]),('person',[30,30,255]),('bicycle',[245,230,100]),('bus',[250,80,100]),
    ('van',[80,237,175]),('motorcycle',[150,60,30]),('truck',[180,30,80])])]

def encode_mask(mask):
    mask=np.asarray(mask,dtype=bool)
    return dict(mask_encoding='packed_bits_zlib_base64',mask_shape=list(mask.shape),
        mask_data=base64.b64encode(zlib.compress(np.packbits(mask.ravel()).tobytes())).decode(),mask_pixels=int(mask.sum()))

def decode_mask(record):
    size=int(np.prod(record['mask_shape']));bits=np.frombuffer(zlib.decompress(base64.b64decode(record['mask_data'])),dtype=np.uint8)
    return np.unpackbits(bits)[:size].reshape(record['mask_shape']).astype(bool)

def png_base64(array):
    b=io.BytesIO();Image.fromarray(np.asarray(array,dtype=np.uint8)).save(b,format='PNG');return base64.b64encode(b.getvalue()).decode()

def polygons(mask):
    import cv2
    contours,_=cv2.findContours(np.asarray(mask,dtype=np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out=[]
    for contour in contours:
        p=cv2.approxPolyDP(contour,1.,True).reshape(-1,2)
        if len(p)>=3:out.append(p.astype(float).tolist())
    return out

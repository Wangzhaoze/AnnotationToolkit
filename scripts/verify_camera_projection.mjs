import fs from 'node:fs';
import assert from 'node:assert/strict';
import { getBoxCorners, projectLidarPointToImage } from '../apps/web/src/lib/cameraProjection.js';

const result = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
let maxCornerError = 0;
let maxPixelError = 0;
let boxes = 0;
let frames = [result];
if (Array.isArray(result.frames)) {
  const calibration = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
  const P = calibration.camera.K.map(row => [...row, 0]);
  frames = result.frames.map(frame => ({ ...frame, P }));
}
for (const frame of frames) {
for (const box of frame.boxes) {
  boxes += 1;
  const actual = getBoxCorners(box);
  actual.forEach((p, index) => {
    maxCornerError = Math.max(maxCornerError, ...['x','y','z'].map((key, axis) => Math.abs(p[key] - box.corners_lidar_header[index][axis])));
    const pixel = projectLidarPointToImage(p, frame.P, frame.effective_camera_T);
    if (pixel) maxPixelError = Math.max(maxPixelError, Math.abs(pixel.u - box.pixels[index][0]), Math.abs(pixel.v - box.pixels[index][1]));
  });
}
}
assert(maxCornerError < 1e-8);
assert(maxPixelError < 1e-7);
console.log(JSON.stringify({ frames: frames.length, boxes, max_corner_error_m: maxCornerError, max_pixel_error_px: maxPixelError, status: 'passed' }, null, 2));

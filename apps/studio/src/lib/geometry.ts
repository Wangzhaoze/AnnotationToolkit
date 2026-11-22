import type { Box, Vec3 } from "./types";

/** Row-major 3x3 rotation R = Rz(yaw) * Ry(pitch) * Rx(roll), matching scipy "xyz". */
export function rotation(roll: number, pitch: number, yaw: number): number[] {
  const [cr, sr, cp, sp, cy, sy] = [Math.cos(roll), Math.sin(roll), Math.cos(pitch), Math.sin(pitch), Math.cos(yaw), Math.sin(yaw)];
  return [
    cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
    sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
    -sp, cp * sr, cp * cr,
  ];
}

export const boxRotation = (b: Pick<Box, "roll" | "pitch" | "yaw">) => rotation(b.roll || 0, b.pitch || 0, b.yaw || 0);

export function toLocal(R: number[], c: Vec3, x: number, y: number, z: number): [number, number, number] {
  const dx = x - c.x, dy = y - c.y, dz = z - c.z;
  return [R[0] * dx + R[3] * dy + R[6] * dz, R[1] * dx + R[4] * dy + R[7] * dz, R[2] * dx + R[5] * dy + R[8] * dz];
}

export function toLidar(R: number[], c: Vec3, lx: number, ly: number, lz: number): Vec3 {
  return { x: c.x + R[0] * lx + R[1] * ly + R[2] * lz, y: c.y + R[3] * lx + R[4] * ly + R[5] * lz, z: c.z + R[6] * lx + R[7] * ly + R[8] * lz };
}

const SIGNS = [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]];
export const BOX_EDGES: [number, number][] = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];

export function corners(b: Box): Vec3[] {
  const R = boxRotation(b);
  return SIGNS.map(([sx, sy, sz]) => toLidar(R, b.center, (sx * b.size.x) / 2, (sy * b.size.y) / 2, (sz * b.size.z) / 2));
}

export const wrapAngle = (a: number) => ((((a + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;
export const deg = (r: number) => (r * 180) / Math.PI;
export const rad = (d: number) => (d * Math.PI) / 180;
export const dist2 = (b: Box) => Math.hypot(b.center.x, b.center.y);

/** Points (stride 4) near a box, as box-local coordinates. */
export function pointsNearBox(points: Float32Array, b: Box, margin: number) {
  const R = boxRotation(b);
  const hx = b.size.x / 2 + margin, hy = b.size.y / 2 + margin, hz = b.size.z / 2 + margin;
  const radius = Math.hypot(hx, hy, hz);
  const local: number[] = [];
  const index: number[] = [];
  for (let i = 0; i < points.length; i += 4) {
    const x = points[i], y = points[i + 1], z = points[i + 2];
    if (Math.abs(x - b.center.x) > radius || Math.abs(y - b.center.y) > radius || Math.abs(z - b.center.z) > radius) continue;
    const l = toLocal(R, b.center, x, y, z);
    if (Math.abs(l[0]) <= hx && Math.abs(l[1]) <= hy && Math.abs(l[2]) <= hz) {
      local.push(l[0], l[1], l[2]);
      index.push(i / 4);
    }
  }
  return { local: Float32Array.from(local), index: Int32Array.from(index) };
}

export function countInside(points: Float32Array | null, b: Box): number {
  if (!points) return 0;
  const { local } = pointsNearBox(points, b, 0);
  return local.length / 3;
}

function quantile(values: number[], q: number) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/**
 * Refit a box to the LiDAR returns around it, keeping its heading.
 * Ground returns (within 0.18 m of the lowest returns) are ignored. When only
 * one face is visible, the box keeps its size and anchors to that face.
 */
export function fitToPoints(b: Box, points: Float32Array, policy: "tight" | "grow" | "keep" = "tight", margin = 0.35): Box | null {
  const { local } = pointsNearBox(points, b, margin);
  const n = local.length / 3;
  if (n < 5) return null;
  const zs: number[] = [];
  for (let i = 0; i < n; i++) zs.push(local[i * 3 + 2]);
  const ground = quantile(zs, 0.02) + 0.18;
  const xs: number[] = [], ys: number[] = [], zz: number[] = [];
  for (let i = 0; i < n; i++) {
    if (local[i * 3 + 2] < ground && b.size.z > 0.8) continue;
    xs.push(local[i * 3]); ys.push(local[i * 3 + 1]); zz.push(local[i * 3 + 2]);
  }
  if (xs.length < 5) return null;
  const lo = [quantile(xs, 0.02), quantile(ys, 0.02), quantile(zz, 0.02)];
  const hi = [quantile(xs, 0.98), quantile(ys, 0.98), quantile(zz, 0.98)];
  const R = boxRotation(b);
  const sensor = toLocal(R, b.center, 0, 0, 0);
  const size = [b.size.x, b.size.y, b.size.z];
  const centre = [0, 0, 0];
  const pad = 0.1;
  for (let a = 0; a < 2; a++) {
    const span = hi[a] - lo[a] + pad;
    if (policy === "grow") size[a] = Math.max(size[a], span);
    else if (policy === "tight" && span >= 0.6 * size[a]) size[a] = span;
    if (span >= size[a] - 1e-6) centre[a] = (lo[a] + hi[a]) / 2;
    else if (sensor[a] < lo[a]) centre[a] = lo[a] - pad / 2 + size[a] / 2;
    else if (sensor[a] > hi[a]) centre[a] = hi[a] + pad / 2 - size[a] / 2;
    else centre[a] = (lo[a] + hi[a]) / 2;
  }
  // Keep the bottom on the ground estimate, top on the highest returns.
  const bottom = Math.min(ground - 0.18, -b.size.z / 2 + 0.3);
  const top = Math.max(hi[2] + pad / 2, bottom + 0.4);
  if (policy !== "keep") {
    centre[2] = (bottom + top) / 2;
    size[2] = top - bottom;
  }
  return { ...b, center: toLidar(R, b.center, centre[0], centre[1], centre[2]), size: { x: size[0], y: size[1], z: size[2] } };
}

/** Minimum-area BEV rectangle heading of the returns inside a box; nearest to the current heading. */
export function estimateYaw(b: Box, points: Float32Array): number | null {
  const { local } = pointsNearBox(points, b, 0.3);
  const n = local.length / 3;
  if (n < 8) return null;
  const R = boxRotation(b);
  const xy: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    if (local[i * 3 + 2] < -b.size.z / 2 + 0.2) continue;
    const p = toLidar(R, b.center, local[i * 3], local[i * 3 + 1], local[i * 3 + 2]);
    xy.push([p.x, p.y]);
  }
  if (xy.length < 8) return null;
  let best = { area: Infinity, angle: 0 };
  for (let d = 0; d < 90; d += 1) {
    const a = rad(d), c = Math.cos(a), s = Math.sin(a);
    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    for (const [x, y] of xy) {
      const u = x * c + y * s, v = -x * s + y * c;
      minU = Math.min(minU, u); maxU = Math.max(maxU, u); minV = Math.min(minV, v); maxV = Math.max(maxV, v);
    }
    const area = (maxU - minU) * (maxV - minV);
    if (area < best.area) best = { area, angle: maxU - minU >= maxV - minV ? a : a + Math.PI / 2 };
  }
  // The long axis is known modulo 180 degrees; keep the side nearest the current heading.
  const flipped = best.angle + Math.PI;
  return wrapAngle(Math.abs(wrapAngle(best.angle - b.yaw)) <= Math.abs(wrapAngle(flipped - b.yaw)) ? best.angle : flipped);
}

/** Lowest ground estimate under the box footprint (z in LiDAR frame), or null. */
export function groundUnder(b: Box, points: Float32Array): number | null {
  const probe: Box = { ...b, size: { x: b.size.x + 1, y: b.size.y + 1, z: b.size.z + 2 } };
  const { local } = pointsNearBox(points, probe, 0);
  const zs: number[] = [];
  for (let i = 0; i < local.length; i += 3) zs.push(local[i + 2]);
  if (zs.length < 10) return null;
  return b.center.z + quantile(zs, 0.03);
}

// ---------------------------------------------------------------- camera
export function projectPoint(P: number[][], T: number[][], x: number, y: number, z: number): [number, number, number] | null {
  const cx = T[0][0] * x + T[0][1] * y + T[0][2] * z + T[0][3];
  const cy = T[1][0] * x + T[1][1] * y + T[1][2] * z + T[1][3];
  const cz = T[2][0] * x + T[2][1] * y + T[2][2] * z + T[2][3];
  if (cz <= 0.1) return null;
  const u = P[0][0] * cx + P[0][1] * cy + P[0][2] * cz + P[0][3];
  const v = P[1][0] * cx + P[1][1] * cy + P[1][2] * cz + P[1][3];
  const w = P[2][0] * cx + P[2][1] * cy + P[2][2] * cz + P[2][3];
  return [u / w, v / w, cz];
}

/** Projects box edges, clipping each edge against the camera near plane. */
export function projectBoxEdges(P: number[][], T: number[][], b: Box): [number, number, number, number][] {
  const cam = corners(b).map((p) => [
    T[0][0] * p.x + T[0][1] * p.y + T[0][2] * p.z + T[0][3],
    T[1][0] * p.x + T[1][1] * p.y + T[1][2] * p.z + T[1][3],
    T[2][0] * p.x + T[2][1] * p.y + T[2][2] * p.z + T[2][3],
  ]);
  const near = 0.2;
  const toPixel = (c: number[]) => {
    const u = P[0][0] * c[0] + P[0][1] * c[1] + P[0][2] * c[2] + P[0][3];
    const v = P[1][0] * c[0] + P[1][1] * c[1] + P[1][2] * c[2] + P[1][3];
    const w = P[2][0] * c[0] + P[2][1] * c[1] + P[2][2] * c[2] + P[2][3];
    return [u / w, v / w];
  };
  const out: [number, number, number, number][] = [];
  for (const [i, j] of BOX_EDGES) {
    let a = cam[i], b2 = cam[j];
    if (a[2] < near && b2[2] < near) continue;
    if (a[2] < near || b2[2] < near) {
      const t = (near - a[2]) / (b2[2] - a[2]);
      const p = [a[0] + (b2[0] - a[0]) * t, a[1] + (b2[1] - a[1]) * t, near];
      if (a[2] < near) a = p; else b2 = p;
    }
    const pa = toPixel(a), pb = toPixel(b2);
    out.push([pa[0], pa[1], pb[0], pb[1]]);
  }
  return out;
}

export function projectionMatrix(cal: { camera_rgb_projection_matrix?: number[][]; camera_rgb_intrinsics: { K: number[][]; P?: number[][] } }) {
  if (cal.camera_rgb_projection_matrix) return cal.camera_rgb_projection_matrix;
  if (cal.camera_rgb_intrinsics.P) return cal.camera_rgb_intrinsics.P;
  const K = cal.camera_rgb_intrinsics.K;
  return K.map((row) => [...row, 0]);
}

// ----------------------------------------------------------------- poses
export function pose(poses: Float32Array, i: number): number[] {
  return Array.from(poses.subarray(i * 16, i * 16 + 16));
}

/** Map-frame point -> LiDAR frame i (T is row-major map_from_lidar). */
export function worldToLidar(T: number[], w: [number, number, number]): Vec3 {
  const dx = w[0] - T[3], dy = w[1] - T[7], dz = w[2] - T[11];
  return { x: T[0] * dx + T[4] * dy + T[8] * dz, y: T[1] * dx + T[5] * dy + T[9] * dz, z: T[2] * dx + T[6] * dy + T[10] * dz };
}

/** Heading in LiDAR frame i of a map-frame quaternion (x, y, z, w). */
export function worldQuatToYaw(T: number[], q: number[]): number {
  const [x, y, z, w] = q;
  const r00 = 1 - 2 * (y * y + z * z), r10 = 2 * (x * y + z * w), r20 = 2 * (x * z - y * w);
  // first column of R_lidar = T_R^T * R_q[:,0]
  const c0 = T[0] * r00 + T[4] * r10 + T[8] * r20;
  const c1 = T[1] * r00 + T[5] * r10 + T[9] * r20;
  return Math.atan2(c1, c0);
}

const poseRotation = (T: number[]) => [T[0], T[1], T[2], T[4], T[5], T[6], T[8], T[9], T[10]];

function mul3(A: number[], B: number[]) {
  const C = new Array<number>(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) C[i * 3 + j] += A[i * 3 + k] * B[k * 3 + j];
  return C;
}

const transpose3 = (A: number[]) => [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]];

function quatFromMatrix(m: number[]): [number, number, number, number] {
  const trace = m[0] + m[4] + m[8];
  let x: number, y: number, z: number, w: number;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    w = s / 4; x = (m[7] - m[5]) / s; y = (m[2] - m[6]) / s; z = (m[3] - m[1]) / s;
  } else if (m[0] > m[4] && m[0] > m[8]) {
    const s = Math.sqrt(1 + m[0] - m[4] - m[8]) * 2;
    w = (m[7] - m[5]) / s; x = s / 4; y = (m[1] + m[3]) / s; z = (m[2] + m[6]) / s;
  } else if (m[4] > m[8]) {
    const s = Math.sqrt(1 + m[4] - m[0] - m[8]) * 2;
    w = (m[2] - m[6]) / s; x = (m[1] + m[3]) / s; y = s / 4; z = (m[5] + m[7]) / s;
  } else {
    const s = Math.sqrt(1 + m[8] - m[0] - m[4]) * 2;
    w = (m[3] - m[1]) / s; x = (m[2] + m[6]) / s; y = (m[5] + m[7]) / s; z = s / 4;
  }
  return [x, y, z, w];
}

function matrixFromQuat([x, y, z, w]: number[]) {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
}

/** Map-frame centre and quaternion (x, y, z, w) of a LiDAR-frame box. */
export function boxToWorld(T: number[], b: Pick<Box, "center" | "roll" | "pitch" | "yaw">): { w: [number, number, number]; q: [number, number, number, number] } {
  const c = b.center;
  const w: [number, number, number] = [
    T[0] * c.x + T[1] * c.y + T[2] * c.z + T[3],
    T[4] * c.x + T[5] * c.y + T[6] * c.z + T[7],
    T[8] * c.x + T[9] * c.y + T[10] * c.z + T[11],
  ];
  return { w, q: quatFromMatrix(mul3(poseRotation(T), boxRotation(b))) };
}

/** LiDAR-frame centre and roll / pitch / yaw of a map-frame pose (inverse of ``boxToWorld``). */
export function worldToBox(T: number[], w: [number, number, number], q: number[]) {
  const R = mul3(transpose3(poseRotation(T)), matrixFromQuat(q));
  return { center: worldToLidar(T, w), roll: Math.atan2(R[7], R[8]), pitch: Math.asin(Math.max(-1, Math.min(1, -R[6]))), yaw: Math.atan2(R[3], R[0]) };
}

/** Heading in the map frame of a quaternion (x, y, z, w). */
export function quatYaw([x, y, z, w]: number[]) {
  return Math.atan2(2 * (x * y + z * w), 1 - 2 * (y * y + z * z));
}

// ----------------------------------------------------------------- diffs
const near = (a: number, b: number, eps = 1e-6) => Math.abs((a || 0) - (b || 0)) < eps;
export function sameVec(a?: Vec3 | null, b?: Vec3 | null) {
  return !!a && !!b && near(a.x, b.x) && near(a.y, b.y) && near(a.z, b.z);
}

/** Fields of ``edited`` that differ from ``base`` and may be written by the studio. */
export function changedFields(base: Box, edited: Box): Partial<Box> {
  const out: Partial<Box> = {};
  if (!sameVec(base.center, edited.center)) out.center = edited.center;
  if (!sameVec(base.size, edited.size)) out.size = edited.size;
  for (const k of ["yaw", "roll", "pitch"] as const) if (!near(base[k], edited[k])) out[k] = edited[k];
  if (base.class_name !== edited.class_name) out.class_name = edited.class_name;
  if ((base.track_id || null) !== (edited.track_id || null)) out.track_id = edited.track_id;
  return out;
}

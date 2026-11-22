// Point colouring shared by every LiDAR view. The math mirrors the point shader
// in three/LidarScene.ts so the 3D view, camera overlay and three-view match.
export type PointMode = "height" | "intensity" | "distance";

export const IN_BOX_COLOR = "rgb(255,219,64)";

export function turbo(x: number): [number, number, number] {
  x = Math.min(1, Math.max(0, x));
  const v = [1, x, x * x, x * x * x];
  const v2 = [v[2] * v[2], v[3] * v[2]];
  const dot = (k: number[], k2: number[]) => k[0] * v[0] + k[1] * v[1] + k[2] * v[2] + k[3] * v[3] + k2[0] * v2[0] + k2[1] * v2[1];
  return [
    dot([0.13572138, 4.6153926, -42.66032258, 132.13108234], [-152.94239396, 59.28637943]),
    dot([0.09140261, 2.19418839, 4.84296658, -14.18503333], [4.27729857, 2.82956604]),
    dot([0.1066733, 12.64194608, -60.58204836, 110.36276771], [-89.90310912, 27.34824973]),
  ];
}

/** Normalised colour coordinate (0..1) of one return, exactly as in the shader. */
export function scalar(mode: PointMode, x: number, y: number, z: number, intensity: number): number {
  const t = mode === "height" ? (z + 2.6) / 5.5 : mode === "intensity" ? Math.sqrt(Math.min(1, Math.max(0, intensity))) * 1.4 : Math.hypot(x, y) / 70;
  return Math.min(1, Math.max(0, t));
}

export const BUCKETS = 48;
/** CSS colours for quantised scalars; ``dim`` matches the shader's darkening outside a selected box. */
export function palette(dim = false): string[] {
  return Array.from({ length: BUCKETS }, (_, i) => {
    const [r, g, b] = turbo(0.08 + 0.84 * (i / (BUCKETS - 1))).map((c) => Math.round(Math.min(1, Math.max(0, c * 0.92 * (dim ? 0.72 : 1))) * 255));
    return `rgb(${r},${g},${b})`;
  });
}
export const bucket = (t: number) => Math.min(BUCKETS - 1, Math.max(0, Math.round(t * (BUCKETS - 1))));

/** CSS gradient of the colour map, for legends. */
export function gradientCss(): string {
  return `linear-gradient(90deg, ${palette().filter((_, i) => i % 6 === 0 || i === BUCKETS - 1).join(", ")})`;
}

/** Legend end labels for a colour mode. */
export function legendRange(mode: PointMode): [string, string] {
  return mode === "height" ? ["-2.6 m", "+2.9 m"] : mode === "intensity" ? ["0", "0.5+"] : ["0 m", "70 m"];
}

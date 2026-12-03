import type { Point, Target } from "./data";
export const targets: Target[] = ["x", "epsilon", "v"];
export const names: Record<Target, string> = {
  x: "Clean data",
  epsilon: "Noise",
  v: "Velocity",
};
export const symbols: Record<Target, string> = { x: "x", epsilon: "ε", v: "v" };
export const colors: Record<Target, string> = {
  x: "#087e80",
  epsilon: "#bd4e28",
  v: "#7051b8",
};
export function toVelocity(f: number, z: number, t: number, target: Target) {
  return target === "x"
    ? (f - z) / (1 - t)
    : target === "epsilon"
      ? (z - f) / t
      : f;
}
export function gaussian() {
  return (
    Math.sqrt(-2 * Math.log(Math.max(Number.MIN_VALUE, Math.random()))) *
    Math.cos(2 * Math.PI * Math.random())
  );
}
// Same population centering/scaling as src/data.py, including intrinsic thickness.
const a = 0.2,
  b = 0.15,
  hi = 4 * Math.PI,
  sigma = 0.02;
export const center: [number, number] = [0, -b];
export const scale = Math.sqrt(
  (a * a + a * b * hi + (b * b * hi * hi) / 3 - b * b + 2 * sigma * sigma) / 2,
);
export function spiralPoint(theta: number): Point {
  return [
    ((a + b * theta) * Math.cos(theta) - center[0]) / scale,
    ((a + b * theta) * Math.sin(theta) - center[1]) / scale,
  ];
}
export function samplePair() {
  const p = spiralPoint(Math.random() * hi);
  return {
    x: p.map((c) => c! + (sigma / scale) * gaussian()) as Point,
    e: [gaussian(), gaussian()] as Point,
  };
}
export function fmt(v: unknown, percent = false): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "N/A";
  if (percent) return `${(v * 100).toFixed(v === 0 || v === 1 ? 0 : 1)}%`;
  if (v === 0) return "0";
  if (Math.abs(v) >= 1000) return v.toExponential(2);
  if (Math.abs(v) < 0.001) return v.toExponential(2);
  return v.toPrecision(3);
}

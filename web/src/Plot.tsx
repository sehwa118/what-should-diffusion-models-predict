import { useEffect, useRef } from "react";
import { pointStats, type Point } from "./data";
export interface Marker {
  p: Point;
  label: string;
  shape: "square" | "cross" | "circle";
  color: string;
}
export function Plot({
  points,
  label,
  color = "#087e80",
  line,
  markers = [],
  background = [],
}: {
  points: Point[];
  label: string;
  color?: string;
  line?: Point[];
  markers?: Marker[];
  background?: Point[];
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const stats = pointStats(points);
  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const ctx = el.getContext("2d");
    if (!ctx) return;
    const draw = () => {
      const w = el.clientWidth || 300,
        h = w,
        ratio = window.devicePixelRatio || 1;
      el.width = Math.round(w * ratio);
      el.height = Math.round(h * ratio);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const m = 27,
        span = w - 2 * m,
        xy = (p: Point) => [
          m + ((Number(p[0]) + 4) / 8) * span,
          m + ((4 - Number(p[1])) / 8) * span,
        ];
      ctx.font = "12px system-ui";
      ctx.textAlign = "center";
      for (let n = -4; n <= 4; n += 2) {
        const [x, y] = xy([n, n]);
        ctx.strokeStyle = n === 0 ? "#ccd8df" : "#edf1f4";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, m);
        ctx.lineTo(x, h - m);
        ctx.moveTo(m, y);
        ctx.lineTo(w - m, y);
        ctx.stroke();
        ctx.fillStyle = "#657582";
        ctx.fillText(String(n), x, h - 8);
        if (n) ctx.fillText(String(n), 12, y + 4);
      }
      ctx.save();
      ctx.beginPath();
      ctx.rect(m, m, span, span);
      ctx.clip();
      for (const p of background) {
        const [x, y] = xy(p);
        ctx.fillStyle = "#b8c5cf";
        ctx.globalAlpha = 0.24;
        ctx.beginPath();
        ctx.arc(x, y, 1.3, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      if (line?.length) {
        ctx.strokeStyle = "#8496a5";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        line.forEach((p, i) => {
          const [x, y] = xy(p);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.65;
      for (const p of points) {
        if (p.some((c) => c === null)) continue;
        const [x, y] = xy(p);
        ctx.beginPath();
        ctx.arc(x, y, 1.7, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      for (const marker of markers) {
        const [x, y] = xy(marker.p);
        ctx.fillStyle = marker.color;
        ctx.strokeStyle = marker.color;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        if (marker.shape === "square") ctx.rect(x - 5, y - 5, 10, 10);
        else if (marker.shape === "cross") {
          ctx.moveTo(x - 5, y - 5);
          ctx.lineTo(x + 5, y + 5);
          ctx.moveTo(x + 5, y - 5);
          ctx.lineTo(x - 5, y + 5);
        } else ctx.arc(x, y, 5, 0, Math.PI * 2);
        if (marker.shape === "cross") ctx.stroke();
        else ctx.fill();
        ctx.font = "bold 15px system-ui";
        const left = marker.shape === "cross" || x > w * 0.7;
        ctx.textAlign = left ? "right" : "left";
        ctx.fillText(
          marker.label,
          x + (left ? -10 : 10),
          marker.shape === "circle" ? y + 22 : y > m + 25 ? y - 10 : y + 22,
        );
      }
      ctx.restore();
    };
    draw();
    const resize = new ResizeObserver(draw);
    resize.observe(el);
    return () => resize.disconnect();
  }, [points, line, markers, background, color]);
  return (
    <figure className="plot">
      <canvas
        ref={canvas}
        role="img"
        aria-label={`${label}. ${stats.total} displayed points; ${stats.outside} outside fixed axes; ${stats.failed} nonfinite.`}
      />
      <figcaption>
        {label}
        {points.length > 0 && (
          <span className={stats.outside ? "outside" : ""}>
            {stats.outside.toLocaleString()} / {stats.total.toLocaleString()}{" "}
            outside axes · {stats.failed} nonfinite
          </span>
        )}
      </figcaption>
    </figure>
  );
}

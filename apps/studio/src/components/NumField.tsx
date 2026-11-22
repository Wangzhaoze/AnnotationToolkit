import { useEffect, useRef, useState } from "react";
import { beginEdit } from "../store";

/** Number input whose label can be dragged to scrub the value (Shift: fine). */
export default function NumField({ label, value, step, onChange, suffix, disabled }: {
  label: string; value: number; step: number; onChange: (v: number) => void; suffix?: string; disabled?: boolean;
}) {
  const digits = suffix === "°" ? 1 : 3;
  const [text, setText] = useState(value.toFixed(digits));
  const scrub = useRef<{ x: number; v: number } | null>(null);
  useEffect(() => { setText(value.toFixed(digits)); }, [value, digits]);
  return (
    <div className={`num ${disabled ? "disabled" : ""}`} title={suffix ? `${label} (${suffix})` : label}>
      <label
        onPointerDown={(e) => {
          if (disabled) return;
          (e.target as Element).setPointerCapture(e.pointerId);
          scrub.current = { x: e.clientX, v: value };
          beginEdit();
        }}
        onPointerMove={(e) => {
          if (!scrub.current) return;
          const k = e.shiftKey ? 0.1 : 1;
          onChange(scrub.current.v + ((e.clientX - scrub.current.x) / 4) * step * k);
        }}
        onPointerUp={() => (scrub.current = null)}
      >
        {label}
      </label>
      <input
        value={text}
        disabled={disabled}
        onChange={(e) => setText(e.target.value)}
        onFocus={(e) => e.target.select()}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          e.stopPropagation();
        }}
        onBlur={() => {
          const v = Number(text);
          if (Number.isFinite(v) && Math.abs(v - value) > 1e-9) {
            beginEdit();
            onChange(v);
          } else setText(value.toFixed(digits));
        }}
      />
    </div>
  );
}

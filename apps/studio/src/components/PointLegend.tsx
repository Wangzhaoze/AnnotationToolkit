import { gradientCss, legendRange, IN_BOX_COLOR } from "../lib/pointColor";
import { setView, useI18n, useStudio } from "../store";

/** Point colouring control + legend; the setting is shared by every LiDAR view. */
export default function PointLegend({ compact = false }: { compact?: boolean }) {
  const { t } = useI18n();
  const mode = useStudio((s) => s.view.pointColor);
  const size = useStudio((s) => s.view.pointSize);
  const [lo, hi] = legendRange(mode);
  return (
    <div className="glass point-legend" title={t("pc.mode")}>
      <select value={mode} onChange={(e) => setView({ pointColor: e.target.value as never })}>
        <option value="height">{t("pc.height")}</option>
        <option value="intensity">{t("pc.intensity")}</option>
        <option value="distance">{t("pc.distance")}</option>
      </select>
      <span className="legend-end mono">{lo}</span>
      <span className="legend-bar" style={{ background: gradientCss() }} />
      <span className="legend-end mono">{hi}</span>
      <span className="legend-swatch" style={{ background: IN_BOX_COLOR }} title={t("pc.inBox")} />
      {!compact ? <input type="range" min={1} max={5} step={0.2} value={size} onChange={(e) => setView({ pointSize: Number(e.target.value) })} title={t("pc.size")} style={{ width: 64 }} /> : null}
    </div>
  );
}

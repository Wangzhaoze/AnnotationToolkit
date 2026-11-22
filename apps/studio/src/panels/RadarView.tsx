import { useEffect, useState } from "react";
import { api } from "../lib/api";
import { useI18n, useStudio } from "../store";

export default function RadarView() {
  const s = useStudio();
  const { t } = useI18n();
  const [src, setSrc] = useState<string | null>(null);
  const radar = s.timeline[s.frame]?.radar?.heatmap;
  useEffect(() => {
    if (!s.sid || !radar?.available) {
      setSrc(null);
      return;
    }
    const url = api.radarUrl(s.sid, s.frame);
    const img = new Image();
    let live = true;
    img.onload = () => live && setSrc(url);
    img.onerror = () => live && setSrc(null);
    img.src = url;
    return () => {
      live = false;
    };
  }, [s.sid, s.frame, radar?.available]);
  return (
    <div className="viewport" style={{ display: "grid", placeItems: "center" }}>
      {src ? <img src={src} alt="" style={{ maxWidth: "100%", maxHeight: "100%", imageRendering: "pixelated" }} /> : <div className="empty">{t("radar.none")}</div>}
      <div className="overlay-info mono">
        <span>{t("radar.title")}</span>
        {radar?.delta_ms != null ? <span>Δt {radar.delta_ms.toFixed(1)} ms</span> : null}
      </div>
    </div>
  );
}

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Compass,
  Layers,
  LocateFixed,
  Minus,
  Plus,
  Route,
  ShieldAlert,
} from 'lucide-react';
import type {
  BootstrapPayload,
  TrajectoryPrediction,
} from '../types';

interface CorridorMapProps {
  bootstrap: BootstrapPayload;
  prediction: TrajectoryPrediction;
  activeNodeId: string;
  isAnimating: boolean;
  onSelectNode: (nodeId: string) => void;
  onInjectPoint: (lat: number, lon: number) => void;
}

type HorizonView = 'all' | '15m' | '30m' | '60m';

export const CorridorMap: React.FC<CorridorMapProps> = ({
  bootstrap,
  prediction,
  activeNodeId,
  isAnimating,
  onSelectNode,
  onInjectPoint,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [showResistance, setShowResistance] = useState(true);
  const [showEstates, setShowEstates] = useState(true);
  const [showSegments, setShowSegments] = useState(true);
  const [horizon, setHorizon] = useState<HorizonView>('all');

  // Camera pan/zoom state (zoom=1.34 fills the wide corridor view cleanly)
  const [zoom, setZoom] = useState(1.34);
  const [pan, setPan] = useState({ x: 0, y: 6 });
  const dragRef = useRef<{
    dragging: boolean;
    moved: boolean;
    startX: number;
    startY: number;
    origPanX: number;
    origPanY: number;
  }>({
    dragging: false,
    moved: false,
    startX: 0,
    startY: 0,
    origPanX: 0,
    origPanY: 0,
  });

  // Pre-render real SRTM Hillshade + Terrain Resistance raster into an offscreen canvas
  const terrainRaster = useMemo(() => {
    const [rows, cols] = bootstrap.grid_shape;
    const off = document.createElement('canvas');
    off.width = cols;
    off.height = rows;
    const octx = off.getContext('2d');
    if (!octx) return off;

    const img = octx.createImageData(cols, rows);
    const resGrid = prediction.resistance_vis.grid;
    const resRows = prediction.resistance_vis.rows;
    const resCols = prediction.resistance_vis.cols;

    for (let r = 0; r < rows; r++) {
      const rr = Math.min(resRows - 1, Math.floor((r / rows) * resRows));
      for (let c = 0; c < cols; c++) {
        const rc = Math.min(resCols - 1, Math.floor((c / cols) * resCols));
        const hs = (bootstrap.hillshade[r]?.[c] ?? 128) / 255;
        const elev = bootstrap.elevation_m[r]?.[c] ?? 950;
        const slope = bootstrap.slope_deg[r]?.[c] ?? 4;
        const resVal = resGrid[rr]?.[rc] ?? 0.2;

        // Hypsometric dark forest base color modulated by real DEM hillshade
        const elevNorm = Math.max(0, Math.min(1, (elev - 750) / 1350));
        let red = 12 + elevNorm * 24 + hs * 18;
        let grn = 28 + (1 - elevNorm * 0.4) * 26 + hs * 26;
        let blu = 22 + elevNorm * 14 + hs * 16;

        // Steep slope contour lines every 100m elevation
        if (Math.abs((elev % 100) - 50) > 46) {
          red += 7;
          grn += 9;
          blu += 7;
        }

        if (showResistance) {
          if (slope > 16 || resVal > 0.62) {
            // Steep cliff resistance hazard (Kalhatty escarpment & Moyar gorge)
            const t = Math.min(1, Math.max((resVal - 0.52) / 0.45, (slope - 15) / 22));
            red = red * (1 - t * 0.65) + 215 * (t * 0.65);
            grn = grn * (1 - t * 0.65) + 64 * (t * 0.65);
            blu = blu * (1 - t * 0.65) + 54 * (t * 0.65);
          } else if (resVal < 0.24) {
            // Gentle valley / water / crop-edge low-resistance corridor
            const t = (0.24 - resVal) / 0.24;
            red = red * (1 - t * 0.45) + 24 * (t * 0.45);
            grn = grn * (1 - t * 0.45) + 175 * (t * 0.45);
            blu = blu * (1 - t * 0.45) + 130 * (t * 0.45);
          }
        }

        const idx = (r * cols + c) * 4;
        img.data[idx] = Math.min(255, Math.max(0, Math.round(red)));
        img.data[idx + 1] = Math.min(255, Math.max(0, Math.round(grn)));
        img.data[idx + 2] = Math.min(255, Math.max(0, Math.round(blu)));
        img.data[idx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    return off;
  }, [bootstrap, prediction.resistance_vis, showResistance]);

  // Helper projection function between (lat, lon) and current canvas pixel coordinates
  const getTransform = (w: number, h: number) => {
    const { lat_north, lat_south, lon_west, lon_east } = bootstrap.bounds;
    const aspectGeo =
      ((lon_east - lon_west) * Math.cos((11.54 * Math.PI) / 180)) /
      (lat_north - lat_south);
    const aspectCanvas = w / h;

    let drawW = w;
    let drawH = h;
    if (aspectCanvas > aspectGeo) {
      drawW = h * aspectGeo;
    } else {
      drawH = w / aspectGeo;
    }
    drawW *= zoom;
    drawH *= zoom;
    const offsetX = (w - drawW) / 2 + pan.x;
    const offsetY = (h - drawH) / 2 + pan.y;

    const toXY = (lat: number, lon: number): [number, number] => {
      const nx = (lon - lon_west) / (lon_east - lon_west);
      const ny = (lat_north - lat) / (lat_north - lat_south);
      return [offsetX + nx * drawW, offsetY + ny * drawH];
    };

    const toLatLon = (px: number, py: number): [number, number] => {
      const nx = (px - offsetX) / drawW;
      const ny = (py - offsetY) / drawH;
      const lon = lon_west + nx * (lon_east - lon_west);
      const lat = lat_north - ny * (lat_north - lat_south);
      return [lat, lon];
    };

    return { drawW, drawH, offsetX, offsetY, toXY, toLatLon };
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let raf = 0;
    let tick = 0;

    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(320, Math.floor(rect.width));
      const h = Math.max(260, Math.floor(rect.height));
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      ctx.fillStyle = '#070c0a';
      ctx.fillRect(0, 0, w, h);

      const { drawW, drawH, offsetX, offsetY, toXY } = getTransform(w, h);
      if (isAnimating) {
        tick += 0.025;
      }

      // 1. Real DEM Topographic Relief + Resistance Raster
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(terrainRaster, offsetX, offsetY, drawW, drawH);

      // Subtle lat/lon tactical gridlines
      ctx.strokeStyle = 'rgba(255,255,255,0.06)';
      ctx.lineWidth = 1;
      for (const lat of [11.48, 11.52, 11.56, 11.60]) {
        const [x0, y0] = toXY(lat, bootstrap.bounds.lon_west);
        const [x1, y1] = toXY(lat, bootstrap.bounds.lon_east);
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      }
      for (const lon of [76.50, 76.55, 76.60, 76.65, 76.70]) {
        const [x0, y0] = toXY(bootstrap.bounds.lat_north, lon);
        const [x1, y1] = toXY(bootstrap.bounds.lat_south, lon);
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      }

      // 2. Waterways (Moyar River, Sigur Nullah, Thorapalli Stream)
      for (const river of bootstrap.waterways) {
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
        ctx.lineWidth = 3.2;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.beginPath();
        river.coords.forEach(([lon, lat], idx) => {
          const [x, y] = toXY(lat, lon);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        const mid = river.coords[Math.floor(river.coords.length / 2)];
        const [rx, ry] = toXY(mid[1], mid[0]);
        ctx.fillStyle = 'rgba(125, 211, 252, 0.85)';
        ctx.font = 'italic 10px Inter, sans-serif';
        ctx.fillText(river.name, rx + 5, ry - 4);
      }

      // 3. Base OSM Road Network
      for (const road of bootstrap.roads) {
        const isMajor =
          road.highway === 'trunk' ||
          road.highway === 'primary' ||
          road.highway === 'secondary';
        ctx.strokeStyle = isMajor
          ? 'rgba(148, 163, 184, 0.45)'
          : 'rgba(148, 163, 184, 0.16)';
        ctx.lineWidth = isMajor ? 2.6 : 1.0;
        ctx.beginPath();
        road.coords.forEach(([lon, lat], idx) => {
          const [x, y] = toXY(lat, lon);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }

      // 4. Village & Tea Estate Geo-Fences
      const estateAlertMap = new Map(
        prediction.shield.estate_alerts.map((a) => [a.estate_id, a])
      );
      if (showEstates) {
        for (const ev of bootstrap.estates_and_villages) {
          const [cx, cy] = toXY(ev.lat, ev.lon);
          const [edgeX] = toXY(
            ev.lat,
            ev.lon + ev.radius_m / (111000 * Math.cos((ev.lat * Math.PI) / 180))
          );
          const radPx = Math.max(10, Math.abs(edgeX - cx));
          const alert = estateAlertMap.get(ev.id);

          ctx.save();
          if (alert) {
            const pulse = 0.72 + 0.28 * Math.sin(tick * 2.2);
            ctx.fillStyle =
              alert.level === 'CRITICAL'
                ? `rgba(244, 63, 94, ${0.14 * pulse})`
                : `rgba(251, 191, 36, ${0.14 * pulse})`;
            ctx.strokeStyle =
              alert.level === 'CRITICAL' ? '#fb7185' : '#fbbf24';
            ctx.lineWidth = 2;
          } else {
            ctx.fillStyle = 'rgba(52, 211, 153, 0.05)';
            ctx.strokeStyle = 'rgba(52, 211, 153, 0.35)';
            ctx.lineWidth = 1.2;
          }
          ctx.setLineDash([5, 4]);
          ctx.beginPath();
          ctx.arc(cx, cy, radPx, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
        }
      }

      // 5. Highway 2km Segments + Automated Conflict Shield Intersections
      const hwAlertMap = new Map(
        prediction.shield.highway_alerts.map((a) => [a.segment_id, a])
      );
      if (showSegments) {
        for (const seg of bootstrap.highway_segments) {
          const alert = hwAlertMap.get(seg.id);
          ctx.save();
          if (alert) {
            const pulse = 0.65 + 0.35 * Math.sin(tick * 3.0);
            ctx.strokeStyle =
              alert.level === 'CRITICAL'
                ? `rgba(251, 113, 133, ${pulse})`
                : `rgba(251, 191, 36, ${pulse})`;
            ctx.lineWidth = alert.level === 'CRITICAL' ? 6.5 : 5;
            ctx.shadowColor =
              alert.level === 'CRITICAL' ? '#f43f5e' : '#f59e0b';
            ctx.shadowBlur = 12;
          } else {
            ctx.strokeStyle =
              seg.highway === 'NH-181'
                ? 'rgba(226, 232, 240, 0.42)'
                : 'rgba(148, 163, 184, 0.36)';
            ctx.lineWidth = 2.6;
          }
          ctx.beginPath();
          seg.coords.forEach(([lon, lat], idx) => {
            const [x, y] = toXY(lat, lon);
            if (idx === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          ctx.stroke();
          ctx.restore();
        }
      }

      // 6. Probability Heatmap Density Cells (30-min primary window)
      if (horizon === 'all' || horizon === '30m') {
        for (const cell of prediction.heatmap_30m) {
          const [cx, cy] = toXY(cell.lat, cell.lon);
          const alpha = Math.min(0.45, cell.intensity * 0.42);
          const rad = Math.max(4, (drawW / 178) * 1.45);
          ctx.fillStyle =
            cell.intensity > 0.62
              ? `rgba(244, 63, 94, ${alpha})`
              : cell.intensity > 0.28
                ? `rgba(251, 191, 36, ${alpha})`
                : `rgba(56, 189, 248, ${alpha * 0.75})`;
          ctx.beginPath();
          ctx.arc(cx, cy, rad, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // 7. Spatio-Temporal Movement Probability Cones (60m -> 30m -> 15m)
      const drawCone = (
        pts: [number, number][],
        fill: string,
        stroke: string,
        lineWidth: number,
        dash: number[] = []
      ) => {
        if (!pts || pts.length < 3) return;
        ctx.save();
        ctx.fillStyle = fill;
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lineWidth;
        if (dash.length) {
          ctx.setLineDash(dash);
          ctx.lineDashOffset = isAnimating ? -tick * 12 : 0;
        }
        ctx.beginPath();
        pts.forEach(([lon, lat], idx) => {
          const [x, y] = toXY(lat, lon);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      };

      if (horizon === 'all' || horizon === '60m') {
        drawCone(
          prediction.cones['60m'],
          'rgba(56, 189, 248, 0.10)',
          'rgba(56, 189, 248, 0.58)',
          1.5,
          [6, 5]
        );
      }
      if (horizon === 'all' || horizon === '30m') {
        const pulseW = 2.2 + 0.55 * Math.sin(tick * 2.2);
        drawCone(
          prediction.cones['30m'],
          'rgba(251, 191, 36, 0.18)',
          'rgba(251, 191, 36, 0.94)',
          pulseW,
          [8, 4]
        );
      }
      if (horizon === 'all' || horizon === '15m') {
        drawCone(
          prediction.cones['15m'],
          'rgba(244, 63, 94, 0.24)',
          'rgba(251, 113, 133, 0.95)',
          2.0
        );
      }

      // 8. Least-Cost GRU Trajectory Spine + Animated Flow Particles
      const spine = prediction.spine;
      if (spine.length >= 2) {
        ctx.save();
        ctx.strokeStyle = '#fde68a';
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        spine.forEach((pt, idx) => {
          const [x, y] = toXY(pt.lat, pt.lon);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        // Flowing particle dots along the predicted trajectory spine
        const flowOffset = isAnimating ? (tick * 0.45) % 1 : 0.5;
        for (let k = 0; k < 4; k++) {
          const u = (flowOffset + k * 0.25) % 1;
          const idxF = u * (spine.length - 1);
          const i0 = Math.floor(idxF);
          const i1 = Math.min(spine.length - 1, i0 + 1);
          const f = idxF - i0;
          const lat = spine[i0].lat + f * (spine[i1].lat - spine[i0].lat);
          const lon = spine[i0].lon + f * (spine[i1].lon - spine[i0].lon);
          const [px, py] = toXY(lat, lon);
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(px, py, 3.2, 0, Math.PI * 2);
          ctx.fill();
        }

        // Milestone markers (+15m, +30m, +60m)
        for (const pt of spine) {
          if (pt.t_min === 15 || pt.t_min === 30 || pt.t_min === 60) {
            const [mx, my] = toXY(pt.lat, pt.lon);
            ctx.fillStyle =
              pt.t_min === 30 ? '#fbbf24' : pt.t_min === 15 ? '#fb7185' : '#38bdf8';
            ctx.beginPath();
            ctx.arc(mx, my, 4.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = '#070c0a';
            ctx.strokeStyle = '#f8fafc';
            ctx.lineWidth = 1;
            ctx.fillRect(mx + 6, my - 9, 30, 14);
            ctx.fillStyle = '#f8fafc';
            ctx.font = 'bold 9.5px ui-monospace, monospace';
            ctx.fillText(`+${pt.t_min}m`, mx + 8, my + 1);
          }
        }
        ctx.restore();
      }

      // 9. Callout badge on primary Highway Shield Intersection with clean leader line
      const primaryAlert = prediction.shield.highway_alerts[0];
      if (primaryAlert) {
        const [ax, ay] = toXY(primaryAlert.midpoint.lat, primaryAlert.midpoint.lon);
        const tag = `${primaryAlert.segment_id} · LED ${primaryAlert.led_speed_kmh}km/h · ETA ${primaryAlert.eta_minutes}m`;
        ctx.save();
        ctx.font = 'bold 10.5px ui-monospace, monospace';
        const tw = ctx.measureText(tag).width + 14;
        // Offset pill toward bottom-left or top-left away from crowded node cluster
        const boxX = Math.max(12, Math.min(w - tw - 12, ax - tw - 18));
        const boxY = Math.max(38, Math.min(h - 52, ay + 18));

        // Leader line from highway midpoint to callout pill
        ctx.strokeStyle = primaryAlert.level === 'CRITICAL' ? '#fb7185' : '#fbbf24';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(boxX + tw * 0.75, boxY);
        ctx.stroke();

        ctx.fillStyle =
          primaryAlert.level === 'CRITICAL'
            ? 'rgba(136, 19, 55, 0.94)'
            : 'rgba(120, 53, 15, 0.92)';
        ctx.beginPath();
        ctx.roundRect(boxX, boxY, tw, 20, 5);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#fff';
        ctx.fillText(tag, boxX + 7, boxY + 13.5);
        ctx.restore();
      }

      // 10. Settlement & Tea Estate Labels (with smart directional offsets to avoid node collisions)
      const townOffsets: Record<string, [number, number, string]> = {
        Gudalur: [6, 12, 'Gudalur'],
        Thepakkadu: [6, -7, 'Theppakadu (MTR)'],
        Kargudi: [-44, 14, 'Kargudi'],
        Thorapalli: [8, 12, 'Thorapalli'],
        Masinagudi: [-26, 15, 'Masinagudi'],
        Mavanalla: [8, 4, 'Mavanalla'],
        Kalhatty: [8, 4, 'Kalhatty'],
        Vazhaithottam: [-68, 4, 'Vazhaithottam'],
      };
      for (const pl of bootstrap.places) {
        const spec = townOffsets[pl.name];
        if (!spec) continue;
        const [ox, oy, label] = spec;
        const [px, py] = toXY(pl.lat, pl.lon);
        ctx.fillStyle = 'rgba(241, 245, 249, 0.92)';
        ctx.beginPath();
        ctx.arc(px, py, 2.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = '600 10.5px Inter, sans-serif';
        ctx.strokeStyle = 'rgba(5, 10, 8, 0.88)';
        ctx.lineWidth = 3;
        ctx.strokeText(label, px + ox, py + oy);
        ctx.fillText(label, px + ox, py + oy);
      }

      // 11. 6 Sensor Nodes + Active Origin Pulse
      const nodeLabelDir: Record<string, [number, number]> = {
        'CP-N01': [8, -6],
        'CP-N02': [-46, -8],
        'CP-N03': [8, -8],
        'CP-N04': [-46, -8],
        'CP-N05': [8, -6],
        'CP-N06': [8, -6],
      };
      for (const node of bootstrap.nodes) {
        const [nx, ny] = toXY(node.lat, node.lon);
        const isActive = node.id === activeNodeId;
        if (isActive) {
          const rPulse = 10 + (isAnimating ? ((tick * 14) % 18) : 6);
          ctx.strokeStyle = 'rgba(52, 211, 153, 0.55)';
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(nx, ny, rPulse, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.fillStyle = isActive ? '#34d399' : '#1e293b';
        ctx.strokeStyle = isActive ? '#ecfdf5' : '#94a3b8';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(nx, ny, isActive ? 6.5 : 4.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        const [ldx, ldy] = nodeLabelDir[node.id] ?? [8, -6];
        ctx.font = 'bold 10px ui-monospace, monospace';
        ctx.strokeStyle = 'rgba(4, 9, 7, 0.92)';
        ctx.lineWidth = 3;
        ctx.strokeText(node.id, nx + ldx, ny + ldy);
        ctx.fillStyle = isActive ? '#6ee7b7' : '#cbd5e1';
        ctx.fillText(node.id, nx + ldx, ny + ldy);
      }

      // If custom origin differs from active node, mark it explicitly
      const activeNode = bootstrap.nodes.find((n) => n.id === activeNodeId);
      if (
        activeNode &&
        (Math.abs(prediction.origin.lat - activeNode.lat) > 0.002 ||
          Math.abs(prediction.origin.lon - activeNode.lon) > 0.002)
      ) {
        const [ox, oy] = toXY(prediction.origin.lat, prediction.origin.lon);
        ctx.fillStyle = '#fb7185';
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(ox, oy, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      if (isAnimating) {
        raf = requestAnimationFrame(draw);
      }
    };

    draw();
    return () => cancelAnimationFrame(raf);
  }, [
    bootstrap,
    prediction,
    terrainRaster,
    activeNodeId,
    isAnimating,
    showResistance,
    showEstates,
    showSegments,
    horizon,
    zoom,
    pan,
  ]);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    dragRef.current = {
      dragging: true,
      moved: false,
      startX: e.clientX,
      startY: e.clientY,
      origPanX: pan.x,
      origPanY: pan.y,
    };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragRef.current.dragging) return;
    const dx = e.clientX - dragRef.current.startX;
    const dy = e.clientY - dragRef.current.startY;
    if (Math.hypot(dx, dy) > 4) {
      dragRef.current.moved = true;
      setPan({ x: dragRef.current.origPanX + dx, y: dragRef.current.origPanY + dy });
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const wasClick = !dragRef.current.moved;
    dragRef.current.dragging = false;
    if (!wasClick || !canvasRef.current) return;

    const rect = canvasRef.current.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const { toXY, toLatLon } = getTransform(rect.width, rect.height);

    // Check if user clicked a sensor node first
    for (const node of bootstrap.nodes) {
      const [nx, ny] = toXY(node.lat, node.lon);
      if (Math.hypot(px - nx, py - ny) <= 16) {
        onSelectNode(node.id);
        return;
      }
    }

    // Otherwise inject custom detection point on map click
    const [lat, lon] = toLatLon(px, py);
    if (
      lat >= bootstrap.bounds.lat_south &&
      lat <= bootstrap.bounds.lat_north &&
      lon >= bootstrap.bounds.lon_west &&
      lon <= bootstrap.bounds.lon_east
    ) {
      onInjectPoint(lat, lon);
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.1 : 0.91;
    setZoom((z) => Math.min(3.4, Math.max(0.85, Number((z * factor).toFixed(2)))));
  };

  return (
    <section className="map-panel" aria-label="Step 2 Spatio-Temporal Trajectory Map">
      <div className="map-toolbar">
        <h2 className="panel-title">
          <Route size={15} aria-hidden="true" />
          Step 2 · GRU/HMM Trajectory &amp; Terrain Resistance Map
        </h2>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem', alignItems: 'center' }}>
          <button
            type="button"
            className="pill-btn"
            aria-pressed={showResistance}
            onClick={() => setShowResistance((v) => !v)}
            style={{ fontSize: '0.72rem', padding: '0.24rem 0.55rem' }}
          >
            <Layers size={12} aria-hidden="true" />
            Terrain Resistance
          </button>
          <button
            type="button"
            className="pill-btn"
            aria-pressed={showSegments}
            onClick={() => setShowSegments((v) => !v)}
            style={{ fontSize: '0.72rem', padding: '0.24rem 0.55rem' }}
          >
            <ShieldAlert size={12} aria-hidden="true" />
            2 km Stretches
          </button>
          <button
            type="button"
            className="pill-btn"
            aria-pressed={showEstates}
            onClick={() => setShowEstates((v) => !v)}
            style={{ fontSize: '0.72rem', padding: '0.24rem 0.55rem' }}
          >
            Estates
          </button>

          <div
            role="group"
            aria-label="Probability cone horizon"
            style={{ display: 'inline-flex', gap: '0.2rem', marginInlineStart: '0.25rem' }}
          >
            {(['all', '15m', '30m', '60m'] as HorizonView[]).map((hKey) => (
              <button
                key={hKey}
                type="button"
                className="pill-btn"
                aria-pressed={horizon === hKey}
                onClick={() => setHorizon(hKey)}
                style={{ fontSize: '0.71rem', padding: '0.22rem 0.48rem' }}
              >
                {hKey === 'all' ? 'All Cones' : hKey}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="map-canvas-wrap">
        <canvas
          ref={canvasRef}
          className="map-canvas"
          role="img"
          aria-label="Interactive topographic map of Nilgiris wildlife corridors showing 15, 30, and 60 minute movement probability cones intersecting NH-181 and MDR-700"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onWheel={handleWheel}
        />

        <div className="map-hint-chip">
          <Compass size={12} style={{ verticalAlign: 'middle', marginInlineEnd: 4 }} aria-hidden="true" />
          Click any node or forest point to project live trajectory · Drag to pan
        </div>

        <div className="map-zoom-controls">
          <button
            type="button"
            className="pill-btn"
            aria-label="Zoom in map"
            onClick={() => setZoom((z) => Math.min(3.4, Number((z * 1.2).toFixed(2))))}
            style={{ padding: '0.32rem' }}
          >
            <Plus size={14} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="pill-btn"
            aria-label="Zoom out map"
            onClick={() => setZoom((z) => Math.max(0.85, Number((z / 1.2).toFixed(2))))}
            style={{ padding: '0.32rem' }}
          >
            <Minus size={14} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="pill-btn"
            aria-label="Reset map view"
            onClick={() => {
              setZoom(1.34);
              setPan({ x: 0, y: 6 });
            }}
            style={{ padding: '0.32rem' }}
          >
            <LocateFixed size={14} aria-hidden="true" />
          </button>
        </div>

        <div className="map-legend">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#fb7185' }} />
            15m Core / Critical Crossing
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#fbbf24' }} />
            30m Conflict Cone
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#38bdf8' }} />
            60m Drift / Waterways
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#d74036' }} />
            Steep Cliff Barrier
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#18af82' }} />
            Low-Cost Corridor
          </span>
        </div>
      </div>
    </section>
  );
};

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Compass,
  Layers,
  LocateFixed,
  Minus,
  Plus,
  Route,
} from 'lucide-react';
import type {
  BootstrapPayload,
  CorridorBasemapMode,
  TrajectoryPrediction,
} from '../types';
import {
  ExpandSearch,
  MagneticButton,
  OriginMenu,
  SearchItemOption,
  TabPillGlide,
  ToggleSquash,
} from './MotionUI';

interface CorridorMapProps {
  bootstrap: BootstrapPayload;
  prediction: TrajectoryPrediction;
  activeNodeId: string;
  isAnimating: boolean;
  onSelectNode: (nodeId: string) => void;
  onInjectPoint: (lat: number, lon: number) => void;
}

type HorizonView = 'all' | '15m' | '30m' | '60m';

function lonToTileX(lon: number, z: number): number {
  return Math.floor(((lon + 180) / 360) * Math.pow(2, z));
}
function latToTileY(lat: number, z: number): number {
  const rad = (lat * Math.PI) / 180;
  return Math.floor(((1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2) * Math.pow(2, z));
}
function tileXToLon(x: number, z: number): number {
  return (x / Math.pow(2, z)) * 360 - 180;
}
function tileYToLat(y: number, z: number): number {
  const n = Math.PI - (2 * Math.PI * y) / Math.pow(2, z);
  return (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
}

function boxesOverlap(a: { x: number; y: number; w: number; h: number }, b: { x: number; y: number; w: number; h: number }, pad = 5) {
  return !(a.x + a.w + pad < b.x || b.x + b.w + pad < a.x || a.y + a.h + pad < b.y || b.y + b.h + pad < a.y);
}

export const CorridorMap: React.FC<CorridorMapProps> = ({
  bootstrap,
  prediction,
  activeNodeId,
  isAnimating,
  onSelectNode,
  onInjectPoint,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const staticCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const staticKeyRef = useRef<string>('');
  const tileCacheRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const [tileTick, setTileTick] = useState(0);

  const [basemapMode, setBasemapMode] = useState<CorridorBasemapMode>('google_topo');
  const [showResistance, setShowResistance] = useState(true);
  const [showReserves, setShowReserves] = useState(true);
  const [showEstates, setShowEstates] = useState(true);
  const [showSegments, setShowSegments] = useState(true);
  const [horizon, setHorizon] = useState<HorizonView>('all');

  const [zoom, setZoom] = useState(1.34);
  const [pan, setPan] = useState({ x: 0, y: 6 });
  const dragRef = useRef({
    dragging: false,
    moved: false,
    startX: 0,
    startY: 0,
    origPanX: 0,
    origPanY: 0,
  });

  const searchItems: SearchItemOption[] = useMemo(() => {
    const out: SearchItemOption[] = [];
    for (const n of bootstrap.nodes) {
      out.push({ id: `node:${n.id}`, label: `${n.id} · ${n.name}`, kind: 'NODE', lat: n.lat, lon: n.lon, nodeId: n.id });
    }
    for (const ev of bootstrap.estates_and_villages) {
      out.push({ id: `est:${ev.id}`, label: ev.name, kind: ev.type.toUpperCase(), lat: ev.lat, lon: ev.lon });
    }
    for (const seg of bootstrap.highway_segments.slice(0, 12)) {
      out.push({
        id: `hw:${seg.id}`,
        label: `${seg.id} (${seg.km_range})`,
        kind: seg.highway,
        lat: seg.midpoint.lat,
        lon: seg.midpoint.lon,
      });
    }
    for (const pl of bootstrap.places) {
      out.push({ id: `pl:${pl.name}`, label: pl.name, kind: pl.kind.toUpperCase(), lat: pl.lat, lon: pl.lon });
    }
    return out;
  }, [bootstrap]);

  // Pre-render real SRTM Hillshade + Terrain Resistance raster into offscreen canvas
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

        const elevNorm = Math.max(0, Math.min(1, (elev - 750) / 1350));
        let red = 12 + elevNorm * 24 + hs * 18;
        let grn = 28 + (1 - elevNorm * 0.4) * 26 + hs * 26;
        let blu = 22 + elevNorm * 14 + hs * 16;

        if (Math.abs((elev % 100) - 50) > 46) {
          red += 7;
          grn += 9;
          blu += 7;
        }

        if (showResistance) {
          if (slope > 16 || resVal > 0.62) {
            const t = Math.min(1, Math.max((resVal - 0.52) / 0.45, (slope - 15) / 22));
            red = red * (1 - t * 0.65) + 215 * (t * 0.65);
            grn = grn * (1 - t * 0.65) + 64 * (t * 0.65);
            blu = blu * (1 - t * 0.65) + 54 * (t * 0.65);
          } else if (resVal < 0.24) {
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

  const panToLatLon = (lat: number, lon: number, targetZoom = Math.max(zoom, 1.55)) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, rect.width);
    const h = Math.max(260, rect.height);
    const { lat_north, lat_south, lon_west, lon_east } = bootstrap.bounds;
    const aspectGeo = ((lon_east - lon_west) * Math.cos((11.54 * Math.PI) / 180)) / (lat_north - lat_south);
    const drawW = (w / h > aspectGeo ? h * aspectGeo : w) * targetZoom;
    const drawH = (w / h > aspectGeo ? h : w / aspectGeo) * targetZoom;
    const nx = (lon - lon_west) / (lon_east - lon_west);
    const ny = (lat_north - lat) / (lat_north - lat_south);
    setZoom(targetZoom);
    setPan({
      x: Math.round((0.5 - nx) * drawW),
      y: Math.round((0.5 - ny) * drawH),
    });
  };

  // Pre-render Heavy Static Corridor Basemap ONCE into offscreen canvas (eliminates 84-road redraw every animation frame)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    if (!staticCanvasRef.current) staticCanvasRef.current = document.createElement('canvas');
    const off = staticCanvasRef.current;

    const getTileImg = (key: string, url: string) => {
      const cache = tileCacheRef.current;
      if (cache.has(key)) return cache.get(key)!;
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => setTileTick((t) => t + 1);
      img.onerror = () => {
        (img as HTMLImageElement & { _err?: boolean })._err = true;
      };
      img.src = url;
      cache.set(key, img);
      return img;
    };

    let raf = 0;
    let tick = 0;

    const rebuildStaticBackdrop = (w: number, h: number, dpr: number) => {
      const sKey = `${w}x${h}@${dpr}:${zoom.toFixed(3)}:${pan.x.toFixed(1)},${pan.y.toFixed(1)}:${basemapMode}:${showResistance}:${showReserves}:${tileTick}:${prediction.origin.lat.toFixed(4)}`;
      const targetW = Math.round(w * dpr);
      const targetH = Math.round(h * dpr);
      if (staticKeyRef.current === sKey && off.width === targetW && off.height === targetH) return;
      staticKeyRef.current = sKey;
      off.width = targetW;
      off.height = targetH;

      const sctx = off.getContext('2d');
      if (!sctx) return;
      sctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      sctx.fillStyle = '#070c0a';
      sctx.fillRect(0, 0, w, h);

      const { drawW, drawH, offsetX, offsetY, toXY, toLatLon } = getTransform(w, h);

      // 1. Live Google Maps or NASA GIBS Tile Layer aligned cleanly onto canvas projection
      if (basemapMode !== 'dark_relief') {
        const [visLatN, visLonW] = toLatLon(0, 0);
        const [visLatS, visLonE] = toLatLon(w, h);
        const latMax = Math.min(82, Math.max(-82, visLatN));
        const latMin = Math.min(82, Math.max(-82, visLatS));

        const tileZ = basemapMode === 'nasa_satellite' ? 9 : Math.min(15, Math.max(11, Math.round(11.3 + Math.log2(zoom))));
        const txMin = lonToTileX(visLonW, tileZ);
        const txMax = lonToTileX(visLonE, tileZ);
        const tyMin = latToTileY(latMax, tileZ);
        const tyMax = latToTileY(latMin, tileZ);

        sctx.save();
        sctx.globalAlpha = basemapMode === 'nasa_satellite' ? 0.85 : 0.9;
        for (let tx = txMin; tx <= txMax; tx++) {
          for (let ty = tyMin; ty <= tyMax; ty++) {
            const url =
              basemapMode === 'google_topo'
                ? `https://mt${(tx + ty) & 3}.google.com/vt/lyrs=p&x=${tx}&y=${ty}&z=${tileZ}`
                : basemapMode === 'google_street'
                ? `https://mt${(tx + ty) & 3}.google.com/vt/lyrs=m&x=${tx}&y=${ty}&z=${tileZ}`
                : `https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_NOAA20_CorrectedReflectance_TrueColor/default/GoogleMapsCompatible_Level9/${tileZ}/${ty}/${tx}.jpg`;
            const img = getTileImg(`${basemapMode}:${tileZ}/${tx}/${ty}`, url);
            if (img.complete && !(img as HTMLImageElement & { _err?: boolean })._err && img.naturalWidth > 1) {
              const tLonW = tileXToLon(tx, tileZ);
              const tLonE = tileXToLon(tx + 1, tileZ);
              const tLatN = tileYToLat(ty, tileZ);
              const tLatS = tileYToLat(ty + 1, tileZ);
              const [x0, y0] = toXY(tLatN, tLonW);
              const [x1, y1] = toXY(tLatS, tLonE);
              sctx.drawImage(img, x0, y0, x1 - x0 + 0.8, y1 - y0 + 0.8);
            }
          }
        }
        sctx.restore();

        if (basemapMode === 'google_topo' || basemapMode === 'google_street') {
          sctx.fillStyle = 'rgba(6, 12, 10, 0.34)';
          sctx.fillRect(0, 0, w, h);
        }
      }

      // 2. Real DEM Hillshade & Terrain Resistance Blend
      sctx.save();
      sctx.globalAlpha = basemapMode === 'dark_relief' ? 0.98 : showResistance ? 0.44 : 0.22;
      sctx.imageSmoothingEnabled = true;
      sctx.drawImage(terrainRaster, offsetX, offsetY, drawW, drawH);
      sctx.restore();

      // Subtle lat/lon tactical gridlines
      sctx.strokeStyle = 'rgba(255,255,255,0.06)';
      sctx.lineWidth = 1;
      for (const lat of [11.48, 11.52, 11.56, 11.60]) {
        const [x0, y0] = toXY(lat, bootstrap.bounds.lon_west);
        const [x1, y1] = toXY(lat, bootstrap.bounds.lon_east);
        sctx.beginPath();
        sctx.moveTo(x0, y0);
        sctx.lineTo(x1, y1);
        sctx.stroke();
      }
      for (const lon of [76.50, 76.55, 76.60, 76.65, 76.70]) {
        const [x0, y0] = toXY(bootstrap.bounds.lat_north, lon);
        const [x1, y1] = toXY(bootstrap.bounds.lat_south, lon);
        sctx.beginPath();
        sctx.moveTo(x0, y0);
        sctx.lineTo(x1, y1);
        sctx.stroke();
      }

      // 3. Protected Reserve Boundaries (Mudumalai, Bandipur)
      if (showReserves && bootstrap.reserves?.length) {
        for (const res of bootstrap.reserves) {
          for (const ring of res.rings) {
            sctx.save();
            sctx.beginPath();
            ring.forEach((pt, idx) => {
              const [x, y] = toXY(pt[0], pt[1]);
              if (idx === 0) sctx.moveTo(x, y);
              else sctx.lineTo(x, y);
            });
            sctx.closePath();
            sctx.fillStyle = 'rgba(22, 163, 74, 0.08)';
            sctx.fill();
            sctx.strokeStyle = 'rgba(74, 222, 128, 0.48)';
            sctx.lineWidth = 1.4;
            sctx.setLineDash([6, 4]);
            sctx.stroke();
            sctx.restore();
          }
        }
      }

      // 4. Waterways (Moyar River, Sigur Nullah, Thorapalli Stream)
      for (const river of bootstrap.waterways) {
        sctx.strokeStyle = 'rgba(56, 189, 248, 0.62)';
        sctx.lineWidth = 3.0;
        sctx.lineCap = 'round';
        sctx.lineJoin = 'round';
        sctx.beginPath();
        river.coords.forEach(([lon, lat], idx) => {
          const [x, y] = toXY(lat, lon);
          if (idx === 0) sctx.moveTo(x, y);
          else sctx.lineTo(x, y);
        });
        sctx.stroke();

        const mid = river.coords[Math.floor(river.coords.length / 2)];
        const [rx, ry] = toXY(mid[1], mid[0]);
        sctx.fillStyle = 'rgba(125, 211, 252, 0.9)';
        sctx.font = 'italic 600 9.5px Inter, sans-serif';
        sctx.fillText(river.name, rx + 5, ry - 4);
      }

      // 5. Base OSM Road Network (casing + fill + Highway Shields)
      if (basemapMode === 'dark_relief' || basemapMode === 'nasa_satellite') {
        for (const road of bootstrap.roads) {
          const isMajor = road.highway === 'trunk' || road.highway === 'primary' || road.highway === 'secondary';
          sctx.strokeStyle = isMajor ? 'rgba(226, 232, 240, 0.42)' : 'rgba(148, 163, 184, 0.16)';
          sctx.lineWidth = isMajor ? 2.4 : 1.0;
          sctx.beginPath();
          road.coords.forEach(([lon, lat], idx) => {
            const [x, y] = toXY(lat, lon);
            if (idx === 0) sctx.moveTo(x, y);
            else sctx.lineTo(x, y);
          });
          sctx.stroke();
        }
      }

      // Highway Route Shields (NH-181, MDR-700)
      const placedBoxes: { x: number; y: number; w: number; h: number }[] = [];
      const seenRefs = new Set<string>();
      for (const seg of bootstrap.highway_segments) {
        if (seenRefs.has(seg.highway)) continue;
        const [mx, my] = toXY(seg.midpoint.lat, seg.midpoint.lon);
        sctx.font = '700 8.5px ui-monospace, monospace';
        const tw = sctx.measureText(seg.highway).width + 10;
        const box = { x: mx - tw / 2, y: my - 7, w: tw, h: 14 };
        if (placedBoxes.some((b) => boxesOverlap(box, b, 12))) continue;
        placedBoxes.push(box);
        seenRefs.add(seg.highway);
        sctx.fillStyle = seg.highway === 'NH-181' ? '#b45309' : '#0f766e';
        sctx.strokeStyle = '#f8fafc';
        sctx.lineWidth = 1;
        sctx.beginPath();
        sctx.roundRect(box.x, box.y, box.w, box.h, 3);
        sctx.fill();
        sctx.stroke();
        sctx.fillStyle = '#ffffff';
        sctx.fillText(seg.highway, box.x + 5, box.y + 10);
      }

      // 6. Settlement & Tea Estate Labels (with collision culling)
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
      sctx.font = '600 10.5px Inter, sans-serif';
      for (const pl of bootstrap.places) {
        const spec = townOffsets[pl.name];
        if (!spec) continue;
        const [ox, oy, label] = spec;
        const [px, py] = toXY(pl.lat, pl.lon);
        const tw = sctx.measureText(label).width;
        const box = { x: px + ox, y: py + oy - 10, w: tw, h: 13 };
        if (placedBoxes.some((b) => boxesOverlap(box, b, 4))) continue;
        placedBoxes.push(box);

        sctx.fillStyle = 'rgba(241, 245, 249, 0.94)';
        sctx.beginPath();
        sctx.arc(px, py, 2.8, 0, Math.PI * 2);
        sctx.fill();
        sctx.strokeStyle = 'rgba(5, 10, 8, 0.9)';
        sctx.lineWidth = 3;
        sctx.strokeText(label, px + ox, py + oy);
        sctx.fillText(label, px + ox, py + oy);
      }
    };

    const draw = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(320, Math.floor(rect.width));
      const h = Math.max(260, Math.floor(rect.height));
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }

      rebuildStaticBackdrop(w, h, dpr);

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(off, 0, 0, w, h);

      const { drawW, toXY } = getTransform(w, h);
      if (isAnimating) {
        tick += 0.025;
      }

      // Dynamic Layer A: Village & Tea Estate Geo-Fences
      const estateAlertMap = new Map(prediction.shield.estate_alerts.map((a) => [a.estate_id, a]));
      if (showEstates) {
        for (const ev of bootstrap.estates_and_villages) {
          const [cx, cy] = toXY(ev.lat, ev.lon);
          const [edgeX] = toXY(ev.lat, ev.lon + ev.radius_m / (111000 * Math.cos((ev.lat * Math.PI) / 180)));
          const radPx = Math.max(10, Math.abs(edgeX - cx));
          const alert = estateAlertMap.get(ev.id);

          ctx.save();
          if (alert) {
            const pulse = 0.72 + 0.28 * Math.sin(tick * 2.2);
            ctx.fillStyle =
              alert.level === 'CRITICAL' ? `rgba(244, 63, 94, ${0.14 * pulse})` : `rgba(251, 191, 36, ${0.14 * pulse})`;
            ctx.strokeStyle = alert.level === 'CRITICAL' ? '#fb7185' : '#fbbf24';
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

      // Dynamic Layer B: Highway 2km Segments (Fast dual-stroke glow replacing expensive shadowBlur!)
      const hwAlertMap = new Map(prediction.shield.highway_alerts.map((a) => [a.segment_id, a]));
      if (showSegments) {
        for (const seg of bootstrap.highway_segments) {
          const alert = hwAlertMap.get(seg.id);
          const traceSeg = () => {
            ctx.beginPath();
            seg.coords.forEach(([lon, lat], idx) => {
              const [x, y] = toXY(lat, lon);
              if (idx === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            });
          };

          ctx.save();
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          if (alert) {
            const pulse = 0.65 + 0.35 * Math.sin(tick * 3.0);
            traceSeg();
            ctx.strokeStyle =
              alert.level === 'CRITICAL' ? `rgba(244, 63, 94, ${0.26 * pulse})` : `rgba(245, 158, 11, ${0.24 * pulse})`;
            ctx.lineWidth = alert.level === 'CRITICAL' ? 12 : 9.5;
            ctx.stroke();

            traceSeg();
            ctx.strokeStyle =
              alert.level === 'CRITICAL' ? `rgba(251, 113, 133, ${pulse})` : `rgba(251, 191, 36, ${pulse})`;
            ctx.lineWidth = alert.level === 'CRITICAL' ? 5.5 : 4.2;
            ctx.stroke();
          } else {
            traceSeg();
            ctx.strokeStyle = seg.highway === 'NH-181' ? 'rgba(226, 232, 240, 0.42)' : 'rgba(148, 163, 184, 0.34)';
            ctx.lineWidth = 2.4;
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      // Dynamic Layer C: Probability Heatmap Density Cells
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

      // Dynamic Layer D: Probability Cones
      const drawCone = (pts: [number, number][], fill: string, stroke: string, lineWidth: number, dash: number[] = []) => {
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
        drawCone(prediction.cones['60m'], 'rgba(56, 189, 248, 0.10)', 'rgba(56, 189, 248, 0.58)', 1.5, [6, 5]);
      }
      if (horizon === 'all' || horizon === '30m') {
        const pulseW = 2.2 + 0.55 * Math.sin(tick * 2.2);
        drawCone(prediction.cones['30m'], 'rgba(251, 191, 36, 0.18)', 'rgba(251, 191, 36, 0.94)', pulseW, [8, 4]);
      }
      if (horizon === 'all' || horizon === '15m') {
        drawCone(prediction.cones['15m'], 'rgba(244, 63, 94, 0.24)', 'rgba(251, 113, 133, 0.95)', 2.0);
      }

      // Dynamic Layer E: GRU Trajectory Spine & Flow Particles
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
          ctx.arc(px, py, 3.1, 0, Math.PI * 2);
          ctx.fill();
        }

        for (const pt of spine) {
          if (pt.t_min === 15 || pt.t_min === 30 || pt.t_min === 60) {
            const [mx, my] = toXY(pt.lat, pt.lon);
            ctx.fillStyle = pt.t_min === 30 ? '#fbbf24' : pt.t_min === 15 ? '#fb7185' : '#38bdf8';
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

      // Dynamic Layer F: Callout badge on primary Highway Shield intersection
      const primaryAlert = prediction.shield.highway_alerts[0];
      if (primaryAlert) {
        const [ax, ay] = toXY(primaryAlert.midpoint.lat, primaryAlert.midpoint.lon);
        const tag = `${primaryAlert.segment_id} · LED ${primaryAlert.led_speed_kmh}km/h · ETA ${primaryAlert.eta_minutes}m`;
        ctx.save();
        ctx.font = 'bold 10.5px ui-monospace, monospace';
        const tw = ctx.measureText(tag).width + 14;
        const boxX = Math.max(12, Math.min(w - tw - 12, ax - tw - 18));
        const boxY = Math.max(46, Math.min(h - 52, ay + 18));

        ctx.strokeStyle = primaryAlert.level === 'CRITICAL' ? '#fb7185' : '#fbbf24';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(boxX + tw * 0.75, boxY);
        ctx.stroke();

        ctx.fillStyle = primaryAlert.level === 'CRITICAL' ? 'rgba(136, 19, 55, 0.94)' : 'rgba(120, 53, 15, 0.92)';
        ctx.beginPath();
        ctx.roundRect(boxX, boxY, tw, 20, 5);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#fff';
        ctx.fillText(tag, boxX + 7, boxY + 13.5);
        ctx.restore();
      }

      // Dynamic Layer G: 6 Sensor Nodes + Active Origin Pulse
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
          const rPulse = 10 + (isAnimating ? (tick * 14) % 18 : 6);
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

      const activeNode = bootstrap.nodes.find((n) => n.id === activeNodeId);
      if (
        activeNode &&
        (Math.abs(prediction.origin.lat - activeNode.lat) > 0.002 || Math.abs(prediction.origin.lon - activeNode.lon) > 0.002)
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
    basemapMode,
    showResistance,
    showReserves,
    showEstates,
    showSegments,
    horizon,
    zoom,
    pan,
    tileTick,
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

    for (const node of bootstrap.nodes) {
      const [nx, ny] = toXY(node.lat, node.lon);
      if (Math.hypot(px - nx, py - ny) <= 16) {
        onSelectNode(node.id);
        return;
      }
    }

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
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.55rem', flexWrap: 'wrap' }}>
          <h2 className="panel-title">
            <Route size={15} aria-hidden="true" />
            Step 2 · Corridor Map
          </h2>

          <TabPillGlide<CorridorBasemapMode>
            className="cp-pill-group"
            btnClassName="pill-btn compact"
            ariaLabel="Corridor map reference style"
            value={basemapMode}
            onChange={setBasemapMode}
            items={[
              { id: 'google_topo', label: 'Google Topo' },
              { id: 'google_street', label: 'Google Street' },
              { id: 'nasa_satellite', label: 'NASA VIIRS' },
              { id: 'dark_relief', label: 'SRTM Dark' },
            ]}
          />
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.38rem', alignItems: 'center' }}>
          <ExpandSearch
            items={searchItems}
            placeholder="Find node, estate, NH-181 or lat, lon…"
            onSelect={(item) => {
              if (item.nodeId) onSelectNode(item.nodeId);
              panToLatLon(item.lat, item.lon);
            }}
            onCoordsSubmit={(lat, lon) => {
              panToLatLon(lat, lon);
              onInjectPoint(lat, lon);
            }}
          />

          <TabPillGlide<HorizonView>
            className="cp-pill-group"
            btnClassName="pill-btn compact"
            ariaLabel="Probability cone horizon"
            value={horizon}
            onChange={setHorizon}
            items={[
              { id: 'all', label: 'All Cones' },
              { id: '15m', label: '15m' },
              { id: '30m', label: '30m' },
              { id: '60m', label: '60m' },
            ]}
          />

          <OriginMenu
            triggerClassName="pill-btn compact"
            triggerLabel={
              <>
                <Layers size={12} aria-hidden="true" />
                <span>Layers</span>
              </>
            }
          >
            {() => (
              <div className="origin-menu-list">
                <div className="origin-menu-heading">Corridor Reference Layers</div>
                <ToggleSquash checked={showResistance} onChange={() => setShowResistance((v) => !v)} label="Terrain Resistance Heatmap" />
                <ToggleSquash checked={showReserves} onChange={() => setShowReserves((v) => !v)} label="Mudumalai / Bandipur Reserves" />
                <ToggleSquash checked={showSegments} onChange={() => setShowSegments((v) => !v)} label="2 km Highway Stretches" />
                <ToggleSquash checked={showEstates} onChange={() => setShowEstates((v) => !v)} label="Village & Estate Geo-Fences" />
              </div>
            )}
          </OriginMenu>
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
          <MagneticButton
            type="button"
            className="pill-btn"
            aria-label="Zoom in map"
            onClick={() => setZoom((z) => Math.min(3.4, Number((z * 1.2).toFixed(2))))}
            style={{ padding: '0.32rem' }}
          >
            <Plus size={14} aria-hidden="true" />
          </MagneticButton>
          <MagneticButton
            type="button"
            className="pill-btn"
            aria-label="Zoom out map"
            onClick={() => setZoom((z) => Math.max(0.85, Number((z / 1.2).toFixed(2))))}
            style={{ padding: '0.32rem' }}
          >
            <Minus size={14} aria-hidden="true" />
          </MagneticButton>
          <MagneticButton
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
          </MagneticButton>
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

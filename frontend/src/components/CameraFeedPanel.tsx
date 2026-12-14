import React, { useState } from 'react';
import {
  Camera,
  Cpu,
  Eye,
  Flame,
  Radio,
  Thermometer,
  Wind,
} from 'lucide-react';
import type {
  NeuralInferResponse,
  ScenarioPreset,
  SensorNode,
  TrajectoryPrediction,
} from '../types';

interface CameraFeedPanelProps {
  nodes: SensorNode[];
  activeNodeId: string;
  species: ScenarioPreset['species'];
  herdSize: number;
  behavior: ScenarioPreset['behavior'];
  headingDeg: number;
  visibilityM: number;
  imageFile: string;
  prediction: TrajectoryPrediction;
  neuralResult: NeuralInferResponse | null;
  neuralLoading: boolean;
  onSelectNode: (nodeId: string) => void;
  onChangeParams: (patch: {
    species?: ScenarioPreset['species'];
    herdSize?: number;
    behavior?: ScenarioPreset['behavior'];
    headingDeg?: number;
    visibilityM?: number;
  }) => void;
  onRunNeuralInfer: () => void;
}

const DEFAULT_BOXES: Record<
  string,
  { label: string; conf: number; box: [number, number, number, number] }[]
> = {
  elephant: [{ label: 'elephant', conf: 0.89, box: [0.11, 0.43, 0.57, 0.47] }],
  leopard: [{ label: 'leopard', conf: 0.86, box: [0.33, 0.44, 0.34, 0.30] }],
  gaur: [
    { label: 'gaur_cow', conf: 0.88, box: [0.26, 0.50, 0.14, 0.21] },
    { label: 'gaur_bull', conf: 0.91, box: [0.43, 0.47, 0.13, 0.22] },
    { label: 'gaur_subadult', conf: 0.82, box: [0.58, 0.51, 0.14, 0.19] },
  ],
  sloth_bear: [{ label: 'sloth_bear', conf: 0.84, box: [0.31, 0.35, 0.58, 0.20] }],
};

export const CameraFeedPanel: React.FC<CameraFeedPanelProps> = ({
  nodes,
  activeNodeId,
  species,
  herdSize,
  behavior,
  headingDeg,
  visibilityM,
  imageFile,
  prediction,
  neuralResult,
  neuralLoading,
  onSelectNode,
  onChangeParams,
  onRunNeuralInfer,
}) => {
  const [thermalFilter, setThermalFilter] = useState(false);

  const isFogDegraded = visibilityM < 300;
  const fogOpacity = Math.max(0, Math.min(0.82, (420 - visibilityM) / 420));

  const displayBoxes =
    neuralResult && neuralResult.vision.boxes.length > 0
      ? neuralResult.vision.boxes.map((b) => ({
          label: b.label,
          conf: b.confidence,
          box: b.bbox_norm,
        }))
      : DEFAULT_BOXES[species] ?? DEFAULT_BOXES.elephant;

  const boxColor =
    behavior === 'agitated_running' ? '#fb7185' : '#34d399';

  const imgFilter = thermalFilter
    ? 'contrast(1.35) saturate(1.4) hue-rotate(195deg) brightness(0.95)'
    : isFogDegraded
      ? `blur(${Math.min(4.5, (300 - visibilityM) / 65).toFixed(1)}px) contrast(${Math.max(0.58, visibilityM / 360).toFixed(2)})`
      : 'contrast(1.06)';

  return (
    <section className="panel" aria-label="Step 1 Multimodal Camera-Trap Layer">
      <div className="panel-header">
        <h2 className="panel-title">
          <Camera size={15} aria-hidden="true" />
          Step 1 · Forest-Edge Sensor Nodes
        </h2>
        <span className="panel-sub mono">
          {prediction.node.id} · {prediction.origin.elev_m}m ASL · Slope{' '}
          {prediction.origin.slope_deg}°
        </span>
      </div>

      {/* 6 Forest-Edge Nodes */}
      <div className="node-grid" role="group" aria-label="Nilgiri forest-edge sensor nodes">
        {nodes.map((node) => {
          const active = node.id === activeNodeId;
          return (
            <button
              key={node.id}
              type="button"
              className="node-chip"
              aria-pressed={active}
              onClick={() => onSelectNode(node.id)}
            >
              <span className="node-chip-top">
                <span className="mono">{node.id}</span>
                <span
                  style={{
                    color: active
                      ? 'var(--accent-emerald)'
                      : 'var(--text-muted)',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: '0.2rem',
                  }}
                >
                  <Radio size={11} aria-hidden="true" />
                  {active ? 'LIVE' : 'IDLE'}
                </span>
              </span>
              <span className="node-chip-name">{node.name}</span>
            </button>
          );
        })}
      </div>

      {/* Camera Trap Live Frame + YOLO/MegaDetector Overlays */}
      <div className="cam-viewport">
        <img
          src={`/media/${imageFile}`}
          alt={`Camera trap feed from ${prediction.node.name} showing ${prediction.species.common_name}`}
          className="cam-image"
          style={{ filter: imgFilter }}
        />

        {/* Dynamic Fog Attenuation Layer */}
        {fogOpacity > 0.02 && !thermalFilter && (
          <div
            aria-hidden="true"
            style={{
              position: 'absolute',
              inset: 0,
              background: `radial-gradient(circle at 50% 55%, rgba(205,220,214,${(
                fogOpacity * 0.72
              ).toFixed(2)}), rgba(185,204,198,${fogOpacity.toFixed(2)}))`,
              pointerEvents: 'none',
            }}
          />
        )}

        {/* Bounding Box SVG Overlay */}
        <svg
          className="cam-svg-overlay"
          viewBox="0 0 1000 562"
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          {displayBoxes.map((b, idx) => {
            const x = b.box[0] * 1000;
            const y = b.box[1] * 562;
            const w = b.box[2] * 1000;
            const h = b.box[3] * 562;
            const effConf = isFogDegraded
              ? Math.max(0.11, Number((b.conf * (visibilityM / 350)).toFixed(2)))
              : b.conf;
            const labelTxt = `${b.label.toUpperCase()} ${(effConf * 100).toFixed(0)}%`;
            return (
              <g key={`${b.label}-${idx}`}>
                <rect
                  x={x}
                  y={y}
                  width={w}
                  height={h}
                  fill="none"
                  stroke={boxColor}
                  strokeWidth={3}
                  strokeDasharray={isFogDegraded ? '8 5' : undefined}
                />
                <rect
                  x={x}
                  y={Math.max(4, y - 26)}
                  width={Math.max(135, labelTxt.length * 10.5)}
                  height={24}
                  rx={4}
                  fill="rgba(7, 12, 10, 0.88)"
                  stroke={boxColor}
                  strokeWidth={1.5}
                />
                <text
                  x={x + 8}
                  y={Math.max(20, y - 9)}
                  fill="#f8fafc"
                  fontSize="14"
                  fontFamily="ui-monospace, monospace"
                  fontWeight="700"
                >
                  {labelTxt}
                </text>
              </g>
            );
          })}
        </svg>

        <div className="cam-hud-top">
          <span className="cam-hud-pill mono">
            <span className="rec-dot anim-pulse" />
            {prediction.node.id} ·{' '}
            {neuralResult
              ? `${neuralResult.vision.engine} (${neuralResult.vision.latency_ms}ms)`
              : prediction.node.camera_model}
          </span>
          <span
            className="cam-hud-pill"
            style={{
              borderColor:
                behavior === 'agitated_running'
                  ? 'rgba(251,113,133,0.75)'
                  : 'rgba(52,211,153,0.7)',
            }}
          >
            {behavior === 'agitated_running' ? (
              <Flame size={12} color="#fb7185" aria-hidden="true" />
            ) : (
              <Eye size={12} color="#34d399" aria-hidden="true" />
            )}
            {prediction.species.behavior_label}
          </span>
        </div>

        <div className="cam-hud-bottom">
          <span className="cam-hud-pill mono">
            HERD: {herdSize} · SPD: {prediction.gru_kinematics.effective_speed_kmh} km/h ·
            HDG: {Math.round(prediction.gru_kinematics.effective_bearing_deg)}°
          </span>
          <span className="cam-hud-pill mono">
            VIS: {visibilityM}m {isFogDegraded ? '(FOG FAILOVER)' : '(CLEAR)'}
          </span>
        </div>
      </div>

      {/* Multimodal Simulation Controls */}
      <div className="controls-grid">
        <div className="control-field">
          <label htmlFor="species-select">Detected Species</label>
          <select
            id="species-select"
            className="control-select"
            value={species}
            onChange={(e) =>
              onChangeParams({
                species: e.target.value as ScenarioPreset['species'],
              })
            }
          >
            <option value="elephant">Asian Elephant (Elephas maximus)</option>
            <option value="leopard">Indian Leopard (Panthera pardus)</option>
            <option value="gaur">Indian Gaur (Bos gaurus)</option>
            <option value="sloth_bear">Sloth Bear (Melursus ursinus)</option>
          </select>
        </div>

        <div className="control-field">
          <label>Behavioral State</label>
          <div className="behavior-toggle" role="group" aria-label="Behavioral state">
            <button
              type="button"
              className="pill-btn"
              aria-pressed={behavior === 'calm_grazing'}
              onClick={() => onChangeParams({ behavior: 'calm_grazing' })}
              style={{ justifyContent: 'center', fontSize: '0.73rem', padding: '0.28rem 0.4rem' }}
            >
              Calm Grazing
            </button>
            <button
              type="button"
              className="pill-btn danger"
              aria-pressed={behavior === 'agitated_running'}
              onClick={() => onChangeParams({ behavior: 'agitated_running' })}
              style={{ justifyContent: 'center', fontSize: '0.73rem', padding: '0.28rem 0.4rem' }}
            >
              Agitated / Run
            </button>
          </div>
        </div>

        <div className="control-field">
          <label htmlFor="heading-slider">
            <span>GRU Trajectory Bearing</span>
            <span className="mono">{headingDeg}°</span>
          </label>
          <input
            id="heading-slider"
            type="range"
            min={0}
            max={355}
            step={5}
            value={headingDeg}
            className="control-range"
            onChange={(e) =>
              onChangeParams({ headingDeg: Number(e.target.value) })
            }
          />
        </div>

        <div className="control-field">
          <label htmlFor="visibility-slider">
            <span>
              <Wind size={11} style={{ verticalAlign: 'middle' }} aria-hidden="true" />{' '}
              Fog Visibility
            </span>
            <span className="mono">{visibilityM} m</span>
          </label>
          <input
            id="visibility-slider"
            type="range"
            min={30}
            max={1500}
            step={15}
            value={visibilityM}
            className="control-range"
            onChange={(e) =>
              onChangeParams({ visibilityM: Number(e.target.value) })
            }
          />
        </div>

        <div className="control-field">
          <label htmlFor="herd-slider">
            <span>Herd Size Estimate</span>
            <span className="mono">{herdSize} ind.</span>
          </label>
          <input
            id="herd-slider"
            type="range"
            min={1}
            max={12}
            step={1}
            value={herdSize}
            className="control-range"
            onChange={(e) =>
              onChangeParams({ herdSize: Number(e.target.value) })
            }
          />
        </div>

        <div
          className="control-field"
          style={{ flexDirection: 'row', alignItems: 'flex-end', gap: '0.4rem' }}
        >
          <button
            type="button"
            className="pill-btn"
            aria-pressed={thermalFilter}
            onClick={() => setThermalFilter((v) => !v)}
            style={{ flex: 1, justifyContent: 'center', fontSize: '0.72rem', whiteSpace: 'nowrap', padding: '0.3rem 0.45rem' }}
          >
            <Thermometer size={13} aria-hidden="true" />
            {thermalFilter ? 'IR On' : 'Thermal IR'}
          </button>
          <button
            type="button"
            className="pill-btn active"
            disabled={neuralLoading}
            onClick={onRunNeuralInfer}
            style={{ flex: 1.5, justifyContent: 'center', fontSize: '0.72rem', whiteSpace: 'nowrap', padding: '0.3rem 0.45rem' }}
          >
            <Cpu size={13} aria-hidden="true" />
            {neuralLoading ? 'Running…' : 'Run YOLOv8+AST'}
          </button>
        </div>
      </div>
    </section>
  );
};

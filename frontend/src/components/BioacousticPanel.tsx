import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  AudioLines,
  Volume2,
  VolumeX,
} from 'lucide-react';
import type {
  AudioClassItem,
  NeuralInferResponse,
  ScenarioPreset,
  SpectrogramPayload,
  TrajectoryPrediction,
} from '../types';

interface BioacousticPanelProps {
  audioFile: string;
  audioClasses: AudioClassItem[];
  spectrogram: SpectrogramPayload | null;
  prediction: TrajectoryPrediction;
  neuralResult: NeuralInferResponse | null;
  scenarios: ScenarioPreset[];
  activeScenarioId: string;
  isAnimating: boolean;
  onSelectScenario: (scenarioId: string) => void;
}

export const BioacousticPanel: React.FC<BioacousticPanelProps> = ({
  audioFile,
  audioClasses,
  spectrogram,
  prediction,
  neuralResult,
  scenarios,
  activeScenarioId,
  isAnimating,
  onSelectScenario,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [playingAudio, setPlayingAudio] = useState(false);

  // Stop audio when clip switches
  useEffect(() => {
    setPlayingAudio(false);
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
  }, [audioFile]);

  // Draw real FFT spectrogram + animated telemetry playhead
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !spectrogram) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let raf = 0;
    let phase = 0;

    const render = () => {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(240, Math.floor(rect.width));
      const h = Math.max(96, Math.floor(rect.height));
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      ctx.fillStyle = '#060c09';
      ctx.fillRect(0, 0, w, h);

      const { bins, cols, matrix } = spectrogram;
      const cellW = w / cols;
      const cellH = h / bins;

      for (let b = 0; b < bins; b++) {
        const y = h - (b + 1) * cellH;
        for (let c = 0; c < cols; c++) {
          const val = matrix[b]?.[c] ?? 0;
          // Emerald -> Cyan -> Amber/Orange acoustic energy ramp
          let r = 8;
          let g = 24;
          let bl = 20;
          if (val > 0.72) {
            const t = (val - 0.72) / 0.28;
            r = Math.round(240 + t * 15);
            g = Math.round(145 + t * 90);
            bl = Math.round(35 + t * 80);
          } else if (val > 0.35) {
            const t = (val - 0.35) / 0.37;
            r = Math.round(20 + t * 220);
            g = Math.round(180 - t * 35);
            bl = Math.round(160 - t * 125);
          } else {
            const t = val / 0.35;
            r = Math.round(7 + t * 13);
            g = Math.round(18 + t * 162);
            bl = Math.round(15 + t * 145);
          }
          ctx.fillStyle = `rgb(${r},${g},${bl})`;
          ctx.fillRect(c * cellW, y, Math.ceil(cellW), Math.ceil(cellH));
        }
      }

      // 1.5 kHz - 7.5 kHz Biophony band guide lines
      ctx.strokeStyle = 'rgba(255,255,255,0.16)';
      ctx.setLineDash([4, 4]);
      const yBioLow = h * (1 - 1500 / spectrogram.freq_max_hz);
      ctx.beginPath();
      ctx.moveTo(0, yBioLow);
      ctx.lineTo(w, yBioLow);
      ctx.stroke();
      ctx.setLineDash([]);

      // Moving playhead sweep
      if (isAnimating) {
        phase = (phase + 0.0045) % 1;
      }
      const px = phase * w;
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();

      ctx.fillStyle = 'rgba(226, 232, 240, 0.78)';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText(`0–${(spectrogram.freq_max_hz / 1000).toFixed(1)} kHz FFT`, 8, 13);
      ctx.fillText('1.5 kHz Biophony Threshold', 8, Math.max(26, yBioLow - 4));

      if (isAnimating) {
        raf = requestAnimationFrame(render);
      }
    };

    render();
    return () => cancelAnimationFrame(raf);
  }, [spectrogram, isAnimating]);

  const toggleAudio = () => {
    const el = audioRef.current;
    if (!el) return;
    if (playingAudio) {
      el.pause();
      setPlayingAudio(false);
    } else {
      el.play().then(() => setPlayingAudio(true)).catch(() => setPlayingAudio(false));
    }
  };

  const dz = spectrogram?.deadzone;
  const fusionWeights = prediction.fusion.weights;
  const shownClasses =
    neuralResult && neuralResult.audio.classes.length > 0
      ? neuralResult.audio.classes
      : audioClasses;

  return (
    <>
      <section className="panel" aria-label="Bioacoustic Classifier and Multimodal Fusion">
        <div className="panel-header">
          <h2 className="panel-title">
            <AudioLines size={15} aria-hidden="true" />
            Acoustic Array · YAMNet / AST + Dead-Zone
          </h2>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
            {dz?.deadzone_flagged && (
              <span className="status-badge critical">
                <AlertTriangle size={12} aria-hidden="true" />
                DEAD-ZONE ({dz.silence_drop_ratio})
              </span>
            )}
            <button
              type="button"
              className="pill-btn"
              aria-pressed={playingAudio}
              onClick={toggleAudio}
              style={{ fontSize: '0.72rem', padding: '0.24rem 0.55rem' }}
            >
              {playingAudio ? (
                <Volume2 size={13} aria-hidden="true" />
              ) : (
                <VolumeX size={13} aria-hidden="true" />
              )}
              {playingAudio ? 'Mute' : 'Listen WAV'}
            </button>
          </div>
        </div>

        <audio
          ref={audioRef}
          src={`/media/${audioFile}`}
          onEnded={() => setPlayingAudio(false)}
        />

        <canvas
          ref={canvasRef}
          className="spectrogram-canvas"
          role="img"
          aria-label={`Live FFT bioacoustic spectrogram for ${audioFile}`}
        />

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: '1fr 1fr',
            gap: '0.75rem',
          }}
        >
          {/* Audio Classification Scores */}
          <div>
            <div
              className="panel-sub"
              style={{ fontWeight: 700, marginBlockEnd: '0.35rem' }}
            >
              {neuralResult && neuralResult.audio.classes.length > 0
                ? `AST-AudioSet (${neuralResult.audio.latency_ms}ms)`
                : 'Audio Event Confidence'}
            </div>
            <div className="metric-bars">
              {shownClasses.slice(0, 4).map((cls) => (
                <div className="metric-row" key={cls.label}>
                  <span
                    title={cls.label}
                    style={{
                      whiteSpace: 'nowrap',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                    }}
                  >
                    {cls.label}
                  </span>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{
                        inlineSize: `${Math.round(cls.score * 100)}%`,
                        background:
                          cls.score > 0.75
                            ? 'var(--accent-amber)'
                            : 'var(--accent-cyan)',
                      }}
                    />
                  </div>
                  <span className="mono" style={{ textAlign: 'end' }}>
                    {Math.round(cls.score * 100)}%
                  </span>
                </div>
              ))}
            </div>
          </div>

          {/* Fog-Resilient Multimodal Weighting */}
          <div>
            <div
              className="panel-sub"
              style={{ fontWeight: 700, marginBlockEnd: '0.35rem' }}
            >
              Fusion Weights (
              {prediction.fusion.mode === 'FOG_ACOUSTIC_PRIORITY'
                ? 'Fog Acoustic Mode'
                : 'Clear Multimodal'}
              )
            </div>
            <div className="metric-bars">
              {[
                {
                  name: 'Vision (YOLOv8)',
                  val: fusionWeights.vision_cv,
                  color: 'var(--accent-emerald)',
                },
                {
                  name: 'Audio (AST/YAMNet)',
                  val: fusionWeights.acoustic_ml,
                  color: 'var(--accent-cyan)',
                },
                {
                  name: 'Dead-Zone Index',
                  val: fusionWeights.deadzone_index,
                  color: 'var(--accent-crimson)',
                },
                {
                  name: 'Thermal IR',
                  val: fusionWeights.thermal_ir,
                  color: 'var(--accent-amber)',
                },
              ].map((m) => (
                <div className="metric-row" key={m.name}>
                  <span>{m.name}</span>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{
                        inlineSize: `${Math.round(m.val * 100)}%`,
                        background: m.color,
                      }}
                    />
                  </div>
                  <span className="mono" style={{ textAlign: 'end' }}>
                    {Math.round(m.val * 100)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Border Detection Feed */}
      <section className="panel" aria-label="Border Sensor Trigger Stream">
        <div className="panel-header">
          <h2 className="panel-title">
            <Activity size={15} aria-hidden="true" />
            Nilgiri Forest-Border Event Stream
          </h2>
          <span className="panel-sub">Click to jump sensor focus</span>
        </div>
        <ul className="event-feed-list">
          {scenarios.map((sc) => {
            const active = sc.id === activeScenarioId;
            return (
              <li key={sc.id}>
                <button
                  type="button"
                  className={`event-feed-btn ${active ? 'active' : ''}`}
                  onClick={() => onSelectScenario(sc.id)}
                >
                  <span>
                    <strong className="mono">{sc.node_id}</strong> ·{' '}
                    {sc.title}
                  </span>
                  <span
                    className={`status-badge ${
                      sc.behavior === 'agitated_running' ? 'critical' : 'watch'
                    }`}
                    style={{ padding: '0.12rem 0.45rem', fontSize: '0.68rem' }}
                  >
                    {sc.behavior === 'agitated_running' ? 'FAST' : 'CALM'}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      </section>
    </>
  );
};

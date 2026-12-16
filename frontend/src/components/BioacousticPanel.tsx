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
import { MagneticButton, SkeletonBlock } from './MotionUI';

interface BioacousticPanelProps {
  audioFile: string;
  audioClasses: AudioClassItem[];
  spectrogram: SpectrogramPayload | null;
  prediction: TrajectoryPrediction;
  neuralResult: NeuralInferResponse | null;
  neuralLoading?: boolean;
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
  neuralLoading = false,
  scenarios,
  activeScenarioId,
  isAnimating,
  onSelectScenario,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const specBufferRef = useRef<HTMLCanvasElement | null>(null);
  const specKeyRef = useRef<string>('');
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

  // Pre-render FFT spectrogram cells ONCE into offscreen canvas, then only animate lightweight playhead line
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !spectrogram) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (!specBufferRef.current) {
      specBufferRef.current = document.createElement('canvas');
    }
    const off = specBufferRef.current;

    const rebuildStaticBuffer = (w: number, h: number, dpr: number) => {
      const targetW = Math.round(w * dpr);
      const targetH = Math.round(h * dpr);
      const key = `${spectrogram.audio_file}:${targetW}x${targetH}`;
      if (specKeyRef.current === key && off.width === targetW && off.height === targetH) return;
      specKeyRef.current = key;
      off.width = targetW;
      off.height = targetH;

      const octx = off.getContext('2d');
      if (!octx) return;
      octx.setTransform(dpr, 0, 0, dpr, 0, 0);

      octx.fillStyle = '#060c09';
      octx.fillRect(0, 0, w, h);

      const { bins, cols, matrix } = spectrogram;
      const cellW = w / cols;
      const cellH = h / bins;

      for (let b = 0; b < bins; b++) {
        const y = h - (b + 1) * cellH;
        for (let c = 0; c < cols; c++) {
          const val = matrix[b]?.[c] ?? 0;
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
          octx.fillStyle = `rgb(${r},${g},${bl})`;
          octx.fillRect(c * cellW, y, Math.ceil(cellW), Math.ceil(cellH));
        }
      }

      // 1.5 kHz Biophony band threshold & labels baked once
      octx.strokeStyle = 'rgba(255,255,255,0.18)';
      octx.setLineDash([4, 4]);
      const yBioLow = h * (1 - 1500 / spectrogram.freq_max_hz);
      octx.beginPath();
      octx.moveTo(0, yBioLow);
      octx.lineTo(w, yBioLow);
      octx.stroke();
      octx.setLineDash([]);

      octx.fillStyle = 'rgba(226, 232, 240, 0.8)';
      octx.font = '10px ui-monospace, monospace';
      octx.fillText(`0–${(spectrogram.freq_max_hz / 1000).toFixed(1)} kHz FFT`, 8, 13);
      octx.fillText('1.5 kHz Biophony Threshold', 8, Math.max(26, yBioLow - 4));
    };

    let raf = 0;
    let phase = 0;

    const renderFrame = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(240, Math.floor(rect.width));
      const h = Math.max(96, Math.floor(rect.height));
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }

      rebuildStaticBuffer(w, h, dpr);

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(off, 0, 0, w, h);

      if (isAnimating) {
        phase = (phase + 0.0045) % 1;
      }
      const px = phase * w;
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.9)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();

      if (isAnimating) {
        raf = requestAnimationFrame(renderFrame);
      }
    };

    renderFrame();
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
            <MagneticButton
              type="button"
              className="pill-btn"
              aria-pressed={playingAudio}
              onClick={toggleAudio}
              style={{ fontSize: '0.72rem', padding: '0.24rem 0.55rem' }}
            >
              {playingAudio ? <Volume2 size={13} aria-hidden="true" /> : <VolumeX size={13} aria-hidden="true" />}
              {playingAudio ? 'Mute' : 'Listen WAV'}
            </MagneticButton>
          </div>
        </div>

        <audio ref={audioRef} src={`/media/${audioFile}`} onEnded={() => setPlayingAudio(false)} />

        {!spectrogram ? (
          <SkeletonBlock height={112} />
        ) : (
          <canvas
            ref={canvasRef}
            className="spectrogram-canvas handoff-fade"
            role="img"
            aria-label={`Live FFT bioacoustic spectrogram for ${audioFile}`}
          />
        )}

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem' }}>
          <div>
            <div className="panel-sub" style={{ fontWeight: 700, marginBlockEnd: '0.35rem' }}>
              {neuralResult && neuralResult.audio.classes.length > 0
                ? `AST-AudioSet (${neuralResult.audio.latency_ms}ms)`
                : 'Audio Event Confidence'}
            </div>
            {neuralLoading ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
                <SkeletonBlock height={14} />
                <SkeletonBlock height={14} />
                <SkeletonBlock height={14} />
              </div>
            ) : (
              <div className="metric-bars handoff-fade">
                {shownClasses.slice(0, 4).map((cls) => (
                  <div className="metric-row" key={cls.label}>
                    <span title={cls.label} style={{ whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                      {cls.label}
                    </span>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{
                          inlineSize: `${Math.round(cls.score * 100)}%`,
                          background: cls.score > 0.75 ? 'var(--accent-amber)' : 'var(--accent-cyan)',
                        }}
                      />
                    </div>
                    <span className="mono" style={{ textAlign: 'end' }}>
                      {Math.round(cls.score * 100)}%
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div>
            <div className="panel-sub" style={{ fontWeight: 700, marginBlockEnd: '0.35rem' }}>
              Fusion Weights (
              {prediction.fusion.mode === 'FOG_ACOUSTIC_PRIORITY' ? 'Fog Acoustic Mode' : 'Clear Multimodal'}
              )
            </div>
            <div className="metric-bars">
              {[
                { name: 'Vision (YOLOv8)', val: fusionWeights.vision_cv, color: 'var(--accent-emerald)' },
                { name: 'Audio (AST/YAMNet)', val: fusionWeights.acoustic_ml, color: 'var(--accent-cyan)' },
                { name: 'Dead-Zone Index', val: fusionWeights.deadzone_index, color: 'var(--accent-crimson)' },
                { name: 'Thermal IR', val: fusionWeights.thermal_ir, color: 'var(--accent-amber)' },
              ].map((m) => (
                <div className="metric-row" key={m.name}>
                  <span>{m.name}</span>
                  <div className="bar-track">
                    <div className="bar-fill" style={{ inlineSize: `${Math.round(m.val * 100)}%`, background: m.color }} />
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
                    <strong className="mono">{sc.node_id}</strong> · {sc.title}
                  </span>
                  <span
                    className={`status-badge ${sc.behavior === 'agitated_running' ? 'critical' : 'watch'}`}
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

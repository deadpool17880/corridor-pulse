import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Radar,
  ShieldCheck,
} from 'lucide-react';
import { BioacousticPanel } from './components/BioacousticPanel';
import { CameraFeedPanel } from './components/CameraFeedPanel';
import { ConflictShieldPanel } from './components/ConflictShieldPanel';
import { CorridorMap } from './components/CorridorMap';
import { SkeletonBlock, TabPillGlide, ToggleSquash } from './components/MotionUI';
import type {
  BootstrapPayload,
  NeuralInferResponse,
  ScenarioPreset,
  SpectrogramPayload,
  TrajectoryPrediction,
} from './types';

const SPECIES_DEFAULT_MEDIA: Record<
  ScenarioPreset['species'],
  { image: string; audio: string }
> = {
  elephant: {
    image: 'nilgiris_mainland_asian_elephant.jpg',
    audio: 'synth_forest_biophony.wav',
  },
  leopard: {
    image: 'nilgiris_leopard_cam.jpg',
    audio: 'synth_deadzone_and_impulse.wav',
  },
  gaur: {
    image: 'nilgiris_gaur_thermal.png',
    audio: 'nilgiris_puff_throated_babbler_372601514.wav',
  },
  sloth_bear: {
    image: 'nilgiris_sloth_bear.jpg',
    audio: 'nilgiris_ashy_prinia_370905241.wav',
  },
};

export default function App() {
  const [bootstrap, setBootstrap] = useState<BootstrapPayload | null>(null);
  const [prediction, setPrediction] = useState<TrajectoryPrediction | null>(
    null
  );
  const [spectrogram, setSpectrogram] = useState<SpectrogramPayload | null>(
    null
  );
  const [error, setError] = useState<string | null>(null);

  const [activeScenarioId, setActiveScenarioId] =
    useState<string>('kargudi-elephant');
  const [activeNodeId, setActiveNodeId] = useState<string>('CP-N02');
  const [species, setSpecies] =
    useState<ScenarioPreset['species']>('elephant');
  const [herdSize, setHerdSize] = useState<number>(5);
  const [behavior, setBehavior] =
    useState<ScenarioPreset['behavior']>('agitated_running');
  const [headingDeg, setHeadingDeg] = useState<number>(66);
  const [visibilityM, setVisibilityM] = useState<number>(1100);
  const [customOrigin, setCustomOrigin] = useState<{
    lat: number;
    lon: number;
  } | null>(null);
  const [imageFile, setImageFile] = useState<string>(
    'nilgiris_mainland_asian_elephant.jpg'
  );
  const [audioFile, setAudioFile] = useState<string>(
    'synth_forest_biophony.wav'
  );

  const [neuralResult, setNeuralResult] =
    useState<NeuralInferResponse | null>(null);
  const [neuralLoading, setNeuralLoading] = useState(false);

  const [isAnimating, setIsAnimating] = useState<boolean>(() => {
    if (typeof window === 'undefined') return true;
    return !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  });
  const [autoCycle, setAutoCycle] = useState<boolean>(false);
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [liveStatus, setLiveStatus] = useState<string>('');

  const reqSeqRef = useRef(0);

  // Apply explicit color-scheme to document root
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  // Listen for OS prefers-reduced-motion changes
  useEffect(() => {
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = (e: MediaQueryListEvent) => {
      if (e.matches) setIsAnimating(false);
    };
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  // Load initial Nilgiris GIS bootstrap
  useEffect(() => {
    fetch('/api/bootstrap')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<BootstrapPayload>;
      })
      .then((data) => {
        setBootstrap(data);
        setPrediction(data.initial_prediction);
        const first = data.scenarios[0];
        if (first) {
          setActiveScenarioId(first.id);
          setActiveNodeId(first.node_id);
          setSpecies(first.species);
          setHerdSize(first.herd_size);
          setBehavior(first.behavior);
          setHeadingDeg(first.heading_deg);
          setVisibilityM(first.visibility_m);
          setImageFile(first.image_file);
          setAudioFile(first.audio_file);
        }
      })
      .catch((err) => setError(String(err)));
  }, []);

  // Fetch FFT spectrogram whenever audio clip changes
  useEffect(() => {
    if (!audioFile) return;
    fetch(`/api/spectrogram/${encodeURIComponent(audioFile)}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: SpectrogramPayload | null) => {
        if (data) setSpectrogram(data);
      })
      .catch(() => {});
  }, [audioFile]);

  const runPrediction = useCallback(
    async (params: {
      nodeId: string;
      species: ScenarioPreset['species'];
      herdSize: number;
      behavior: ScenarioPreset['behavior'];
      headingDeg: number;
      visibilityM: number;
      origin: { lat: number; lon: number } | null;
    }) => {
      const seq = ++reqSeqRef.current;
      try {
        const res = await fetch('/api/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            node_id: params.nodeId,
            species: params.species,
            herd_size: params.herdSize,
            behavior: params.behavior,
            heading_deg: params.headingDeg,
            visibility_m: params.visibilityM,
            origin_lat: params.origin?.lat ?? null,
            origin_lon: params.origin?.lon ?? null,
          }),
        });
        if (!res.ok) return;
        const pred = (await res.json()) as TrajectoryPrediction;
        if (seq === reqSeqRef.current) {
          setPrediction(pred);
          const hwTop = pred.shield.highway_alerts[0];
          const statusMsg = hwTop
            ? `${pred.species.common_name} at ${pred.node.id}: ${hwTop.level} alert on ${hwTop.segment_id}, LED speed ${hwTop.led_speed_kmh} km/h, ETA ${hwTop.eta_minutes} minutes.`
            : `${pred.species.common_name} at ${pred.node.id}: highway corridor clear.`;
          setLiveStatus(statusMsg);
        }
      } catch {
        // Ignore transient aborted updates
      }
    },
    []
  );

  const handleSelectScenario = useCallback(
    (scenarioId: string) => {
      if (!bootstrap) return;
      const sc = bootstrap.scenarios.find((s) => s.id === scenarioId);
      if (!sc) return;
      setActiveScenarioId(sc.id);
      setActiveNodeId(sc.node_id);
      setSpecies(sc.species);
      setHerdSize(sc.herd_size);
      setBehavior(sc.behavior);
      setHeadingDeg(sc.heading_deg);
      setVisibilityM(sc.visibility_m);
      setCustomOrigin(null);
      setImageFile(sc.image_file);
      setAudioFile(sc.audio_file);
      setNeuralResult(null);

      void runPrediction({
        nodeId: sc.node_id,
        species: sc.species,
        herdSize: sc.herd_size,
        behavior: sc.behavior,
        headingDeg: sc.heading_deg,
        visibilityM: sc.visibility_m,
        origin: null,
      });
    },
    [bootstrap, runPrediction]
  );

  // Optional auto-cycle simulation loop
  useEffect(() => {
    if (!autoCycle || !bootstrap) return;
    const id = window.setInterval(() => {
      const list = bootstrap.scenarios;
      const idx = list.findIndex((s) => s.id === activeScenarioId);
      const next = list[(idx + 1) % list.length];
      if (next) handleSelectScenario(next.id);
    }, 8500);
    return () => window.clearInterval(id);
  }, [autoCycle, bootstrap, activeScenarioId, handleSelectScenario]);

  const handleSelectNode = (nodeId: string) => {
    if (!bootstrap) return;
    const node = bootstrap.nodes.find((n) => n.id === nodeId);
    if (!node) return;
    setActiveNodeId(nodeId);
    setHeadingDeg(node.default_heading_deg);
    setCustomOrigin(null);
    setNeuralResult(null);
    void runPrediction({
      nodeId,
      species,
      herdSize,
      behavior,
      headingDeg: node.default_heading_deg,
      visibilityM,
      origin: null,
    });
  };

  const handleChangeParams = (patch: {
    species?: ScenarioPreset['species'];
    herdSize?: number;
    behavior?: ScenarioPreset['behavior'];
    headingDeg?: number;
    visibilityM?: number;
  }) => {
    const nextSpecies = patch.species ?? species;
    const nextHerd = patch.herdSize ?? herdSize;
    const nextBehavior = patch.behavior ?? behavior;
    const nextHeading = patch.headingDeg ?? headingDeg;
    const nextVis = patch.visibilityM ?? visibilityM;

    if (patch.species && patch.species !== species) {
      const media = SPECIES_DEFAULT_MEDIA[patch.species];
      setImageFile(media.image);
      setAudioFile(media.audio);
      setNeuralResult(null);
    }

    setSpecies(nextSpecies);
    setHerdSize(nextHerd);
    setBehavior(nextBehavior);
    setHeadingDeg(nextHeading);
    setVisibilityM(nextVis);

    void runPrediction({
      nodeId: activeNodeId,
      species: nextSpecies,
      herdSize: nextHerd,
      behavior: nextBehavior,
      headingDeg: nextHeading,
      visibilityM: nextVis,
      origin: customOrigin,
    });
  };

  const handleInjectPoint = (lat: number, lon: number) => {
    const pt = { lat, lon };
    setCustomOrigin(pt);
    void runPrediction({
      nodeId: activeNodeId,
      species,
      herdSize,
      behavior,
      headingDeg,
      visibilityM,
      origin: pt,
    });
  };

  const handleRunNeuralInfer = async () => {
    setNeuralLoading(true);
    try {
      const res = await fetch('/api/infer-media', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_file: imageFile,
          audio_file: audioFile,
          run_neural: true,
        }),
      });
      if (res.ok) {
        const data = (await res.json()) as NeuralInferResponse;
        setNeuralResult(data);
      }
    } finally {
      setNeuralLoading(false);
    }
  };

  if (error) {
    return (
      <main style={{ padding: '2rem', maxWidth: 640, margin: '0 auto' }}>
        <h1>CorridorPulse Connection Error</h1>
        <p>Unable to reach backend telemetry engine: {error}</p>
      </main>
    );
  }

  if (!bootstrap || !prediction) {
    return (
      <div className="app-shell">
        <header className="command-header">
          <div className="brand-block">
            <div className="brand-emblem" aria-hidden="true"><Radar size={20} /></div>
            <div>
              <h1 className="brand-title">CorridorPulse <span className="mission-tag">Mission 02 · Echoes of the Wild</span></h1>
              <p className="brand-subtitle">Hydrating Nilgiris SRTM DEM, Mudumalai–Bandipur reserves &amp; GRU corridors…</p>
            </div>
          </div>
        </header>
        <main className="command-deck">
          <div className="pane-left">
            <section className="panel"><SkeletonBlock height={280} /></section>
            <section className="panel"><SkeletonBlock height={200} /></section>
          </div>
          <div className="pane-right">
            <section className="map-panel"><SkeletonBlock height="100%" /></section>
            <section className="shield-grid">
              <div className="shield-card"><SkeletonBlock height={110} /></div>
              <div className="shield-card"><SkeletonBlock height={110} /></div>
            </section>
          </div>
        </main>
      </div>
    );
  }

  const activeScenario =
    bootstrap.scenarios.find((s) => s.id === activeScenarioId) ??
    bootstrap.scenarios[0];

  const shieldBadgeClass =
    prediction.shield.status === 'CONFLICT_SHIELD_ACTIVE'
      ? 'critical'
      : prediction.shield.status === 'ADVISORY_WATCH'
        ? 'watch'
        : 'clear';

  return (
    <div className="app-shell">
      <div className="visually-hidden" aria-live="polite">
        {liveStatus}
      </div>

      {/* Top Operational Header */}
      <header className="command-header">
        <div className="brand-block">
          <div className="brand-emblem" aria-hidden="true">
            <Radar size={20} />
          </div>
          <div>
            <h1 className="brand-title">
              CorridorPulse
              <span className="mission-tag">
                Mission 02 · Echoes of the Wild
              </span>
            </h1>
            <p className="brand-subtitle">
              Nilgiri Biosphere Border · Mudumalai–Masinagudi–Gudalur Predictive
              Conflict Shield
            </p>
          </div>
        </div>

        <div className="header-controls">
          <ToggleSquash
            checked={autoCycle}
            onChange={() => setAutoCycle((v) => !v)}
            label={autoCycle ? 'Auto-Cycle' : 'Auto-Cycle'}
            className="header-squash"
          />

          <ToggleSquash
            checked={isAnimating}
            onChange={() => setIsAnimating((v) => !v)}
            label={isAnimating ? 'Motion On' : 'Motion Paused'}
            className="header-squash"
          />

          <ToggleSquash
            checked={theme === 'light'}
            onChange={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
            label={theme === 'light' ? 'Daylight' : 'Night Ops'}
            className="header-squash"
          />
        </div>
      </header>

      {/* Scenario Bar & Live Shield Telemetry */}
      <nav className="scenario-bar" aria-label="Incident simulation scenarios">
        <span className="scenario-label">Scenarios:</span>
        <TabPillGlide
          className="cp-pill-group"
          btnClassName="pill-btn compact"
          ariaLabel="Incident simulation scenarios"
          value={activeScenarioId}
          onChange={handleSelectScenario}
          items={bootstrap.scenarios.map((sc) => ({ id: sc.id, label: sc.short_label }))}
        />

        <div className="kpi-strip">
          {prediction.fusion.mode === 'FOG_ACOUSTIC_PRIORITY' && (
            <span className="status-badge fog">
              FOG ACOUSTIC PRIORITY ({prediction.fusion.visibility_m}m)
            </span>
          )}
          <span className={`status-badge ${shieldBadgeClass}`}>
            {prediction.shield.status === 'CORRIDOR_CLEAR' ? (
              <ShieldCheck size={13} aria-hidden="true" />
            ) : (
              <AlertTriangle size={13} aria-hidden="true" />
            )}
            {prediction.shield.status.replaceAll('_', ' ')}
          </span>
        </div>
      </nav>

      {/* Split-Screen Command Deck */}
      <main id="command-deck" className="command-deck" tabIndex={-1}>
        <div className="pane-left">
          <CameraFeedPanel
            nodes={bootstrap.nodes}
            activeNodeId={activeNodeId}
            species={species}
            herdSize={herdSize}
            behavior={behavior}
            headingDeg={headingDeg}
            visibilityM={visibilityM}
            imageFile={imageFile}
            prediction={prediction}
            neuralResult={neuralResult}
            neuralLoading={neuralLoading}
            onSelectNode={handleSelectNode}
            onChangeParams={handleChangeParams}
            onRunNeuralInfer={handleRunNeuralInfer}
          />

          <BioacousticPanel
            audioFile={audioFile}
            audioClasses={activeScenario.audio_classes}
            spectrogram={spectrogram}
            prediction={prediction}
            neuralResult={neuralResult}
            neuralLoading={neuralLoading}
            scenarios={bootstrap.scenarios}
            activeScenarioId={activeScenarioId}
            isAnimating={isAnimating}
            onSelectScenario={handleSelectScenario}
          />
        </div>

        <div className="pane-right">
          <CorridorMap
            bootstrap={bootstrap}
            prediction={prediction}
            activeNodeId={activeNodeId}
            isAnimating={isAnimating}
            onSelectNode={handleSelectNode}
            onInjectPoint={handleInjectPoint}
          />

          <ConflictShieldPanel prediction={prediction} />
        </div>
      </main>
    </div>
  );
}

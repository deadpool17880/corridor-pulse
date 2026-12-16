import React, { useState } from 'react';
import {
  AlertOctagon,
  BellRing,
  CheckCircle2,
  Languages,
  MessageSquareWarning,
  ShieldCheck,
  Siren,
  TrafficCone,
} from 'lucide-react';
import type { TrajectoryPrediction } from '../types';
import { HoldConfirmButton, MagneticButton, VelocityTiltCard } from './MotionUI';

interface ConflictShieldPanelProps {
  prediction: TrajectoryPrediction;
}

export const ConflictShieldPanel: React.FC<ConflictShieldPanelProps> = ({
  prediction,
}) => {
  const [patrolAcked, setPatrolAcked] = useState<Record<string, boolean>>({});
  const [deterrentOverride, setDeterrentOverride] = useState<
    Record<string, boolean>
  >({});
  const [smsLang, setSmsLang] = useState<'en' | 'ta'>('en');

  const topHighway = prediction.shield.highway_alerts[0];
  const topEstate = prediction.shield.estate_alerts[0];

  const hwSeverityClass =
    topHighway?.level === 'CRITICAL'
      ? 'critical'
      : topHighway?.level === 'WATCH'
        ? 'watch'
        : '';

  const estSeverityClass =
    topEstate?.level === 'CRITICAL'
      ? 'critical'
      : topEstate?.level === 'ADVISORY'
        ? 'watch'
        : '';

  return (
    <section
      className="shield-grid"
      aria-label="Step 3 Automated Conflict Shield"
    >
      {/* Highway Mode Card */}
      <VelocityTiltCard className={`shield-card ${hwSeverityClass}`}>
        <div className="panel-header">
          <h2 className="panel-title">
            <TrafficCone size={15} aria-hidden="true" />
            Highway Mode · 2 km Smart Shield
          </h2>
          {topHighway ? (
            <span
              className={`status-badge ${
                topHighway.level === 'CRITICAL' ? 'critical' : 'watch'
              }`}
            >
              <AlertOctagon size={12} aria-hidden="true" />
              {topHighway.level} · {topHighway.crossing_probability}%
            </span>
          ) : (
            <span className="status-badge clear">
              <ShieldCheck size={12} aria-hidden="true" />
              ALL STRETCHES CLEAR
            </span>
          )}
        </div>

        {/* Simulated Smart LED Variable Speed-Limit Sign */}
        <div className="led-sign-board">
          <div
            className={`led-speed-circle mono ${
              topHighway
                ? topHighway.level === 'CRITICAL'
                  ? ''
                  : 'watch'
                : 'clear'
            }`}
            aria-label={`Variable LED speed limit ${
              topHighway ? topHighway.led_speed_kmh : 60
            } kilometers per hour`}
          >
            {topHighway ? topHighway.led_speed_kmh : 60}
          </div>
          <div style={{ flex: 1, minInlineSize: 0 }}>
            <div
              className="mono"
              style={{
                fontSize: '0.78rem',
                fontWeight: 700,
                color: topHighway
                  ? topHighway.level === 'CRITICAL'
                    ? '#fda4af'
                    : '#fde68a'
                  : '#6ee7b7',
              }}
            >
              {topHighway
                ? topHighway.led_display_text
                : 'CORRIDOR CLEAR · NORMAL SPEED 60 KM/H'}
            </div>
            <div className="panel-sub mono" style={{ color: '#cbd5e1', marginTop: 2 }}>
              {topHighway
                ? `${topHighway.segment_id} (${topHighway.km_range}) · ETA ${topHighway.eta_minutes} min`
                : 'No 30-min trajectory intersection detected on NH-181 / MDR-700'}
            </div>
          </div>
        </div>

        {topHighway && (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: '0.5rem',
              flexWrap: 'wrap',
            }}
          >
            <span className="panel-sub mono">
              <Siren
                size={12}
                style={{ verticalAlign: 'middle', marginInlineEnd: 4 }}
                aria-hidden="true"
              />
              {patrolAcked[topHighway.segment_id]
                ? `Patrol Unit En Route (${topHighway.segment_id})`
                : topHighway.patrol_status}
            </span>
            <HoldConfirmButton
              className="pill-btn"
              holdMs={550}
              pressed={!!patrolAcked[topHighway.segment_id]}
              onConfirm={() =>
                setPatrolAcked((prev) => ({
                  ...prev,
                  [topHighway.segment_id]: !prev[topHighway.segment_id],
                }))
              }
              title="Hold 0.55s to dispatch/acknowledge unit"
            >
              <CheckCircle2 size={12} aria-hidden="true" />
              {patrolAcked[topHighway.segment_id]
                ? 'Patrol Confirmed'
                : 'Hold Ack Patrol'}
            </HoldConfirmButton>
          </div>
        )}

        {prediction.shield.highway_alerts.length > 1 && (
          <div className="panel-sub mono">
            Adjacent watched stretches:{' '}
            {prediction.shield.highway_alerts
              .slice(1, 3)
              .map(
                (a) =>
                  `${a.segment_id} (${a.crossing_probability}%, LED ${a.led_speed_kmh})`
              )
              .join(' · ')}
          </div>
        )}
      </VelocityTiltCard>

      {/* Village / Tea Estate Mode Card */}
      <VelocityTiltCard className={`shield-card ${estSeverityClass}`}>
        <div className="panel-header">
          <h2 className="panel-title">
            <MessageSquareWarning size={15} aria-hidden="true" />
            Village / Estate Mode · Geo-Fence
          </h2>
          {topEstate ? (
            <span
              className={`status-badge ${
                topEstate.level === 'CRITICAL' ? 'critical' : 'watch'
              }`}
            >
              <BellRing size={12} aria-hidden="true" />
              {topEstate.level} · {topEstate.encroachment_probability}%
            </span>
          ) : (
            <span className="status-badge clear">
              <ShieldCheck size={12} aria-hidden="true" />
              PERIMETERS SAFE
            </span>
          )}
        </div>

        {topEstate ? (
          <>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '0.4rem',
                flexWrap: 'wrap',
              }}
            >
              <span style={{ fontSize: '0.77rem', fontWeight: 700 }}>
                {topEstate.name} ·{' '}
                <span className="mono" style={{ color: 'var(--accent-amber)' }}>
                  ETA {topEstate.eta_minutes}m
                </span>
              </span>
              <MagneticButton
                type="button"
                className="pill-btn"
                onClick={() => setSmsLang((l) => (l === 'en' ? 'ta' : 'en'))}
                style={{ fontSize: '0.7rem', padding: '0.18rem 0.5rem' }}
              >
                <Languages size={12} aria-hidden="true" />
                {smsLang === 'en' ? 'Switch தமிழ்' : 'Switch EN'}
              </MagneticButton>
            </div>

            <div className="sms-preview" lang={smsLang === 'ta' ? 'ta' : 'en'}>
              <div className="panel-sub mono" style={{ marginBlockEnd: 2 }}>
                WhatsApp / SMS → {topEstate.manager} ({topEstate.contact})
              </div>
              {smsLang === 'en' ? topEstate.sms_en : topEstate.sms_ta}
            </div>

            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '0.5rem',
                flexWrap: 'wrap',
              }}
            >
              <span className="panel-sub">
                Deterrent:{' '}
                <strong className="mono">
                  {deterrentOverride[topEstate.estate_id]
                    ? 'MANUAL TEST PULSE'
                    : topEstate.deterrent_state}
                </strong>{' '}
                ({topEstate.deterrent_system})
              </span>
              <HoldConfirmButton
                className="pill-btn"
                holdMs={550}
                pressed={!!deterrentOverride[topEstate.estate_id]}
                onConfirm={() =>
                  setDeterrentOverride((prev) => ({
                    ...prev,
                    [topEstate.estate_id]: !prev[topEstate.estate_id],
                  }))
                }
                title="Hold 0.55s to pulse bioacoustic/strobe deterrent"
              >
                {deterrentOverride[topEstate.estate_id]
                  ? 'Pulse Active'
                  : 'Hold Test Deterrent'}
              </HoldConfirmButton>
            </div>
          </>
        ) : (
          <div className="sms-preview" style={{ borderColor: 'var(--accent-emerald)' }}>
            No village or tea-estate perimeter lies within the 30-minute predicted
            trajectory cone. Deterrent arrays remain on low-power passive standby.
          </div>
        )}
      </VelocityTiltCard>
    </section>
  );
};

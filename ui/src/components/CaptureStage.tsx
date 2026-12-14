import { useCallback, useEffect, useRef, useState } from 'react';
import * as stylex from '@stylexjs/stylex';
import {
  Camera,
  Check,
  Film,
  Focus,
  FolderOpen,
  Play,
  RotateCcw,
  SkipForward,
  Square,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { AlertDialog } from '@astryxdesign/core/AlertDialog';
import { AspectRatio } from '@astryxdesign/core/AspectRatio';
import { Badge } from '@astryxdesign/core/Badge';
import { Button } from '@astryxdesign/core/Button';
import { Card } from '@astryxdesign/core/Card';
import { Center } from '@astryxdesign/core/Center';
import { Code } from '@astryxdesign/core/Code';
import { Divider } from '@astryxdesign/core/Divider';
import { EmptyState } from '@astryxdesign/core/EmptyState';
import { FileInput } from '@astryxdesign/core/FileInput';
import { Grid } from '@astryxdesign/core/Grid';
import { Icon } from '@astryxdesign/core/Icon';
import { IconButton } from '@astryxdesign/core/IconButton';
import { Item } from '@astryxdesign/core/Item';
import { Layout, LayoutContent, LayoutFooter } from '@astryxdesign/core/Layout';
import { List } from '@astryxdesign/core/List';
import { MetadataList, MetadataListItem } from '@astryxdesign/core/MetadataList';
import { ProgressBar } from '@astryxdesign/core/ProgressBar';
import { Section } from '@astryxdesign/core/Section';
import { Selector } from '@astryxdesign/core/Selector';
import { Spinner } from '@astryxdesign/core/Spinner';
import { HStack, VStack } from '@astryxdesign/core/Stack';
import { StatusDot } from '@astryxdesign/core/StatusDot';
import { Step, Stepper } from '@astryxdesign/core/Stepper';
import { Tab, TabList } from '@astryxdesign/core/TabList';
import { Heading, Text } from '@astryxdesign/core/Text';
import { MediaTheme, useTheme } from '@astryxdesign/core/theme';
import { api } from '../api/client';
import type {
  CaptureSessionManifest,
  CaptureState,
  CaptureStepId,
  EngineStatus,
  SourceView,
} from '../types/api';

const styles = stylex.create({
  scrollBody: {
    flex: 1,
    minHeight: 0,
    width: '100%',
    height: '100%',
    overflowY: 'auto',
    overflowX: 'hidden',
    overscrollBehavior: 'contain',
  },
  stageViewport: {
    position: 'relative',
    width: '100%',
    height: '100%',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    minHeight: 0,
  },
  emptyCol: {
    width: '100%',
    maxWidth: '540px',
  },
  liveFrameCard: {
    position: 'relative',
    maxWidth: '100%',
    maxHeight: '100%',
    overflow: 'hidden',
    lineHeight: 0,
    backgroundColor: 'var(--color-background-card)',
  },
  liveImg: {
    display: 'block',
    maxWidth: '100%',
    maxHeight: '72vh',
    width: 'auto',
    height: 'auto',
    objectFit: 'contain',
    transform: 'scaleX(-1)',
  },
  ringOverlay: {
    position: 'absolute',
    inset: 0,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    pointerEvents: 'none',
  },
  ringSvg: {
    width: 'min(74%, 360px)',
    height: 'auto',
  },
  hudTopBar: {
    position: 'absolute',
    top: 'var(--spacing-3)',
    insetInlineStart: 'var(--spacing-3)',
    insetInlineEnd: 'var(--spacing-3)',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 'var(--spacing-2)',
    pointerEvents: 'none',
  },
  hudPointerAuto: {
    pointerEvents: 'auto',
  },
  hudBottomPrompt: {
    position: 'absolute',
    bottom: 'var(--spacing-3)',
    insetInlineStart: '50%',
    transform: 'translateX(-50%)',
    maxWidth: 'min(90%, 440px)',
    pointerEvents: 'none',
  },
  reviewWrap: {
    width: '100%',
    maxWidth: '960px',
    marginInline: 'auto',
  },
  reviewVideo: {
    width: '100%',
    maxHeight: '340px',
    borderRadius: 'var(--radius-inner)',
    backgroundColor: 'var(--color-background-body)',
    display: 'block',
  },
  frameImg: {
    width: '100%',
    height: '100%',
    objectFit: 'cover',
    display: 'block',
  },
  sidePanelRoot: {
    height: '100%',
    display: 'flex',
    flexDirection: 'column',
    backgroundColor: 'var(--color-background-surface)',
  },
  cameraSelect: {
    minWidth: '176px',
    maxWidth: '220px',
  },
  dividerVert: {
    height: '20px',
    alignSelf: 'center',
  },
  compactAction: {
    width: '24px',
    height: '24px',
  },
  bundleCode: {
    wordBreak: 'break-all',
  },
});

const STEP_SHORT_LABELS: Record<CaptureStepId, string> = {
  center: 'Center',
  left: 'Left',
  right: 'Right',
  up: 'Up',
  down: 'Down',
  orbit: 'Circle',
  expressions: 'Speak',
};

function formatDuration(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

function playStepChime(isCompleteAll: boolean) {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const notes = isCompleteAll ? [523.25, 659.25, 783.99] : [587.33, 880.0];
    notes.forEach((freq, i) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.value = freq;
      const t0 = ctx.currentTime + i * 0.075;
      gain.gain.setValueAtTime(0.001, t0);
      gain.gain.exponentialRampToValueAtTime(0.08, t0 + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.16);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t0);
      osc.stop(t0 + 0.17);
    });
    window.setTimeout(() => {
      void ctx.close();
    }, 600);
  } catch {
    // Ignore autoplay restrictions
  }
}

interface FaceIdRingProps {
  sectors: number[];
  yaw: number;
  pitch: number;
  faceDetected: boolean;
  qualityOk: boolean;
  activeStep: CaptureStepId | null;
  recording: boolean;
}

function FaceIdRingSvg({
  sectors,
  yaw,
  pitch,
  faceDetected,
  qualityOk,
  activeStep,
  recording,
}: FaceIdRingProps) {
  const { token } = useTheme();
  const cSuccess = token('--color-success') || '#64af4c';
  const cInfo = token('--color-info') || '#6d9cfe';
  const cWarning = token('--color-warning') || '#ffce2f';
  const cOnDark = token('--color-on-dark') || '#ffffff';
  const cOnLight = token('--color-on-light') || '#111111';

  const cx = 160;
  const cy = 160;
  const numTicks = 36;
  const innerR = 116;

  const targetArcRange = (step: CaptureStepId | null): [number, number] | null => {
    switch (step) {
      case 'right':
        return [-38, 38];
      case 'down':
        return [52, 128];
      case 'left':
        return [142, 218];
      case 'up':
        return [232, 308];
      default:
        return null;
    }
  };

  const arcRange = recording ? targetArcRange(activeStep) : null;

  const isAngleInRange = (deg: number, range: [number, number] | null): boolean => {
    if (!range) return false;
    const [a, b] = range;
    const norm = ((deg % 360) + 360) % 360;
    const normA = ((a % 360) + 360) % 360;
    const normB = ((b % 360) + 360) % 360;
    return normA <= normB ? norm >= normA && norm <= normB : norm >= normA || norm <= normB;
  };

  const pointerX = cx + Math.max(-1, Math.min(1, yaw)) * 86;
  const pointerY = cy + Math.max(-1, Math.min(1, pitch)) * 86;

  return (
    <svg
      viewBox="0 0 320 320"
      role="img"
      aria-label="Face angle radial coverage ring"
      {...stylex.props(styles.ringSvg)}
    >
      <ellipse
        cx={cx}
        cy={cy}
        rx={88}
        ry={108}
        fill="none"
        stroke={faceDetected && qualityOk ? cSuccess : cOnDark}
        strokeOpacity={faceDetected && qualityOk ? 0.7 : 0.35}
        strokeWidth={1.75}
        strokeDasharray={activeStep === 'expressions' ? '6 5' : undefined}
      />

      {Array.from({ length: numTicks }).map((_, i) => {
        const deg = (i * 360) / numTicks;
        const rad = (deg * Math.PI) / 180;
        const sectorIdx = Math.floor(i / 3) % 12;
        const hits = sectors[sectorIdx] ?? 0;
        const covered = hits > 0;
        const strong = hits >= 2;
        const highlighted = isAngleInRange(deg, arcRange);

        const tickLen = covered ? (strong ? 20 : 16) : highlighted ? 15 : 10;
        const x1 = cx + Math.cos(rad) * innerR;
        const y1 = cy + Math.sin(rad) * innerR;
        const x2 = cx + Math.cos(rad) * (innerR + tickLen);
        const y2 = cy + Math.sin(rad) * (innerR + tickLen);

        const stroke = covered ? cSuccess : highlighted ? cInfo : cOnDark;
        const opacity = covered ? (strong ? 1 : 0.78) : highlighted ? 0.95 : 0.3;

        return (
          <line
            key={i}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={stroke}
            strokeOpacity={opacity}
            strokeWidth={covered ? 3.2 : highlighted ? 2.8 : 2.2}
            strokeLinecap="round"
          />
        );
      })}

      {recording && activeStep === 'left' && (
        <path
          d="M 48 160 L 66 146 M 48 160 L 66 174"
          stroke={cInfo}
          strokeWidth="3.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          fill="none"
        />
      )}
      {recording && activeStep === 'right' && (
        <path
          d="M 272 160 L 254 146 M 272 160 L 254 174"
          stroke={cInfo}
          strokeWidth="3.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          fill="none"
        />
      )}
      {recording && activeStep === 'up' && (
        <path
          d="M 160 44 L 146 62 M 160 44 L 174 62"
          stroke={cInfo}
          strokeWidth="3.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          fill="none"
        />
      )}
      {recording && activeStep === 'down' && (
        <path
          d="M 160 276 L 146 258 M 160 276 L 174 258"
          stroke={cInfo}
          strokeWidth="3.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          fill="none"
        />
      )}

      <circle
        cx={cx}
        cy={cy}
        r={16}
        fill="none"
        stroke={cOnDark}
        strokeOpacity={0.28}
        strokeWidth="1.2"
        strokeDasharray="3 3"
      />
      {faceDetected && (
        <circle
          cx={pointerX}
          cy={pointerY}
          r={7}
          fill={qualityOk ? cSuccess : cWarning}
          stroke={cOnLight}
          strokeWidth="2"
          style={{ transition: 'cx 90ms linear, cy 90ms linear' }}
        />
      )}
    </svg>
  );
}

export interface CaptureController {
  captureState: CaptureState | null;
  sessions: CaptureSessionManifest[];
  selectedSession: CaptureSessionManifest | null;
  setSelectedSession: (s: CaptureSessionManifest | null) => void;
  isBusy: boolean;
  isImporting: boolean;
  isLoadingBank: boolean;
  soundEnabled: boolean;
  setSoundEnabled: (v: boolean) => void;
  streamNonce: number;
  frameFilter: 'all' | CaptureStepId;
  setFrameFilter: (f: 'all' | CaptureStepId) => void;
  pendingDeleteSession: CaptureSessionManifest | null;
  setPendingDeleteSession: (s: CaptureSessionManifest | null) => void;
  cameras: string[];
  selectedCamera: number;
  onSelectCamera: (idx: number) => void;
  connected: boolean;
  handleOpenCamera: () => Promise<void>;
  handleCloseCamera: () => Promise<void>;
  handleStartRecording: () => Promise<void>;
  handleSkipStep: () => Promise<void>;
  handleRetakeStep: (stepIdx?: number) => Promise<void>;
  handleFinishRecording: () => Promise<void>;
  handleImportVideoFile: (file: File) => Promise<void>;
  handleImportSampleVideo: () => Promise<void>;
  handleLoadToPoseBank: (sessionId: string) => Promise<void>;
  confirmDeleteSession: () => Promise<void>;
}

interface UseCaptureControllerArgs {
  active: boolean;
  status: EngineStatus | null;
  connected: boolean;
  selectedCamera: number;
  onSelectCamera: (idx: number) => void;
  onSourceViewsUpdated: (views: SourceView[]) => void;
  onNotify: (msg: string, isError?: boolean) => void;
}

export function useCaptureController({
  active,
  status,
  connected,
  selectedCamera,
  onSelectCamera,
  onSourceViewsUpdated,
  onNotify,
}: UseCaptureControllerArgs): CaptureController {
  const [captureState, setCaptureState] = useState<CaptureState | null>(null);
  const [sessions, setSessions] = useState<CaptureSessionManifest[]>([]);
  const [selectedSession, setSelectedSession] = useState<CaptureSessionManifest | null>(null);
  const [isBusy, setIsBusy] = useState(false);
  const [isImporting, setIsImporting] = useState(false);
  const [isLoadingBank, setIsLoadingBank] = useState(false);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [streamNonce, setStreamNonce] = useState(1);
  const [frameFilter, setFrameFilter] = useState<'all' | CaptureStepId>('all');
  const [pendingDeleteSession, setPendingDeleteSession] =
    useState<CaptureSessionManifest | null>(null);

  const prevCompletedStepsRef = useRef<number>(0);
  const lastAutoOpenedIdRef = useRef<string | null>(null);

  const refreshSessions = useCallback(async (selectId?: string) => {
    try {
      const res = await api.listCaptureSessions();
      setSessions(res.sessions);
      if (selectId) {
        const found = res.sessions.find((s) => s.session_id === selectId) ?? null;
        if (found) setSelectedSession(found);
      }
    } catch {
      // Offline banner handles connection errors
    }
  }, []);

  useEffect(() => {
    if (!active || !connected) return;
    const ctrl = new AbortController();
    api
      .getCaptureState(ctrl.signal)
      .then((st) => {
        if (!ctrl.signal.aborted) {
          setCaptureState(st);
          lastAutoOpenedIdRef.current = st.last_completed_session_id;
        }
      })
      .catch(() => {});
    void refreshSessions();
    return () => ctrl.abort();
  }, [active, connected, refreshSessions]);

  // Stop capture preview when leaving Capture tab
  useEffect(() => {
    if (!active && captureState?.preview_running) {
      void api
        .stopCapturePreview()
        .then((stopped) => setCaptureState(stopped))
        .catch(() => {});
    }
  }, [active, captureState?.preview_running]);

  const previewRunning = Boolean(active && captureState?.preview_running);
  useEffect(() => {
    if (!connected || !previewRunning) return;
    const interval = captureState?.recording ? 110 : 220;
    const timer = window.setInterval(() => {
      api
        .getCaptureState()
        .then((next) => {
          setCaptureState(next);
          const completedNow = next.steps.filter((s) => s.completed).length;
          if (soundEnabled && next.recording && completedNow > prevCompletedStepsRef.current) {
            playStepChime(false);
          }
          prevCompletedStepsRef.current = next.recording ? completedNow : 0;

          if (
            !next.recording &&
            next.last_completed_session_id &&
            next.last_completed_session_id !== lastAutoOpenedIdRef.current
          ) {
            lastAutoOpenedIdRef.current = next.last_completed_session_id;
            if (soundEnabled) playStepChime(true);
            void api.stopCapturePreview().then((stopped) => setCaptureState(stopped));
            void refreshSessions(next.last_completed_session_id);
            onNotify('Guided face capture complete — ready to review.');
          }
        })
        .catch(() => {});
    }, interval);
    return () => window.clearInterval(timer);
  }, [
    connected,
    previewRunning,
    captureState?.recording,
    soundEnabled,
    refreshSessions,
    onNotify,
  ]);

  const handleOpenCamera = useCallback(async () => {
    if (!connected || isBusy) return;
    setIsBusy(true);
    try {
      const next = await api.startCapturePreview(selectedCamera, 1280, 720);
      setCaptureState(next);
      setSelectedSession(null);
      setStreamNonce((n) => n + 1);
      prevCompletedStepsRef.current = 0;
    } catch (err) {
      onNotify((err as Error).message || 'Could not open camera preview.', true);
    } finally {
      setIsBusy(false);
    }
  }, [connected, isBusy, onNotify, selectedCamera]);

  const handleCloseCamera = useCallback(async () => {
    setIsBusy(true);
    try {
      const next = await api.stopCapturePreview();
      setCaptureState(next);
      await refreshSessions();
    } catch (err) {
      onNotify((err as Error).message || 'Could not stop camera preview.', true);
    } finally {
      setIsBusy(false);
    }
  }, [onNotify, refreshSessions]);

  const handleStartRecording = useCallback(async () => {
    setIsBusy(true);
    try {
      const next = await api.startCaptureRecording();
      prevCompletedStepsRef.current = 0;
      setCaptureState(next);
    } catch (err) {
      onNotify((err as Error).message || 'Could not start guided recording.', true);
    } finally {
      setIsBusy(false);
    }
  }, [onNotify]);

  const handleSkipStep = useCallback(async () => {
    try {
      const next = await api.skipCaptureStep();
      setCaptureState(next);
    } catch (err) {
      onNotify((err as Error).message || 'Could not skip step.', true);
    }
  }, [onNotify]);

  const handleRetakeStep = useCallback(
    async (stepIdx?: number) => {
      try {
        const next = await api.retakeCaptureStep(stepIdx);
        setCaptureState(next);
      } catch (err) {
        onNotify((err as Error).message || 'Could not retake step.', true);
      }
    },
    [onNotify],
  );

  const handleFinishRecording = useCallback(async () => {
    setIsBusy(true);
    try {
      const manifest = await api.stopCaptureRecording();
      lastAutoOpenedIdRef.current = manifest.session_id;
      const stopped = await api.stopCapturePreview();
      setCaptureState(stopped);
      setSelectedSession(manifest);
      setFrameFilter('all');
      await refreshSessions(manifest.session_id);
      const covered = manifest.sectors.filter((c) => c > 0).length;
      onNotify(
        `Saved ${manifest.curated_frames.length} curated frames (${covered}/12 sectors).`,
      );
    } catch (err) {
      onNotify((err as Error).message || 'Could not finalize capture bundle.', true);
    } finally {
      setIsBusy(false);
    }
  }, [onNotify, refreshSessions]);

  const handleImportVideoFile = useCallback(
    async (file: File) => {
      if (!connected || isImporting) return;
      setIsImporting(true);
      try {
        if (captureState?.preview_running) {
          const stopped = await api.stopCapturePreview();
          setCaptureState(stopped);
        }
        const manifest = await api.importCaptureVideoFile(file);
        setSelectedSession(manifest);
        setFrameFilter('all');
        await refreshSessions(manifest.session_id);
        const covered = manifest.sectors.filter((c) => c > 0).length;
        onNotify(
          `Imported "${file.name}" — ${manifest.curated_frames.length} frames (${covered}/12 sectors).`,
        );
      } catch (err) {
        onNotify((err as Error).message || 'Failed to analyze imported video.', true);
      } finally {
        setIsImporting(false);
      }
    },
    [connected, isImporting, captureState?.preview_running, refreshSessions, onNotify],
  );

  const handleImportSampleVideo = useCallback(async () => {
    if (!connected || isImporting) return;
    setIsImporting(true);
    try {
      if (captureState?.preview_running) {
        const stopped = await api.stopCapturePreview();
        setCaptureState(stopped);
      }
      const manifest = await api.importSampleCaptureVideo();
      setSelectedSession(manifest);
      setFrameFilter('all');
      await refreshSessions(manifest.session_id);
      const covered = manifest.sectors.filter((c) => c > 0).length;
      onNotify(
        `Sample clip analyzed — ${manifest.curated_frames.length} frames (${covered}/12 sectors).`,
      );
    } catch (err) {
      onNotify((err as Error).message || 'Failed to analyze sample video.', true);
    } finally {
      setIsImporting(false);
    }
  }, [connected, isImporting, captureState?.preview_running, refreshSessions, onNotify]);

  const handleLoadToPoseBank = useCallback(
    async (sessionId: string) => {
      setIsLoadingBank(true);
      try {
        const res = await api.loadCaptureToPoseBank(sessionId);
        onSourceViewsUpdated(res.source_views);
        onNotify(`Loaded ${res.loaded} best angle frames into Pose Bank.`);
      } catch (err) {
        onNotify((err as Error).message || 'Failed to load capture into Pose Bank.', true);
      } finally {
        setIsLoadingBank(false);
      }
    },
    [onNotify, onSourceViewsUpdated],
  );

  const confirmDeleteSession = useCallback(async () => {
    if (!pendingDeleteSession) return;
    const id = pendingDeleteSession.session_id;
    setPendingDeleteSession(null);
    try {
      await api.deleteCaptureSession(id);
      if (selectedSession?.session_id === id) {
        setSelectedSession(null);
      }
      await refreshSessions();
      onNotify('Capture bundle deleted.');
    } catch (err) {
      onNotify((err as Error).message || 'Failed to delete capture bundle.', true);
    }
  }, [pendingDeleteSession, selectedSession?.session_id, refreshSessions, onNotify]);

  return {
    captureState,
    sessions,
    selectedSession,
    setSelectedSession,
    isBusy,
    isImporting,
    isLoadingBank,
    soundEnabled,
    setSoundEnabled,
    streamNonce,
    frameFilter,
    setFrameFilter,
    pendingDeleteSession,
    setPendingDeleteSession,
    cameras: status?.cameras ?? [],
    selectedCamera,
    onSelectCamera,
    connected,
    handleOpenCamera,
    handleCloseCamera,
    handleStartRecording,
    handleSkipStep,
    handleRetakeStep,
    handleFinishRecording,
    handleImportVideoFile,
    handleImportSampleVideo,
    handleLoadToPoseBank,
    confirmDeleteSession,
  };
}

export function CaptureStage({ controller }: { controller: CaptureController }) {
  const {
    captureState,
    selectedSession,
    isBusy,
    isImporting,
    isLoadingBank,
    soundEnabled,
    setSoundEnabled,
    streamNonce,
    frameFilter,
    setFrameFilter,
    setPendingDeleteSession,
    cameras,
    selectedCamera,
    onSelectCamera,
    connected,
    handleOpenCamera,
    handleCloseCamera,
    handleStartRecording,
    handleSkipStep,
    handleRetakeStep,
    handleFinishRecording,
    handleImportVideoFile,
    handleImportSampleVideo,
    handleLoadToPoseBank,
  } = controller;

  const previewRunning = Boolean(captureState?.preview_running);
  const isRecording = Boolean(captureState?.recording);
  const activeStepInfo =
    captureState && captureState.steps[captureState.current_step_idx]
      ? captureState.steps[captureState.current_step_idx]
      : null;

  const cameraOptions =
    cameras.length > 0
      ? cameras.map((name, idx) => ({ value: String(idx), label: name }))
      : [{ value: '0', label: 'Default Camera' }];

  const filteredFrames =
    selectedSession?.curated_frames.filter((f) =>
      frameFilter === 'all' ? true : f.step_id === frameFilter,
    ) ?? [];
  const liveCoveredSectors = captureState ? captureState.sectors.filter((c) => c > 0).length : 0;
  const selectedCoveredSectors = selectedSession
    ? selectedSession.sectors.filter((c) => c > 0).length
    : 0;

  if (previewRunning) {
    return (
      <Section variant="muted" padding={0} height="100%">
        <Layout
          height="fill"
          padding={0}
          content={
            <LayoutContent padding={4} isScrollable={false}>
              <div {...stylex.props(styles.stageViewport)}>
                <Card padding={0} elevation="med" xstyle={styles.liveFrameCard}>
                  <img
                    src={`/api/capture/stream?v=${streamNonce}`}
                    alt="Guided face capture preview"
                    {...stylex.props(styles.liveImg)}
                  />

                  <div {...stylex.props(styles.ringOverlay)}>
                    <FaceIdRingSvg
                      sectors={captureState?.sectors ?? new Array(12).fill(0)}
                      yaw={captureState?.telemetry.yaw ?? 0}
                      pitch={captureState?.telemetry.pitch ?? 0}
                      faceDetected={Boolean(captureState?.telemetry.face_detected)}
                      qualityOk={Boolean(captureState?.telemetry.quality_ok)}
                      activeStep={activeStepInfo?.id ?? null}
                      recording={isRecording}
                    />
                  </div>

                  <MediaTheme mode="dark">
                    <div {...stylex.props(styles.hudTopBar)}>
                      <HStack gap={1.5} vAlign="center">
                        <Badge
                          variant={isRecording ? 'error' : 'neutral'}
                          icon={
                            <StatusDot
                              variant={isRecording ? 'error' : 'success'}
                              label={isRecording ? 'Recording' : 'Camera preview'}
                              isPulsing={isRecording}
                            />
                          }
                          label={
                            <Text size="sm" hasTabularNumbers>
                              {isRecording
                                ? `REC · ${formatDuration(captureState?.elapsed_s ?? 0)}`
                                : 'Preview'}
                            </Text>
                          }
                        />
                        {captureState && (
                          <Badge
                            variant="neutral"
                            label={
                              <Text size="sm" hasTabularNumbers>
                                {liveCoveredSectors}/12 sectors ·{' '}
                                {captureState.curated_count} frames
                              </Text>
                            }
                          />
                        )}
                      </HStack>

                      <div {...stylex.props(styles.hudPointerAuto)}>
                        <IconButton
                          label={soundEnabled ? 'Mute chimes' : 'Unmute chimes'}
                          tooltip={soundEnabled ? 'Mute chimes' : 'Unmute chimes'}
                          variant="secondary"
                          size="sm"
                          icon={<Icon icon={soundEnabled ? Volume2 : VolumeX} size="sm" />}
                          onClick={() => setSoundEnabled(!soundEnabled)}
                        />
                      </div>
                    </div>

                    <div {...stylex.props(styles.hudBottomPrompt)}>
                      <Card padding={2} elevation="med">
                        <VStack gap={0.5} hAlign="center">
                          <Text type="label" weight="semibold" justify="center">
                            {isRecording && activeStepInfo
                              ? activeStepInfo.title
                              : 'Center your face inside the ring'}
                          </Text>
                          <Text size="xsm" color="secondary" justify="center">
                            {captureState?.telemetry.hint ||
                              activeStepInfo?.instruction ||
                              'Press Start Recording when framing and lighting look even.'}
                          </Text>
                        </VStack>
                      </Card>
                    </div>
                  </MediaTheme>
                </Card>
              </div>
            </LayoutContent>
          }
          footer={
            <LayoutFooter padding={0}>
              <Section variant="section" padding={0} dividers={['top']}>
                <HStack gap={2} vAlign="center" hAlign="center" paddingBlock={2} paddingInline={4}>
                  {!isRecording ? (
                    <>
                      <Button
                        label="Start Recording"
                        variant="primary"
                        size="sm"
                        icon={<Icon icon={Play} size="sm" />}
                        isLoading={isBusy}
                        onClick={() => void handleStartRecording()}
                      />
                      <Button
                        label="Close Camera"
                        variant="ghost"
                        size="sm"
                        onClick={() => void handleCloseCamera()}
                      />
                    </>
                  ) : (
                    <>
                      <Button
                        label="Retake Step"
                        variant="ghost"
                        size="sm"
                        icon={<Icon icon={RotateCcw} size="sm" />}
                        onClick={() => void handleRetakeStep()}
                      />
                      <Button
                        label="Skip"
                        variant="ghost"
                        size="sm"
                        icon={<Icon icon={SkipForward} size="sm" />}
                        onClick={() => void handleSkipStep()}
                      />
                      <Divider orientation="vertical" xstyle={styles.dividerVert} />
                      <Button
                        label="Finish & Save"
                        variant="primary"
                        size="sm"
                        icon={<Icon icon={Square} size="sm" />}
                        isLoading={isBusy}
                        onClick={() => void handleFinishRecording()}
                      />
                    </>
                  )}
                </HStack>
              </Section>
            </LayoutFooter>
          }
        />
      </Section>
    );
  }

  if (isImporting) {
    return (
      <Section variant="muted" padding={0} height="100%">
        <Center>
          <Card padding={5} elevation="med" width={420}>
            <VStack gap={3}>
              <HStack gap={2} vAlign="center">
                <Spinner size="sm" />
                <Heading level={3} weight="semibold">
                  Analyzing Video into Training Bundle
                </Heading>
              </HStack>
              <Text color="secondary">
                Running SCRFD + 106-point pose estimation to curate the sharpest frame per yaw/pitch sector.
              </Text>
              <ProgressBar label="Analyzing video frames" isIndeterminate isLabelHidden />
            </VStack>
          </Card>
        </Center>
      </Section>
    );
  }

  if (selectedSession) {
    return (
      <Section variant="muted" padding={0} height="100%">
        <div {...stylex.props(styles.scrollBody)} role="region" aria-label="Capture bundle review">
          <VStack gap={4} padding={6} xstyle={styles.reviewWrap}>
            <HStack hAlign="between" vAlign="center" gap={4} wrap="wrap">
              <VStack gap={0.5}>
                <HStack gap={2} vAlign="center">
                  <Heading level={2} weight="semibold">
                    {selectedSession.label || selectedSession.session_id}
                  </Heading>
                  <Badge
                    variant={selectedCoveredSectors >= 8 ? 'success' : 'neutral'}
                    label={
                      <Text size="sm" hasTabularNumbers>
                        {selectedCoveredSectors}/12 sectors
                      </Text>
                    }
                  />
                </HStack>
                <Text size="sm" color="secondary">
                  {new Date(selectedSession.created_at_unix * 1000).toLocaleString()} ·{' '}
                  {selectedSession.source_kind}
                </Text>
              </VStack>

              <HStack gap={2} vAlign="center">
                <Button
                  label="Load into Pose Bank"
                  variant="primary"
                  size="sm"
                  icon={<Icon icon={Check} size="sm" />}
                  isLoading={isLoadingBank}
                  onClick={() => void handleLoadToPoseBank(selectedSession.session_id)}
                />
                <Button
                  label="New Capture"
                  variant="secondary"
                  size="sm"
                  icon={<Icon icon={Camera} size="sm" />}
                  onClick={() => void handleOpenCamera()}
                />
                <IconButton
                  label="Delete capture bundle"
                  tooltip="Delete bundle"
                  variant="ghost"
                  size="sm"
                  icon={<Icon icon={Trash2} size="sm" />}
                  onClick={() => setPendingDeleteSession(selectedSession)}
                />
              </HStack>
            </HStack>

            <Grid columns={{ minWidth: 300, max: 2 }} gap={4}>
              <Card padding={4} elevation="low">
                <VStack gap={2}>
                  <Text type="label" weight="semibold">
                    Recorded Reference Clip
                  </Text>
                  <video
                    src={api.captureVideoUrl(selectedSession.session_id)}
                    controls
                    playsInline
                    {...stylex.props(styles.reviewVideo)}
                  />
                </VStack>
              </Card>

              <Card padding={4} elevation="low">
                <VStack gap={3}>
                  <Text type="label" weight="semibold">
                    Bundle Metadata
                  </Text>
                  <MetadataList label={{ position: 'start', width: 120 }}>
                    <MetadataListItem label="Curated Frames">
                      <Text size="sm" weight="semibold" hasTabularNumbers>
                        {selectedSession.curated_frames.length}
                      </Text>
                    </MetadataListItem>
                    <MetadataListItem label="Duration">
                      <Text size="sm" hasTabularNumbers>
                        {selectedSession.duration_s.toFixed(1)}s
                      </Text>
                    </MetadataListItem>
                    <MetadataListItem label="Sector Coverage">
                      <Text size="sm" hasTabularNumbers>
                        {selectedCoveredSectors}/12
                      </Text>
                    </MetadataListItem>
                    <MetadataListItem label="Resolution">
                      <Text size="sm" hasTabularNumbers>
                        {selectedSession.width} × {selectedSession.height}
                      </Text>
                    </MetadataListItem>
                  </MetadataList>

                  <Divider />

                  <VStack gap={1}>
                    <HStack gap={1.5} vAlign="center">
                      <Icon icon={FolderOpen} size="sm" color="secondary" />
                      <Text size="xsm" color="secondary">
                        Local Bundle Directory
                      </Text>
                    </HStack>
                    <Code xstyle={styles.bundleCode}>{selectedSession.bundle_dir}</Code>
                  </VStack>
                </VStack>
              </Card>
            </Grid>

            <Card padding={4} elevation="low">
              <VStack gap={3}>
                <HStack hAlign="between" vAlign="center" gap={2} wrap="wrap">
                  <Text type="label" weight="semibold">
                    Curated Training Keyframes ({filteredFrames.length})
                  </Text>
                  <TabList
                    value={frameFilter}
                    onChange={(v) => setFrameFilter(v as 'all' | CaptureStepId)}
                    size="sm"
                    overflow="auto"
                  >
                    <Tab value="all" label="All" />
                    {(Object.keys(STEP_SHORT_LABELS) as CaptureStepId[]).map((sid) => (
                      <Tab key={sid} value={sid} label={STEP_SHORT_LABELS[sid]} />
                    ))}
                  </TabList>
                </HStack>

                {filteredFrames.length === 0 ? (
                  <EmptyState
                    isCompact
                    title="No frames for this step"
                    description="Switch to All to view every curated keyframe in this bundle."
                  />
                ) : (
                  <Grid columns={{ minWidth: 120, max: 6 }} gap={2}>
                    {filteredFrames.map((f) => (
                      <Card key={f.filename} padding={1.5} elevation="none">
                        <VStack gap={1}>
                          <AspectRatio ratio={1} fit="cover">
                            <img
                              src={api.captureFrameUrl(selectedSession.session_id, f.filename)}
                              alt={`${f.step_id} frame`}
                              loading="lazy"
                              {...stylex.props(styles.frameImg)}
                            />
                          </AspectRatio>
                          <HStack hAlign="between" vAlign="center">
                            <Text size="xsm" weight="medium">
                              {STEP_SHORT_LABELS[f.step_id]}
                            </Text>
                            <Text size="xsm" color="secondary" hasTabularNumbers>
                              {Math.round(f.yaw * 62)}°
                            </Text>
                          </HStack>
                        </VStack>
                      </Card>
                    ))}
                  </Grid>
                )}
              </VStack>
            </Card>
          </VStack>
        </div>
      </Section>
    );
  }

  return (
    <Section variant="muted" padding={0} height="100%">
      <Center>
        <VStack gap={4} padding={6} xstyle={styles.emptyCol}>
          <EmptyState
            icon={<Icon icon={Focus} size="lg" color="secondary" />}
            title="Guided 7-Step Face Capture"
            description="Record a clean multi-angle & expression dataset for Pose Bank or fine-tuning, or import an existing clip."
          />

          <VStack gap={4}>
            <HStack gap={2} vAlign="end" hAlign="center" wrap="wrap">
              <Selector
                label="Camera"
                size="sm"
                options={cameraOptions}
                value={String(selectedCamera)}
                onChange={(v) => onSelectCamera(Number(v))}
                isDisabled={!connected || isBusy}
                containerXstyle={styles.cameraSelect}
              />
              <Button
                label="Start Guided Capture"
                variant="primary"
                size="sm"
                icon={<Icon icon={Camera} size="sm" />}
                isDisabled={!connected}
                isLoading={isBusy}
                onClick={() => void handleOpenCamera()}
              />
            </HStack>

            <Divider label="or import video" />

            <HStack gap={2} vAlign="center" hAlign="center" wrap="wrap">
              <FileInput
                label="Import video clip"
                isLabelHidden
                mode="input"
                accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.mkv"
                value={null}
                isDisabled={!connected || isImporting}
                onChange={(f) => {
                  const file = Array.isArray(f) ? f[0] : f;
                  if (file) void handleImportVideoFile(file);
                }}
                placeholder="Choose local MP4 / MOV clip…"
              />
              <Button
                label="Analyze Sample Clip"
                variant="ghost"
                size="sm"
                icon={<Icon icon={Film} size="sm" />}
                isDisabled={!connected}
                isLoading={isImporting}
                onClick={() => void handleImportSampleVideo()}
              />
            </HStack>
          </VStack>
        </VStack>
      </Center>
    </Section>
  );
}

export function CaptureSidePanel({ controller }: { controller: CaptureController }) {
  const {
    captureState,
    sessions,
    selectedSession,
    setSelectedSession,
    isBusy,
    connected,
    pendingDeleteSession,
    setPendingDeleteSession,
    handleOpenCamera,
    handleRetakeStep,
    confirmDeleteSession,
  } = controller;

  const previewRunning = Boolean(captureState?.preview_running);
  const isRecording = Boolean(captureState?.recording);

  return (
    <VStack height="100%" xstyle={styles.sidePanelRoot}>
      <div {...stylex.props(styles.scrollBody)} role="region" aria-label="Capture Guide and Saved Bundles">
        {previewRunning && captureState && (
          <Section padding={3} dividers={['bottom']}>
            <VStack gap={3}>
              <HStack hAlign="between" vAlign="center">
                <Text type="label" weight="semibold">
                  Capture Steps
                </Text>
                <Badge
                  variant="neutral"
                  label={
                    <Text size="sm" hasTabularNumbers>
                      {captureState.steps.filter((s) => s.completed).length}/
                      {captureState.steps.length}
                    </Text>
                  }
                />
              </HStack>

              <Stepper
                orientation="vertical"
                density="compact"
                activeStep={captureState.current_step_idx}
                onStepClick={isRecording ? (idx) => void handleRetakeStep(idx) : undefined}
              >
                {captureState.steps.map((s, idx) => (
                  <Step
                    key={s.id}
                    step={idx}
                    label={s.title}
                    description={s.completed ? `${s.captured} frames` : s.instruction}
                    status={s.completed ? 'success' : 'accent'}
                  />
                ))}
              </Stepper>
            </VStack>
          </Section>
        )}

        <Section padding={3}>
          <VStack gap={2}>
            <HStack hAlign="between" vAlign="center">
              <HStack gap={1.5} vAlign="center">
                <Text type="label" weight="semibold">
                  Saved Bundles
                </Text>
                <Badge
                  variant="neutral"
                  label={
                    <Text size="sm" hasTabularNumbers>
                      {sessions.length}
                    </Text>
                  }
                />
              </HStack>
              {!previewRunning && (
                <IconButton
                  label="Start new capture"
                  tooltip="New capture"
                  variant="ghost"
                  size="sm"
                  icon={<Icon icon={Upload} size="sm" />}
                  isDisabled={!connected || isBusy}
                  onClick={() => void handleOpenCamera()}
                />
              )}
            </HStack>

            {sessions.length === 0 ? (
              <EmptyState
                isCompact
                title="No saved bundles"
                description="Completed guided captures and imported videos appear here."
              />
            ) : (
              <List density="compact" edge="flush">
                {sessions.map((sess) => {
                  const isSel = selectedSession?.session_id === sess.session_id;
                  const covered = sess.sectors.filter((c) => c > 0).length;
                  return (
                    <Item
                      key={sess.session_id}
                      as="li"
                      density="compact"
                      label={sess.label || sess.session_id}
                      description={`${sess.curated_frames.length} frames · ${covered}/12 sectors`}
                      labelLines={1}
                      descriptionLines={1}
                      isSelected={isSel}
                      onClick={() => setSelectedSession(sess)}
                      endContent={
                        <IconButton
                          label={`Delete ${sess.session_id}`}
                          variant="ghost"
                          size="sm"
                          icon={<Icon icon={Trash2} size="sm" />}
                          onClick={() => setPendingDeleteSession(sess)}
                          xstyle={styles.compactAction}
                        />
                      }
                    />
                  );
                })}
              </List>
            )}
          </VStack>
        </Section>
      </div>

      <AlertDialog
        isOpen={pendingDeleteSession !== null}
        onOpenChange={(open) => {
          if (!open) setPendingDeleteSession(null);
        }}
        title="Delete capture bundle?"
        description={
          pendingDeleteSession
            ? `Permanently delete "${pendingDeleteSession.label || pendingDeleteSession.session_id}" and all ${pendingDeleteSession.curated_frames.length} curated frames?`
            : ''
        }
        actionLabel="Delete"
        actionVariant="destructive"
        onAction={() => void confirmDeleteSession()}
      />
    </VStack>
  );
}

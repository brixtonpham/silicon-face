import { useCallback, useEffect, useRef, useState } from 'react';
import * as stylex from '@stylexjs/stylex';
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Camera,
  Check,
  CheckCircle2,
  FolderOpen,
  Play,
  RotateCcw,
  ShieldCheck,
  X,
  XCircle,
  Zap,
} from 'lucide-react';
import { AspectRatio } from '@astryxdesign/core/AspectRatio';
import { Badge } from '@astryxdesign/core/Badge';
import { Banner } from '@astryxdesign/core/Banner';
import { Button } from '@astryxdesign/core/Button';
import { ButtonGroup } from '@astryxdesign/core/ButtonGroup';
import { Card } from '@astryxdesign/core/Card';
import { Code } from '@astryxdesign/core/Code';
import { Divider } from '@astryxdesign/core/Divider';
import { EmptyState } from '@astryxdesign/core/EmptyState';
import { FileInput } from '@astryxdesign/core/FileInput';
import { Grid } from '@astryxdesign/core/Grid';
import { Icon } from '@astryxdesign/core/Icon';
import { Item } from '@astryxdesign/core/Item';
import { List } from '@astryxdesign/core/List';
import { MetadataList, MetadataListItem } from '@astryxdesign/core/MetadataList';
import { ProgressBar } from '@astryxdesign/core/ProgressBar';
import { Section } from '@astryxdesign/core/Section';
import { Spinner } from '@astryxdesign/core/Spinner';
import { HStack, VStack } from '@astryxdesign/core/Stack';
import { Step, Stepper } from '@astryxdesign/core/Stepper';
import { Heading, Text } from '@astryxdesign/core/Text';
import { MediaTheme, useTheme } from '@astryxdesign/core/theme';
import { api } from '../api/client';
import type {
  EngineStatus,
  KycEvalResponse,
  KycGateResult,
  LivePoseTelemetry,
} from '../types/api';

type KycDecision = 'PASS' | 'REVIEW' | 'FAIL';

const styles = stylex.create({
  scrollBody: {
    width: '100%',
    height: '100%',
    overflowY: 'auto',
    overflowX: 'hidden',
    overscrollBehavior: 'contain',
  },
  contentWrap: {
    width: '100%',
    maxWidth: '940px',
    marginInline: 'auto',
  },
  ovalCard: {
    position: 'relative',
    width: 'min(100%, 460px)',
    height: '430px',
    overflow: 'hidden',
    backgroundColor: 'var(--color-background-card)',
  },
  liveImg: {
    position: 'absolute',
    inset: 0,
    width: '100%',
    height: '100%',
    objectFit: 'cover',
    transform: 'scaleX(-1)',
  },
  ovalSvg: {
    position: 'absolute',
    inset: 0,
    width: '100%',
    height: '100%',
    pointerEvents: 'none',
  },
  dirBadgeBase: {
    position: 'absolute',
    pointerEvents: 'none',
  },
  dirLeft: {
    left: 'var(--spacing-3)',
    top: '50%',
    transform: 'translateY(-50%)',
  },
  dirRight: {
    right: 'var(--spacing-3)',
    top: '50%',
    transform: 'translateY(-50%)',
  },
  dirUp: {
    top: 'var(--spacing-3)',
    left: '50%',
    transform: 'translateX(-50%)',
  },
  dirDown: {
    bottom: 'var(--spacing-10)',
    left: '50%',
    transform: 'translateX(-50%)',
  },
  hudBottom: {
    position: 'absolute',
    bottom: 'var(--spacing-3)',
    left: '50%',
    transform: 'translateX(-50%)',
    pointerEvents: 'none',
  },
  hudToastTop: {
    position: 'absolute',
    top: 'var(--spacing-3)',
    left: '50%',
    transform: 'translateX(-50%)',
    pointerEvents: 'none',
  },
  flashOverlay: {
    position: 'fixed',
    inset: 0,
    zIndex: 9999,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    pointerEvents: 'all',
  },
  poseThumbImg: {
    width: '100%',
    height: '100%',
    objectFit: 'cover',
    display: 'block',
  },
  bundleCode: {
    wordBreak: 'break-all',
  },
});

interface KycStageProps {
  status: EngineStatus | null;
  connected: boolean;
  hasSource: boolean;
  thumbVersion: number;
  isLiveBusy: boolean;
  onToggleLive: () => void;
  onNotify: (msg: string, isError?: boolean) => void;
}

type GuidedPhase =
  | 'idle'
  | 'center'
  | 'left'
  | 'right'
  | 'up'
  | 'down'
  | 'return-center'
  | 'flash'
  | 'analyzing'
  | 'result';

interface HistoryItem {
  id: number;
  at: string;
  mode: string;
  model: string;
  decision: KycDecision;
  score: number;
  arcface: number;
  adaface: number;
  pad: number;
  age: number;
  spanDeg: number;
}

const DEFAULT_POSE: LivePoseTelemetry = {
  face_detected: false,
  yaw: 0,
  pitch: 0,
  yaw_deg: 0,
  pitch_deg: 0,
  cx: 0.5,
  cy: 0.5,
  face_scale: 0,
};

const BLANK_GIF = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==';

function badgeVariantFor(
  decision?: KycDecision | string,
): 'success' | 'warning' | 'error' | 'neutral' {
  if (decision === 'PASS') return 'success';
  if (decision === 'REVIEW') return 'warning';
  if (decision === 'FAIL') return 'error';
  return 'neutral';
}

function progressVariantFor(
  status?: string,
): 'success' | 'warning' | 'error' | 'accent' {
  if (status === 'PASS') return 'success';
  if (status === 'REVIEW') return 'warning';
  if (status === 'FAIL') return 'error';
  return 'accent';
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

function playPoseSuccessChime(): void {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(660, now);
    osc.frequency.exponentialRampToValueAtTime(990, now + 0.11);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.08, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.18);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.2);
    window.setTimeout(() => {
      void ctx.close().catch(() => {});
    }, 300);
  } catch {
    // Best-effort audio cue
  }
}

export function KycStage({
  status,
  connected,
  hasSource,
  thumbVersion,
  isLiveBusy,
  onToggleLive,
  onNotify,
}: KycStageProps) {
  const { token } = useTheme();
  const cSuccess = token('--color-success') || '#64af4c';
  const cOnDark = token('--color-on-dark') || '#ffffff';
  const cOverlay = token('--color-overlay') || 'rgba(0,0,0,0.65)';

  const streamImgRef = useRef<HTMLImageElement>(null);
  const cancelRef = useRef(false);
  const poseRef = useRef<LivePoseTelemetry>(DEFAULT_POSE);

  const [streamNonce, setStreamNonce] = useState(1);
  const [phase, setPhase] = useState<GuidedPhase>('idle');
  const [pose, setPose] = useState<LivePoseTelemetry>(DEFAULT_POSE);
  const [holdProgress, setHoldProgress] = useState(0);
  const [poseSuccess, setPoseSuccess] = useState<{ title: string; nextHint: string } | null>(null);
  const [flashColor, setFlashColor] = useState<string | null>(null);
  const [flashStepText, setFlashStepText] = useState<string | null>(null);
  const [result, setResult] = useState<KycEvalResponse | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [analyzeElapsedMs, setAnalyzeElapsedMs] = useState(0);

  const isLive = Boolean(status?.live_running);

  useEffect(() => {
    if (phase !== 'analyzing') {
      setAnalyzeElapsedMs(0);
      return;
    }
    const started = performance.now();
    const id = window.setInterval(() => {
      setAnalyzeElapsedMs(performance.now() - started);
    }, 100);
    return () => window.clearInterval(id);
  }, [phase]);

  const releaseMjpegStream = useCallback(() => {
    if (streamImgRef.current) {
      streamImgRef.current.src = BLANK_GIF;
    }
    void api.closeLiveStream();
  }, []);

  useEffect(() => {
    if (isLive && phase !== 'result' && phase !== 'analyzing') {
      setStreamNonce((n) => n + 1);
    }
  }, [isLive, status?.active_camera, phase]);

  useEffect(() => {
    if (phase === 'analyzing' || phase === 'result') {
      releaseMjpegStream();
    }
  }, [phase, releaseMjpegStream]);

  // Poll 10 Hz live pose telemetry when oval view is active
  useEffect(() => {
    if (!connected || !isLive || phase === 'result' || phase === 'analyzing') return;
    let active = true;
    const tick = async () => {
      try {
        const data = await api.getKycTelemetry();
        if (!active) return;
        poseRef.current = data.pose;
        setPose(data.pose);
      } catch {
        // Ignore transient poll errors
      }
    };
    void tick();
    const timer = window.setInterval(() => {
      void tick();
    }, 100);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [connected, isLive, phase]);

  // Abort local WebKit multipart loader on unmount without closing next tab's stream
  useEffect(() => {
    return () => {
      cancelRef.current = true;
      if (streamImgRef.current) {
        streamImgRef.current.src = BLANK_GIF;
      }
    };
  }, []);

  const celebratePoseSuccess = useCallback(
    async (title: string, nextHint: string, holdMs = 720): Promise<void> => {
      setHoldProgress(1);
      setPoseSuccess({ title, nextHint });
      playPoseSuccessChime();
      await sleep(holdMs);
      setPoseSuccess(null);
      setHoldProgress(0);
    },
    [],
  );

  const recordResult = useCallback(
    (res: KycEvalResponse) => {
      setResult(res);
      if (res.ok && res.decision && typeof res.score === 'number' && res.metrics) {
        setPhase('result');
        const entry: HistoryItem = {
          id: Date.now(),
          at: new Date().toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
          }),
          mode: res.mode ?? 'full',
          model: status?.model ?? 'HyperSwap',
          decision: res.decision,
          score: res.score,
          arcface: res.metrics.arcface,
          adaface: res.metrics.adaface,
          pad: res.metrics.pad_live_pct,
          age: res.metrics.pred_age,
          spanDeg: res.head_turn_span_deg ?? 0,
        };
        setHistory((prev) => [entry, ...prev].slice(0, 6));
        onNotify(
          `Anti-Deepfake ${res.decision}: ${res.score.toFixed(1)}/100 (AF ${res.metrics.arcface.toFixed(2)}, Ada ${res.metrics.adaface.toFixed(2)})`,
          res.decision === 'FAIL',
        );
      } else {
        setPhase('idle');
        onNotify(res.error || 'Anti-Deepfake evaluation failed.', true);
      }
    },
    [onNotify, status?.model],
  );

  const waitForPoseHold = useCallback(
    async (
      predicate: (p: LivePoseTelemetry) => boolean,
      requiredHoldMs: number,
      timeoutMs: number,
    ): Promise<boolean> => {
      const start = Date.now();
      let heldMs = 0;
      let lastTick = Date.now();
      setHoldProgress(0);

      while (!cancelRef.current && Date.now() - start < timeoutMs) {
        await sleep(80);
        const now = Date.now();
        const dt = now - lastTick;
        lastTick = now;
        if (predicate(poseRef.current)) {
          heldMs += dt;
        } else {
          heldMs = Math.max(0, heldMs - dt * 1.4);
        }
        setHoldProgress(Math.min(1, heldMs / requiredHoldMs));
        if (heldMs >= requiredHoldMs) return true;
      }
      return false;
    },
    [],
  );

  const handleCancel = useCallback(() => {
    cancelRef.current = true;
    setFlashColor(null);
    setFlashStepText(null);
    setPoseSuccess(null);
    setHoldProgress(0);
    setPhase('idle');
    setStreamNonce((n) => n + 1);
  }, []);

  const handleStartGuidedKyc = useCallback(async () => {
    if (!hasSource) {
      onNotify('Select a persona or upload an identity in the left panel first.', true);
      return;
    }
    if (!isLive) {
      onNotify('Start the live camera first to run guided verification.', true);
      return;
    }

    cancelRef.current = false;
    setResult(null);
    setPoseSuccess(null);
    setHoldProgress(0);
    setStreamNonce((n) => n + 1);

    try {
      const sess = await api.startKycSession();

      setPhase('center');
      const okCenter = await waitForPoseHold(
        (p) =>
          p.face_detected &&
          Math.abs(p.yaw) <= 0.22 &&
          Math.abs(p.pitch) <= 0.3 &&
          Math.abs(p.cx - 0.5) <= 0.22 &&
          p.face_scale >= 0.18,
        550,
        20000,
      );
      if (cancelRef.current) return;
      if (!okCenter) throw new Error('Timed out waiting for centered pose.');
      await api.captureKycFrame(sess.session_id, 'center');
      await celebratePoseSuccess('Center verified', 'Turn your head gently to the left');
      if (cancelRef.current) return;

      setPhase('left');
      const okLeft = await waitForPoseHold(
        (p) => p.face_detected && p.yaw >= 0.42,
        350,
        20000,
      );
      if (cancelRef.current) return;
      if (!okLeft) throw new Error('Timed out waiting for left head turn.');
      await api.captureKycFrame(sess.session_id, 'left');
      await celebratePoseSuccess('Left angle verified', 'Turn your head gently to the right');
      if (cancelRef.current) return;

      setPhase('right');
      const okRight = await waitForPoseHold(
        (p) => p.face_detected && p.yaw <= -0.42,
        350,
        20000,
      );
      if (cancelRef.current) return;
      if (!okRight) throw new Error('Timed out waiting for right head turn.');
      await api.captureKycFrame(sess.session_id, 'right');
      await celebratePoseSuccess('Right angle verified', 'Tilt your chin slightly up');
      if (cancelRef.current) return;

      setPhase('up');
      const okUp = await waitForPoseHold(
        (p) => p.face_detected && p.pitch <= -0.18,
        320,
        20000,
      );
      if (cancelRef.current) return;
      if (!okUp) throw new Error('Timed out waiting for upward tilt.');
      await api.captureKycFrame(sess.session_id, 'up');
      await celebratePoseSuccess('Up angle verified', 'Tilt your chin slightly down');
      if (cancelRef.current) return;

      setPhase('down');
      const okDown = await waitForPoseHold(
        (p) => p.face_detected && p.pitch >= 0.2,
        320,
        20000,
      );
      if (cancelRef.current) return;
      if (!okDown) throw new Error('Timed out waiting for downward tilt.');
      await api.captureKycFrame(sess.session_id, 'down');
      await celebratePoseSuccess('Down angle verified', 'Return to center for 3D Color Flash');
      if (cancelRef.current) return;

      setPhase('return-center');
      const okReturn = await waitForPoseHold(
        (p) => p.face_detected && Math.abs(p.yaw) <= 0.22 && Math.abs(p.pitch) <= 0.3,
        320,
        15000,
      );
      if (cancelRef.current) return;
      if (!okReturn) throw new Error('Timed out waiting to return to center.');
      await api.captureKycFrame(sess.session_id, 'neutral');
      await celebratePoseSuccess('Centered — starting 3D Flash', 'Hold still for 1.5 seconds', 420);
      if (cancelRef.current) return;

      setPhase('flash');
      setHoldProgress(1);
      for (let i = 0; i < sess.color_sequence.length; i += 1) {
        if (cancelRef.current) return;
        const [r, g, b] = sess.color_sequence[i];
        setFlashColor(`rgb(${r}, ${g}, ${b})`);
        setFlashStepText(`3D Color Flash ${i + 1}/${sess.color_sequence.length} — hold still`);
        await sleep(320);
        if (cancelRef.current) return;
        await api.captureKycFrame(sess.session_id, 'flash');
      }
      setFlashColor(null);
      setFlashStepText(null);

      setPhase('analyzing');
      const evalRes = await api.evaluateKycSession(sess.session_id, 'full', {
        device_label: 'Silicon-Face Native AVFoundation',
        fps: status?.fps ?? 30,
        get_user_media_hooked: false,
        webdriver_detected: false,
      });
      if (!cancelRef.current) {
        recordResult(evalRes);
      }
    } catch (err) {
      setFlashColor(null);
      setFlashStepText(null);
      setPoseSuccess(null);
      setHoldProgress(0);
      setPhase('idle');
      setStreamNonce((n) => n + 1);
      if (!cancelRef.current) {
        onNotify((err as Error).message || 'Guided Anti-Deepfake detection failed.', true);
      }
    }
  }, [
    celebratePoseSuccess,
    hasSource,
    isLive,
    onNotify,
    recordResult,
    status?.fps,
    waitForPoseHold,
  ]);

  const handleQuickCheck = useCallback(async () => {
    if (!hasSource) {
      onNotify('Select a persona in the left panel first.', true);
      return;
    }
    if (!isLive) {
      onNotify('Start Live camera first, or upload a photo.', true);
      return;
    }
    cancelRef.current = false;
    setPhase('analyzing');
    try {
      const res = await api.runQuickKyc();
      recordResult(res);
    } catch (err) {
      setPhase('idle');
      onNotify((err as Error).message || 'Quick Anti-Deepfake check failed.', true);
    }
  }, [hasSource, isLive, onNotify, recordResult]);

  const handlePhotoFile = useCallback(
    async (file: File) => {
      if (!hasSource) {
        onNotify('Select a persona in the left panel first.', true);
        return;
      }
      cancelRef.current = false;
      setPhase('analyzing');
      try {
        const res = await api.verifyKycPhoto(file);
        recordResult(res);
      } catch (err) {
        setPhase('idle');
        onNotify((err as Error).message || 'Photo Anti-Deepfake check failed.', true);
      }
    },
    [hasSource, onNotify, recordResult],
  );

  const stepMeta = (): { title: string; sub: string } => {
    if (poseSuccess) return { title: poseSuccess.title, sub: poseSuccess.nextHint };
    switch (phase) {
      case 'idle':
        return {
          title: 'Multi-Angle Biometric Verification',
          sub: '5-pose head liveness (Center, Left, Right, Up, Down) + 5-color 3D reflection check.',
        };
      case 'center':
        return {
          title: 'Look straight ahead',
          sub: pose.face_detected
            ? 'Center your face inside the oval and hold briefly.'
            : 'Position your face in view of the camera.',
        };
      case 'left':
        return {
          title: 'Slowly turn your head left',
          sub:
            pose.yaw >= 0.42
              ? 'Hold that angle…'
              : `Turn left (${Math.round(pose.yaw_deg)}° · target +17°).`,
        };
      case 'right':
        return {
          title: 'Slowly turn your head right',
          sub:
            pose.yaw <= -0.42
              ? 'Hold that angle…'
              : `Turn right (${Math.round(pose.yaw_deg)}° · target −17°).`,
        };
      case 'up':
        return {
          title: 'Gently tilt your chin up',
          sub:
            pose.pitch <= -0.18
              ? 'Hold that angle…'
              : `Tilt up (pitch ${Math.round(pose.pitch_deg)}°).`,
        };
      case 'down':
        return {
          title: 'Gently tilt your chin down',
          sub:
            pose.pitch >= 0.2
              ? 'Hold that angle…'
              : `Tilt down (pitch ${Math.round(pose.pitch_deg)}°).`,
        };
      case 'return-center':
        return {
          title: 'Return to center',
          sub: 'Look straight ahead for the 5-color 3D reflection liveness check.',
        };
      case 'flash':
        return {
          title: 'Hold still — 3D Color Flash',
          sub: 'Measuring Lambertian 3D reflectance across your face.',
        };
      default:
        return {
          title: 'Evaluating 5-Angle Biometrics',
          sub: 'Scoring ArcFace, AdaFace IR-50, MiniFASNetV2 PAD, Anti-Deepfake ViT, and 3D Color Flash.',
        };
    }
  };

  const phaseRank: Record<GuidedPhase, number> = {
    idle: -1,
    center: 0,
    left: 1,
    right: 2,
    up: 3,
    down: 4,
    'return-center': 5,
    flash: 5,
    analyzing: 6,
    result: 6,
  };
  const curRank = phaseRank[phase];
  const activeGuided =
    phase !== 'idle' && phase !== 'result' && phase !== 'analyzing';

  // Apple Face-ID 60-tick live directional radial ring around the oval
  const cx = 230;
  const cy = 208;
  const rx = 122;
  const ry = 162;
  const perimeter = Math.PI * (3 * (rx + ry) - Math.sqrt((3 * rx + ry) * (rx + 3 * ry)));
  const dashOffset = perimeter * (1 - holdProgress);
  const yawDotX = cx - Math.max(-1, Math.min(1, pose.yaw * 1.4)) * (rx - 12);
  const pitchDotY = cy + Math.max(-1, Math.min(1, pose.pitch * 1.4)) * (ry - 18);

  const isTargetAligned =
    pose.face_detected &&
    ((phase === 'left' && pose.yaw >= 0.42) ||
      (phase === 'right' && pose.yaw <= -0.42) ||
      (phase === 'up' && pose.pitch <= -0.18) ||
      (phase === 'down' && pose.pitch >= 0.2) ||
      ((phase === 'center' || phase === 'return-center') &&
        Math.abs(pose.yaw) <= 0.22 &&
        Math.abs(pose.pitch) <= 0.3));

  const ringStroke =
    poseSuccess || isTargetAligned || holdProgress > 0.05 || phase === 'flash'
      ? cSuccess
      : cOnDark;

  const headDx = pose.face_detected ? -pose.yaw / 0.42 : 0;
  const headDy = pose.face_detected ? pose.pitch / 0.19 : 0;
  const headMag = Math.min(1.2, Math.hypot(headDx, headDy));
  const headAngleRad = Math.atan2(headDy, headDx);

  const TICK_COUNT = 60;
  const faceIdTicks = Array.from({ length: TICK_COUNT }, (_, idx) => {
    const deg = (idx / TICK_COUNT) * 360 - 90;
    const rad = (deg * Math.PI) / 180;
    const normDeg = ((deg % 360) + 360) % 360;
    const isUpArc = normDeg >= 225 && normDeg <= 315;
    const isRightArc = normDeg >= 315 || normDeg <= 45;
    const isDownArc = normDeg >= 45 && normDeg <= 135;
    const isLeftArc = normDeg >= 135 && normDeg <= 225;

    const done =
      curRank >= 5 ||
      (isLeftArc && curRank > 1) ||
      (isRightArc && curRank > 2) ||
      (isUpArc && curRank > 3) ||
      (isDownArc && curRank > 4);

    const angDiff = (a: number, b: number) =>
      Math.abs((((a - b) % 360) + 540) % 360 - 180);
    const activeArcCenter =
      phase === 'left'
        ? 180
        : phase === 'right'
          ? 0
          : phase === 'up'
            ? 270
            : phase === 'down'
              ? 90
              : null;
    const inActiveArc =
      (isLeftArc && phase === 'left') ||
      (isRightArc && phase === 'right') ||
      (isUpArc && phase === 'up') ||
      (isDownArc && phase === 'down') ||
      phase === 'center' ||
      phase === 'return-center';

    const arcFillHit =
      phase === 'center' || phase === 'return-center'
        ? idx / TICK_COUNT <= holdProgress
        : activeArcCenter !== null &&
          inActiveArc &&
          holdProgress > 0.02 &&
          angDiff(normDeg, activeArcCenter) <= 45 * Math.min(1, holdProgress * 1.15);

    const dirCos = Math.cos(rad - headAngleRad);
    const liveGlow =
      pose.face_detected && headMag > 0.22 && dirCos > 0.52
        ? Math.min(1, ((dirCos - 0.52) / 0.42) * ((headMag - 0.22) / 0.55))
        : 0;

    const isLitGreen =
      done || arcFillHit || liveGlow > 0.25 || Boolean(poseSuccess && inActiveArc);
    const outerOffset = isLitGreen ? 22 : inActiveArc ? 17 : 15;
    return {
      idx,
      x1: cx + Math.cos(rad) * (rx + 6),
      y1: cy + Math.sin(rad) * (ry + 6),
      x2: cx + Math.cos(rad) * (rx + outerOffset),
      y2: cy + Math.sin(rad) * (ry + outerOffset),
      stroke: isLitGreen ? cSuccess : cOnDark,
      opacity: isLitGreen ? 1 : inActiveArc ? 0.55 : 0.22,
      width: isLitGreen ? 3.2 : inActiveArc ? 2.4 : 1.9,
    };
  });

  const renderGateIcon = (gate: KycGateResult) => {
    if (gate.status === 'PASS') {
      return <Icon icon={CheckCircle2} size="sm" color="success" />;
    }
    if (gate.status === 'FAIL') {
      return <Icon icon={XCircle} size="sm" color="error" />;
    }
    if (gate.status === 'REVIEW') {
      return <Icon icon={AlertTriangle} size="sm" color="warning" />;
    }
    return <Icon icon={ShieldCheck} size="sm" color="secondary" />;
  };

  const activeSourceName = status?.source_views?.[0]?.name ?? '';
  const isBlueEyeMismatch =
    status?.config.swapper_model === 'hyperswap_1c_blueeye_ft_coreml.onnx' &&
    activeSourceName.length > 0 &&
    !activeSourceName.toLowerCase().includes('sample a') &&
    !activeSourceName.toLowerCase().includes('target 1');

  const meta = stepMeta();

  const directionPrompt =
    phase === 'left'
      ? { pos: styles.dirLeft, icon: ArrowLeft, label: 'Left' }
      : phase === 'right'
        ? { pos: styles.dirRight, icon: ArrowRight, label: 'Right' }
        : phase === 'up'
          ? { pos: styles.dirUp, icon: ArrowUp, label: 'Up' }
          : phase === 'down'
            ? { pos: styles.dirDown, icon: ArrowDown, label: 'Down' }
            : null;

  return (
    <Section variant="muted" padding={0} height="100%">
      {flashColor && (
        <div {...stylex.props(styles.flashOverlay)} style={{ backgroundColor: flashColor }}>
          <MediaTheme mode="dark">
            <Card padding={3} elevation="high">
              <Text type="label" weight="semibold">
                {flashStepText || '3D Color Flash — hold still'}
              </Text>
            </Card>
          </MediaTheme>
        </div>
      )}

      <div {...stylex.props(styles.scrollBody)} role="region" aria-label="Anti-Deepfake Detection Lab">
        <VStack gap={5} padding={6} xstyle={styles.contentWrap}>
          {/* 6-Step Astryx Stepper */}
          <Stepper
            activeStep={Math.max(0, curRank)}
            density="compact"
            label="Anti-deepfake evaluation progress"
          >
            <Step step={0} label="Center" status={curRank > 0 ? 'success' : 'accent'} />
            <Step step={1} label="Left" status={curRank > 1 ? 'success' : 'accent'} />
            <Step step={2} label="Right" status={curRank > 2 ? 'success' : 'accent'} />
            <Step step={3} label="Up" status={curRank > 3 ? 'success' : 'accent'} />
            <Step step={4} label="Down" status={curRank > 4 ? 'success' : 'accent'} />
            <Step step={5} label="3D Flash" status={curRank > 5 ? 'success' : 'accent'} />
          </Stepper>

          {!hasSource && (
            <Banner
              status="info"
              title="No active source loaded"
              description="Choose a sample subject in the left panel before running anti-deepfake evaluation."
            />
          )}

          {isBlueEyeMismatch && (
            <Banner
              status="warning"
              title="Checkpoint tuned for a different sample"
              description={`Active swapper is ${status?.model || 'Sample A FT'}, which is fine-tuned for Sample A. Switch to HyperSwap 1c or Sample C FT for "${activeSourceName}".`}
            />
          )}

          {phase === 'result' && result ? (
            <VStack gap={4}>
              {/* Verdict Summary Card */}
              <Card padding={5} elevation="low">
                <VStack gap={4}>
                  <HStack hAlign="between" vAlign="center" gap={4} wrap="wrap">
                    <VStack gap={1}>
                      <HStack gap={2} vAlign="center">
                        <Heading level={1} weight="bold">
                          <Text size="3xl" weight="bold" hasTabularNumbers>
                            {(result.score ?? 0).toFixed(1)}
                          </Text>
                        </Heading>
                        <Text color="secondary">/ 100</Text>
                        <Badge
                          variant={badgeVariantFor(result.decision)}
                          label={result.decision || 'UNKNOWN'}
                        />
                        <Badge
                          variant="neutral"
                          label={result.mode === 'full' ? 'Full 5-Pose + 3D Flash' : 'Quick Check'}
                        />
                      </HStack>
                      <Text size="sm" color="secondary">
                        Evaluated with {status?.model || 'HyperSwap'} in{' '}
                        {((result.elapsed_ms ?? 0) / 1000).toFixed(2)}s
                        {typeof result.head_turn_span_deg === 'number' && result.head_turn_span_deg > 0
                          ? ` · ${result.head_turn_span_deg.toFixed(0)}° head-turn span`
                          : ''}
                      </Text>
                    </VStack>

                    <HStack gap={2} vAlign="center">
                      <Button
                        label="Run Full Check Again"
                        variant="primary"
                        size="sm"
                        icon={<Icon icon={RotateCcw} size="sm" />}
                        onClick={() => {
                          setPhase('idle');
                          setStreamNonce((n) => n + 1);
                        }}
                      />
                      <Button
                        label="Quick Check"
                        variant="secondary"
                        size="sm"
                        icon={<Icon icon={Zap} size="sm" />}
                        isDisabled={!isLive || !hasSource}
                        onClick={() => void handleQuickCheck()}
                      />
                    </HStack>
                  </HStack>

                  {/* Flags */}
                  <HStack gap={1.5} wrap="wrap">
                    {(result.flags?.length ?? 0) === 0 ? (
                      <Badge
                        variant="success"
                        icon={<Icon icon={Check} size="sm" />}
                        label="All Checks Passed — Zero Flags"
                      />
                    ) : (
                      result.flags?.map((flag) => (
                        <Badge key={flag} variant="error" label={flag} />
                      ))
                    )}
                  </HStack>

                  <Divider />

                  {/* Reference + Captured Pose Strip */}
                  <Grid columns={{ minWidth: 112, max: 6 }} gap={2}>
                    <VStack gap={1}>
                      <AspectRatio ratio={1} fit="cover">
                        <img
                          src={api.sourceThumbUrl(0, thumbVersion)}
                          alt="Reference portrait"
                          {...stylex.props(styles.poseThumbImg)}
                        />
                      </AspectRatio>
                      <Text size="xsm" color="secondary" justify="center">
                        Reference
                      </Text>
                    </VStack>

                    {result.pose_preview_urls && Object.keys(result.pose_preview_urls).length > 0 ? (
                      Object.entries(result.pose_preview_urls).map(([pName, url]) => (
                        <VStack key={pName} gap={1}>
                          <AspectRatio ratio={1} fit="cover">
                            <img
                              src={url}
                              alt={`Captured ${pName}`}
                              {...stylex.props(styles.poseThumbImg)}
                            />
                          </AspectRatio>
                          <Text size="xsm" color="secondary" justify="center">
                            {pName}
                          </Text>
                        </VStack>
                      ))
                    ) : result.preview_url ? (
                      <VStack gap={1}>
                        <AspectRatio ratio={1} fit="cover">
                          <img
                            src={result.preview_url}
                            alt="Captured frame"
                            {...stylex.props(styles.poseThumbImg)}
                          />
                        </AspectRatio>
                        <Text size="xsm" color="secondary" justify="center">
                          Captured
                        </Text>
                      </VStack>
                    ) : null}
                  </Grid>
                </VStack>
              </Card>

              {/* Biometric Gate Cards */}
              {result.gates && result.gates.length > 0 && (
                <Grid columns={{ minWidth: 260, max: 3 }} gap={3}>
                  {result.gates.map((gate) => (
                    <Card key={gate.id} padding={4} elevation="low">
                      <VStack gap={2}>
                        <HStack hAlign="between" vAlign="center" gap={2}>
                          <HStack gap={1.5} vAlign="center">
                            {renderGateIcon(gate)}
                            <Text type="label" weight="semibold" maxLines={1}>
                              {gate.title}
                            </Text>
                          </HStack>
                          <Badge variant={badgeVariantFor(gate.status)} label={gate.status} />
                        </HStack>

                        <ProgressBar
                          label={gate.title}
                          isLabelHidden
                          value={Math.max(0, Math.min(100, gate.score))}
                          max={100}
                          hasValueLabel
                          formatValueLabel={(v) => `${Math.round(v)}`}
                          variant={progressVariantFor(gate.status)}
                        />

                        <Text size="sm" color="secondary">
                          {gate.summary}
                        </Text>
                      </VStack>
                    </Card>
                  ))}
                </Grid>
              )}

              {/* Saved Audit Bundle Path */}
              {result.saved_dataset_dir && (
                <Card padding={3} elevation="none">
                  <HStack gap={2} vAlign="center" wrap="wrap">
                    <Icon icon={FolderOpen} size="sm" color="secondary" />
                    <Text size="sm" color="secondary">
                      Saved forensic report:
                    </Text>
                    <Code xstyle={styles.bundleCode}>{result.saved_dataset_dir}</Code>
                  </HStack>
                </Card>
              )}

              {/* Session History List */}
              {history.length > 0 && (
                <Card padding={4} elevation="low">
                  <VStack gap={2}>
                    <Text type="label" weight="semibold">
                      Session History ({history.length})
                    </Text>
                    <List density="compact" hasDividers edge="flush">
                      {history.map((h) => (
                        <Item
                          key={h.id}
                          as="li"
                          density="compact"
                          label={`${h.score.toFixed(1)}/100 · ${h.model}`}
                          description={`${h.at} · AF ${h.arcface.toFixed(2)} · Ada ${h.adaface.toFixed(2)} · PAD ${h.pad.toFixed(0)}% · Age ${h.age.toFixed(0)}y`}
                          startContent={
                            <Badge variant={badgeVariantFor(h.decision)} label={h.decision} />
                          }
                          endContent={
                            <Badge
                              variant="neutral"
                              label={h.mode === 'full' ? '5-Pose' : 'Quick'}
                            />
                          }
                        />
                      ))}
                    </List>
                  </VStack>
                </Card>
              )}
            </VStack>
          ) : (
            <VStack gap={4} hAlign="center">
              {/* Step Prompt Header */}
              <VStack gap={1} hAlign="center">
                <Heading level={2} weight="semibold" justify="center">
                  {meta.title}
                </Heading>
                <Text color="secondary" justify="center">
                  {meta.sub}
                </Text>
              </VStack>

              {/* Center Evaluating Card OR Live FaceID Oval */}
              {phase === 'analyzing' ? (
                <Card padding={6} elevation="med" width={460}>
                  <VStack gap={4} hAlign="center">
                    <Spinner size="lg" />
                    <VStack gap={1} hAlign="center">
                      <Heading level={3} weight="semibold" justify="center">
                        Running 3-Layer Biometric Evaluation
                      </Heading>
                      <Text size="sm" color="secondary" justify="center">
                        Scoring 5-angle ArcFace & AdaFace identity, MiniFASNetV2 liveness, Anti-Deepfake ViT, and 3D reflectance.
                      </Text>
                    </VStack>
                    <ProgressBar
                      label="Biometric evaluation progress"
                      isIndeterminate
                      isLabelHidden
                    />
                    <MetadataList orientation="horizontal">
                      <MetadataListItem label="Elapsed">
                        <Text size="sm" weight="semibold" hasTabularNumbers>
                          {(analyzeElapsedMs / 1000).toFixed(1)}s
                        </Text>
                      </MetadataListItem>
                      <MetadataListItem label="Engine">
                        <Text size="sm">{status?.model || 'CoreML'}</Text>
                      </MetadataListItem>
                    </MetadataList>
                    <Button
                      label="Cancel"
                      variant="ghost"
                      size="sm"
                      icon={<Icon icon={X} size="sm" />}
                      onClick={handleCancel}
                    />
                  </VStack>
                </Card>
              ) : (
                <Card padding={0} elevation="med" xstyle={styles.ovalCard}>
                  {isLive ? (
                    <>
                      <img
                        ref={streamImgRef}
                        src={`/api/live/stream?kyc=${streamNonce}`}
                        alt="Live Anti-Deepfake preview"
                        {...stylex.props(styles.liveImg)}
                      />

                      <svg
                        viewBox="0 0 460 430"
                        role="img"
                        aria-label="Live head pose alignment ring"
                        {...stylex.props(styles.ovalSvg)}
                      >
                        <defs>
                          <mask id="kyc-oval-cutout">
                            <rect width="460" height="430" fill="white" />
                            <ellipse cx={cx} cy={cy} rx={rx} ry={ry} fill="black" />
                          </mask>
                        </defs>

                        <rect
                          width="460"
                          height="430"
                          fill={cOverlay}
                          mask="url(#kyc-oval-cutout)"
                        />

                        {faceIdTicks.map((t) => (
                          <line
                            key={t.idx}
                            x1={t.x1}
                            y1={t.y1}
                            x2={t.x2}
                            y2={t.y2}
                            stroke={t.stroke}
                            strokeOpacity={t.opacity}
                            strokeWidth={t.width}
                            strokeLinecap="round"
                            style={{
                              transition: 'stroke 110ms ease-out, stroke-width 110ms ease-out, stroke-opacity 110ms ease-out',
                            }}
                          />
                        ))}

                        <ellipse
                          cx={cx}
                          cy={cy}
                          rx={rx}
                          ry={ry}
                          fill="none"
                          stroke={ringStroke}
                          strokeOpacity={0.65}
                          strokeWidth="2.5"
                        />

                        {activeGuided && holdProgress > 0.01 && (
                          <ellipse
                            cx={cx}
                            cy={cy}
                            rx={rx}
                            ry={ry}
                            fill="none"
                            stroke={cSuccess}
                            strokeWidth="4.5"
                            strokeLinecap="round"
                            strokeDasharray={perimeter}
                            strokeDashoffset={dashOffset}
                            transform={`rotate(-90 ${cx} ${cy})`}
                          />
                        )}

                        {pose.face_detected && activeGuided && (
                          <circle
                            cx={yawDotX}
                            cy={pitchDotY}
                            r="6.5"
                            fill={isTargetAligned || holdProgress > 0.05 ? cSuccess : cOnDark}
                            stroke={cOverlay}
                            strokeWidth="2"
                          />
                        )}
                      </svg>

                      <MediaTheme mode="dark">
                        {poseSuccess && (
                          <div {...stylex.props(styles.hudToastTop)}>
                            <Badge
                              variant="success"
                              icon={<Icon icon={Check} size="sm" />}
                              label={poseSuccess.title}
                            />
                          </div>
                        )}

                        {directionPrompt && !poseSuccess && (
                          <div {...stylex.props(styles.dirBadgeBase, directionPrompt.pos)}>
                            <Badge
                              variant={isTargetAligned ? 'success' : 'neutral'}
                              icon={<Icon icon={directionPrompt.icon} size="sm" />}
                              label={directionPrompt.label}
                            />
                          </div>
                        )}

                        <div {...stylex.props(styles.hudBottom)}>
                          <Badge
                            variant="neutral"
                            label={
                              <Text size="sm" hasTabularNumbers>
                                {pose.face_detected
                                  ? `Yaw ${pose.yaw_deg >= 0 ? '+' : ''}${Math.round(pose.yaw_deg)}° · Pitch ${pose.pitch_deg >= 0 ? '+' : ''}${Math.round(pose.pitch_deg)}°`
                                  : 'No face detected'}
                              </Text>
                            }
                          />
                        </div>
                      </MediaTheme>
                    </>
                  ) : (
                    <VStack height="100%" vAlign="center" hAlign="center" padding={5}>
                      <EmptyState
                        isCompact
                        icon={<Icon icon={Camera} size="lg" color="secondary" />}
                        title="Live camera is off"
                        description="Start the live camera to run guided 5-pose verification, or test a static photo below."
                        actions={
                          <Button
                            label="Start Live Camera"
                            variant="primary"
                            size="sm"
                            icon={<Icon icon={Play} size="sm" />}
                            isLoading={isLiveBusy}
                            isDisabled={!connected}
                            onClick={onToggleLive}
                          />
                        }
                      />
                    </VStack>
                  )}
                </Card>
              )}

              {/* Primary Action Controls — Clean, Consistent Sizing, Zero Duplication */}
              {phase !== 'analyzing' && (
                <VStack gap={3} hAlign="center">
                  {activeGuided ? (
                    <Button
                      label="Cancel Verification"
                      variant="secondary"
                      size="sm"
                      icon={<Icon icon={X} size="sm" />}
                      onClick={handleCancel}
                    />
                  ) : (
                    <HStack gap={2} vAlign="center" hAlign="center" wrap="wrap">
                      {isLive && (
                        <ButtonGroup label="Live biometric verification actions" size="sm">
                          <Button
                            label="Begin 5-Pose Verification"
                            variant="primary"
                            size="sm"
                            icon={<Icon icon={ShieldCheck} size="sm" />}
                            isDisabled={!connected || !hasSource}
                            onClick={() => void handleStartGuidedKyc()}
                          />
                          <Button
                            label="Quick Check"
                            variant="secondary"
                            size="sm"
                            icon={<Icon icon={Zap} size="sm" />}
                            isDisabled={!connected || !hasSource}
                            onClick={() => void handleQuickCheck()}
                          />
                        </ButtonGroup>
                      )}

                      <FileInput
                        label="Verify static photo"
                        isLabelHidden
                        mode="input"
                        accept="image/*"
                        value={null}
                        isDisabled={!connected || !hasSource}
                        onChange={(f) => {
                          const file = Array.isArray(f) ? f[0] : f;
                          if (file) void handlePhotoFile(file);
                        }}
                        placeholder="Verify static photo…"
                      />

                      {result && (
                        <Button
                          label="View Last Report"
                          variant="ghost"
                          size="sm"
                          onClick={() => setPhase('result')}
                        />
                      )}
                    </HStack>
                  )}
                </VStack>
              )}
            </VStack>
          )}
        </VStack>
      </div>
    </Section>
  );
}

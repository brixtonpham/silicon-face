import { useCallback, useEffect, useRef, useState } from 'react';
import * as stylex from '@stylexjs/stylex';
import {
  Camera,
  Columns2,
  Download,
  FlipHorizontal2,
  Play,
  Radio,
  Square,
} from 'lucide-react';
import { Badge } from '@astryxdesign/core/Badge';
import { Button } from '@astryxdesign/core/Button';
import { Card } from '@astryxdesign/core/Card';
import { Divider } from '@astryxdesign/core/Divider';
import { EmptyState } from '@astryxdesign/core/EmptyState';
import { Icon } from '@astryxdesign/core/Icon';
import { IconButton } from '@astryxdesign/core/IconButton';
import { Layout, LayoutContent, LayoutFooter } from '@astryxdesign/core/Layout';
import { Section } from '@astryxdesign/core/Section';
import { Selector } from '@astryxdesign/core/Selector';
import { HStack } from '@astryxdesign/core/Stack';
import { StatusDot } from '@astryxdesign/core/StatusDot';
import { Text } from '@astryxdesign/core/Text';
import { ToggleButton } from '@astryxdesign/core/ToggleButton';
import { MediaTheme } from '@astryxdesign/core/theme';
import type { EngineStatus } from '../types/api';

const styles = stylex.create({
  stageViewport: {
    position: 'relative',
    width: '100%',
    height: '100%',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    minHeight: 0,
  },
  frameCard: {
    position: 'relative',
    maxWidth: '100%',
    maxHeight: '100%',
    overflow: 'hidden',
    lineHeight: 0,
    backgroundColor: 'var(--color-background-card)',
  },
  videoImg: {
    display: 'block',
    maxWidth: '100%',
    maxHeight: '72vh',
    width: 'auto',
    height: 'auto',
    objectFit: 'contain',
  },
  videoImgMirrored: {
    transform: 'scaleX(-1)',
  },
  liveOverlay: {
    position: 'absolute',
    top: 'var(--spacing-3)',
    insetInlineStart: 'var(--spacing-3)',
    pointerEvents: 'none',
  },
  cameraSelect: {
    minWidth: '156px',
    maxWidth: '220px',
  },
  footerBar: {
    width: '100%',
    paddingBlock: 'var(--spacing-2)',
    paddingInline: 'var(--spacing-4)',
    display: 'grid',
    gridTemplateColumns: '1fr auto 1fr',
    alignItems: 'center',
    gap: 'var(--spacing-3)',
  },
  footerStart: {
    justifySelf: 'start',
  },
  footerCenter: {
    justifySelf: 'center',
  },
  footerEnd: {
    justifySelf: 'end',
  },
  dividerVert: {
    height: '18px',
    alignSelf: 'center',
  },
});

interface LiveStageProps {
  status: EngineStatus | null;
  connected: boolean;
  splitScreen: boolean;
  virtualCamEnabled: boolean;
  isBusy: boolean;
  isSwitchingModel: boolean;
  selectedCamera: number;
  onSelectCamera: (idx: number) => void;
  onToggleLive: () => void;
  onToggleVirtualCam: () => void;
  onToggleSplit: () => void;
  onSnapshotNotify: (msg: string, isError?: boolean) => void;
}

export function LiveStage({
  status,
  connected,
  splitScreen,
  virtualCamEnabled,
  isBusy,
  isSwitchingModel,
  selectedCamera,
  onSelectCamera,
  onToggleLive,
  onToggleVirtualCam,
  onToggleSplit,
  onSnapshotNotify,
}: LiveStageProps) {
  const imgRef = useRef<HTMLImageElement>(null);
  const [streamNonce, setStreamNonce] = useState(1);
  const [mirrorPreview, setMirrorPreview] = useState(false);

  const isRunning = Boolean(status?.live_running);
  const isReady = connected && status?.boot_state !== 'loading' && status?.boot_state !== 'error';

  useEffect(() => {
    if (isRunning) {
      setStreamNonce((n) => n + 1);
    }
  }, [isRunning, status?.active_camera]);

  // Abort local WKWebView multipart decoder on unmount without racing the next tab's stream
  useEffect(() => {
    return () => {
      if (imgRef.current) {
        imgRef.current.src =
          'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==';
      }
    };
  }, []);

  const cameras = status?.cameras ?? [];
  const cameraOptions =
    cameras.length > 0
      ? cameras.map((name, idx) => ({ value: String(idx), label: name }))
      : [{ value: '0', label: 'Default Camera' }];

  const handleSnapshot = useCallback(() => {
    const img = imgRef.current;
    if (!img || !img.naturalWidth || !img.naturalHeight) {
      onSnapshotNotify('Start the live camera first to capture a snapshot.', true);
      return;
    }
    try {
      const canvas = document.createElement('canvas');
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0);
      canvas.toBlob((blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `silicon-face-live-${Date.now()}.png`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1500);
        onSnapshotNotify('Live snapshot saved as PNG.');
      }, 'image/png');
    } catch {
      onSnapshotNotify('Could not read live stream frame for snapshot.', true);
    }
  }, [onSnapshotNotify]);

  const fps = status?.fps ?? 0;
  const totalMs = status?.last_timings?.total_ms ?? 0;
  const virtualCamActive = Boolean(status?.virtual_cam_active || virtualCamEnabled);
  const virtualCamAvailable = status?.virtual_cam_available ?? true;

  return (
    <Section variant="muted" padding={0} height="100%">
      <Layout
        height="fill"
        padding={0}
        content={
          <LayoutContent padding={4} isScrollable={false}>
            <div {...stylex.props(styles.stageViewport)}>
              {isRunning ? (
                <Card padding={0} elevation="med" xstyle={styles.frameCard}>
                  <img
                    ref={imgRef}
                    src={`/api/live/stream?v=${streamNonce}`}
                    alt="Live Silicon-Face camera preview"
                    crossOrigin="anonymous"
                    {...stylex.props(
                      styles.videoImg,
                      mirrorPreview && styles.videoImgMirrored,
                    )}
                  />
                  <MediaTheme mode="dark">
                    <div {...stylex.props(styles.liveOverlay)}>
                      <Badge
                        variant={virtualCamActive ? 'info' : 'neutral'}
                        icon={
                          <StatusDot
                            variant="success"
                            label="Live stream active"
                            isPulsing
                          />
                        }
                        label={
                          <Text size="sm" hasTabularNumbers>
                            {fps > 0
                              ? `${fps.toFixed(1)} FPS · ${totalMs.toFixed(1)} ms`
                              : 'Streaming'}
                            {virtualCamActive ? ' · OBS Virtual Cam' : ''}
                            {isSwitchingModel ? ' · Loading model…' : ''}
                          </Text>
                        }
                      />
                    </div>
                  </MediaTheme>
                </Card>
              ) : (
                <EmptyState
                  icon={<Icon icon={Camera} size="lg" color="secondary" />}
                  title="Live Stage Ready"
                  description={
                    connected
                      ? 'Select a camera in the toolbar below or press Space to start real-time CoreML + Metal face swap.'
                      : 'Connecting to the local Apple Silicon studio server…'
                  }
                />
              )}
            </div>
          </LayoutContent>
        }
        footer={
          <LayoutFooter padding={0}>
            <Section variant="section" padding={0} dividers={['top']}>
              <div {...stylex.props(styles.footerBar)} role="toolbar" aria-label="Live camera controls">
                <div {...stylex.props(styles.footerStart)}>
                  <Selector
                    label="Camera"
                    isLabelHidden
                    variant="ghost"
                    placement="above"
                    size="sm"
                    options={cameraOptions}
                    value={String(selectedCamera)}
                    onChange={(v) => onSelectCamera(Number(v))}
                    isDisabled={!connected || isBusy}
                    containerXstyle={styles.cameraSelect}
                  />
                </div>

                <div {...stylex.props(styles.footerCenter)}>
                  <Button
                    label={isRunning ? 'Stop' : 'Start Live'}
                    variant={isRunning ? 'destructive' : 'primary'}
                    size="sm"
                    icon={
                      isRunning ? (
                        <Icon icon={Square} size="sm" />
                      ) : (
                        <Icon icon={Play} size="sm" />
                      )
                    }
                    isDisabled={!isReady}
                    isLoading={isBusy}
                    onClick={onToggleLive}
                  />
                </div>

                <HStack gap={1} vAlign="center" xstyle={styles.footerEnd}>
                  <ToggleButton
                    label="Virtual Cam"
                    tooltip={
                      virtualCamAvailable
                        ? 'Stream local output to OBS Virtual Camera (CoreMediaIO virtual video device)'
                        : 'Install OBS Studio to enable OBS Virtual Camera output'
                    }
                    size="sm"
                    isPressed={virtualCamActive}
                    isDisabled={!connected || !virtualCamAvailable}
                    icon={<Icon icon={Radio} size="sm" />}
                    onPressedChange={onToggleVirtualCam}
                  />

                  <ToggleButton
                    label="Mirror"
                    tooltip="Mirror local preview horizontally (Virtual Cam stays un-mirrored)"
                    size="sm"
                    isPressed={mirrorPreview}
                    icon={<Icon icon={FlipHorizontal2} size="sm" />}
                    onPressedChange={setMirrorPreview}
                  />

                  <ToggleButton
                    label="Split"
                    tooltip="Before / After split screen (S)"
                    size="sm"
                    isPressed={splitScreen}
                    isDisabled={!connected}
                    icon={<Icon icon={Columns2} size="sm" />}
                    onPressedChange={onToggleSplit}
                  />

                  <Divider orientation="vertical" xstyle={styles.dividerVert} />

                  <IconButton
                    label="Save live snapshot"
                    tooltip="Save PNG snapshot"
                    variant="ghost"
                    size="sm"
                    icon={<Icon icon={Download} size="sm" />}
                    isDisabled={!isRunning}
                    onClick={handleSnapshot}
                  />
                </HStack>
              </div>
            </Section>
          </LayoutFooter>
        }
      />
    </Section>
  );
}

import { useCallback, useEffect, useRef, useState } from 'react';
import * as stylex from '@stylexjs/stylex';
import {
  Clapperboard,
  Download,
  Film,
  Pause,
  Play,
  RefreshCw,
  Upload,
} from 'lucide-react';
import { Badge } from '@astryxdesign/core/Badge';
import { Banner } from '@astryxdesign/core/Banner';
import { Button } from '@astryxdesign/core/Button';
import { Card } from '@astryxdesign/core/Card';
import { Center } from '@astryxdesign/core/Center';
import { Divider } from '@astryxdesign/core/Divider';
import { EmptyState } from '@astryxdesign/core/EmptyState';
import { FileInput } from '@astryxdesign/core/FileInput';
import { Grid } from '@astryxdesign/core/Grid';
import { Icon } from '@astryxdesign/core/Icon';
import { MetadataList, MetadataListItem } from '@astryxdesign/core/MetadataList';
import { ProgressBar } from '@astryxdesign/core/ProgressBar';
import { Section } from '@astryxdesign/core/Section';
import { Spinner } from '@astryxdesign/core/Spinner';
import { HStack, VStack } from '@astryxdesign/core/Stack';
import { Heading, Text } from '@astryxdesign/core/Text';
import { Toolbar } from '@astryxdesign/core/Toolbar';
import { api } from '../api/client';
import type { SampleAsset, VideoSwapResult } from '../types/api';

const styles = stylex.create({
  scrollBody: {
    width: '100%',
    height: '100%',
    overflowY: 'auto',
    overflowX: 'hidden',
    overscrollBehavior: 'contain',
  },
  emptyCol: {
    width: '100%',
    maxWidth: '540px',
  },
  processingCard: {
    width: '100%',
    maxWidth: '460px',
  },
  compareWrap: {
    width: '100%',
    maxWidth: '1080px',
  },
  videoEl: {
    width: '100%',
    maxHeight: '58vh',
    borderRadius: 'var(--radius-inner)',
    backgroundColor: 'var(--color-background-body)',
    display: 'block',
  },
  dividerVert: {
    height: '20px',
    alignSelf: 'center',
  },
});

interface VideoStageProps {
  sampleVideo: SampleAsset | null;
  connected: boolean;
  hasSource: boolean;
  onNotify: (msg: string, isError?: boolean) => void;
}

type LastVideoSource = { kind: 'file'; file: File } | { kind: 'sample' };

export function VideoStage({
  sampleVideo,
  connected,
  hasSource,
  onNotify,
}: VideoStageProps) {
  const [originalUrl, setOriginalUrl] = useState<string | null>(null);
  const [sourceLabel, setSourceLabel] = useState<string>('');
  const [lastSource, setLastSource] = useState<LastVideoSource | null>(null);
  const [result, setResult] = useState<VideoSwapResult | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);

  const origVideoRef = useRef<HTMLVideoElement>(null);
  const swapVideoRef = useRef<HTMLVideoElement>(null);
  const localObjUrlRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!isProcessing) return;
    const start = Date.now();
    setElapsedSec(0);
    const id = window.setInterval(() => {
      setElapsedSec((Date.now() - start) / 1000);
    }, 100);
    return () => window.clearInterval(id);
  }, [isProcessing]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      if (localObjUrlRef.current) URL.revokeObjectURL(localObjUrlRef.current);
    };
  }, []);

  const processFile = useCallback(
    async (file: File) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;

      if (localObjUrlRef.current) {
        URL.revokeObjectURL(localObjUrlRef.current);
      }
      const objUrl = URL.createObjectURL(file);
      localObjUrlRef.current = objUrl;
      setOriginalUrl(objUrl);
      setSourceLabel(file.name || 'video.mp4');
      setLastSource({ kind: 'file', file });
      setResult(null);
      setIsProcessing(true);

      try {
        const res = await api.swapVideoFile(file, ctrl.signal);
        if (!ctrl.signal.aborted) {
          setResult(res);
          onNotify(`Video processed: ${res.frames} frames at ${res.fps.toFixed(1)} FPS.`);
        }
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          onNotify((err as Error).message || 'Video swap failed.', true);
        }
      } finally {
        if (!ctrl.signal.aborted) {
          setIsProcessing(false);
        }
      }
    },
    [onNotify],
  );

  const processSample = useCallback(async () => {
    if (!sampleVideo) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    setOriginalUrl(sampleVideo.url);
    setSourceLabel(sampleVideo.name);
    setLastSource({ kind: 'sample' });
    setResult(null);
    setIsProcessing(true);

    try {
      const res = await api.swapSampleVideo(ctrl.signal);
      if (!ctrl.signal.aborted) {
        setResult(res);
        onNotify(`Sample video processed: ${res.frames} frames at ${res.fps.toFixed(1)} FPS.`);
      }
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        onNotify((err as Error).message || 'Sample video swap failed.', true);
      }
    } finally {
      if (!ctrl.signal.aborted) {
        setIsProcessing(false);
      }
    }
  }, [sampleVideo, onNotify]);

  const handleReswap = () => {
    if (!lastSource) return;
    if (lastSource.kind === 'file') {
      void processFile(lastSource.file);
    } else {
      void processSample();
    }
  };

  const togglePlaySync = () => {
    const o = origVideoRef.current;
    const s = swapVideoRef.current;
    if (!s) return;
    if (s.paused) {
      if (o) {
        o.currentTime = s.currentTime;
        void o.play();
      }
      void s.play();
      setIsPlaying(true);
    } else {
      o?.pause();
      s.pause();
      setIsPlaying(false);
    }
  };

  const handleCancel = () => {
    abortRef.current?.abort();
    setIsProcessing(false);
    onNotify('Video processing cancelled.');
  };

  const handleDownload = () => {
    if (!result) return;
    const a = document.createElement('a');
    a.href = result.url;
    const base = sourceLabel.replace(/\.[^.]+$/, '') || 'silicon-face';
    a.download = `${base}-swapped.mp4`;
    a.click();
  };

  const canProcess = connected && hasSource;

  return (
    <Section variant="muted" padding={0} height="100%">
      <div {...stylex.props(styles.scrollBody)} role="region" aria-label="Video Studio workspace">
        <Center>
          {isProcessing ? (
            <VStack padding={6} xstyle={styles.processingCard}>
              <Card padding={5} elevation="med">
                <VStack gap={4}>
                  <HStack gap={2} vAlign="center">
                    <Spinner size="sm" />
                    <Heading level={3} weight="semibold">
                      Rendering Video via VideoToolbox
                    </Heading>
                  </HStack>
                  <Text color="secondary">
                    Streaming {sourceLabel} through CoreML + Metal with original audio preserved.
                  </Text>
                  <ProgressBar
                    label="Hardware encode progress"
                    isIndeterminate
                    isLabelHidden
                  />
                  <HStack hAlign="between" vAlign="center">
                    <Text size="sm" color="secondary" hasTabularNumbers>
                      Elapsed {elapsedSec.toFixed(1)}s
                    </Text>
                    <Button
                      label="Cancel"
                      variant="secondary"
                      size="sm"
                      onClick={handleCancel}
                    />
                  </HStack>
                </VStack>
              </Card>
            </VStack>
          ) : result ? (
            <VStack gap={4} padding={5} xstyle={styles.compareWrap}>
              <Grid columns={{ minWidth: 320, max: 2 }} gap={4}>
                {originalUrl && (
                  <Card padding={3} elevation="low">
                    <VStack gap={2}>
                      <HStack hAlign="between" vAlign="center">
                        <Text type="label" weight="semibold">
                          Original
                        </Text>
                        <Text size="sm" color="secondary" maxLines={1}>
                          {sourceLabel}
                        </Text>
                      </HStack>
                      <video
                        ref={origVideoRef}
                        src={originalUrl}
                        muted
                        playsInline
                        controls
                        {...stylex.props(styles.videoEl)}
                      />
                    </VStack>
                  </Card>
                )}

                <Card padding={3} elevation="low">
                  <VStack gap={2}>
                    <HStack hAlign="between" vAlign="center">
                      <Text type="label" weight="semibold">
                        Silicon-Face Output
                      </Text>
                      <Badge variant="success" label="H.264 BT.709" />
                    </HStack>
                    <video
                      ref={swapVideoRef}
                      src={result.url}
                      playsInline
                      controls
                      onPlay={() => {
                        setIsPlaying(true);
                        if (origVideoRef.current && swapVideoRef.current) {
                          origVideoRef.current.currentTime = swapVideoRef.current.currentTime;
                          void origVideoRef.current.play();
                        }
                      }}
                      onPause={() => {
                        setIsPlaying(false);
                        origVideoRef.current?.pause();
                      }}
                      onSeeked={() => {
                        if (origVideoRef.current && swapVideoRef.current) {
                          origVideoRef.current.currentTime = swapVideoRef.current.currentTime;
                        }
                      }}
                      {...stylex.props(styles.videoEl)}
                    />
                  </VStack>
                </Card>
              </Grid>

              <Card padding={3} elevation="low">
                <HStack hAlign="between" vAlign="center" gap={4} wrap="wrap">
                  <MetadataList orientation="horizontal">
                    <MetadataListItem label="Frames">
                      <Text size="sm" weight="semibold" hasTabularNumbers>
                        {result.frames}
                      </Text>
                    </MetadataListItem>
                    <MetadataListItem label="Throughput">
                      <Text size="sm" weight="semibold" hasTabularNumbers>
                        {result.fps.toFixed(1)} FPS
                      </Text>
                    </MetadataListItem>
                    <MetadataListItem label="Elapsed">
                      <Text size="sm" weight="semibold" hasTabularNumbers>
                        {result.elapsed_s.toFixed(1)}s
                      </Text>
                    </MetadataListItem>
                  </MetadataList>

                  <Toolbar
                    label="Video output actions"
                    size="sm"
                    gap={1.5}
                    startContent={
                      <HStack gap={1.5} vAlign="center">
                        <Button
                          label={isPlaying ? 'Pause Sync' : 'Play Sync'}
                          variant="secondary"
                          size="sm"
                          icon={
                            isPlaying ? (
                              <Icon icon={Pause} size="sm" />
                            ) : (
                              <Icon icon={Play} size="sm" />
                            )
                          }
                          onClick={togglePlaySync}
                        />

                        <Button
                          label="Re-swap"
                          variant="secondary"
                          size="sm"
                          icon={<Icon icon={RefreshCw} size="sm" />}
                          isDisabled={!canProcess || !lastSource}
                          onClick={handleReswap}
                        />

                        <Button
                          label="New Video"
                          variant="ghost"
                          size="sm"
                          icon={<Icon icon={Upload} size="sm" />}
                          onClick={() => {
                            setResult(null);
                            setOriginalUrl(null);
                            setLastSource(null);
                          }}
                        />

                        <Divider orientation="vertical" xstyle={styles.dividerVert} />

                        <Button
                          label="Download MP4"
                          variant="primary"
                          size="sm"
                          icon={<Icon icon={Download} size="sm" />}
                          onClick={handleDownload}
                        />
                      </HStack>
                    }
                  />
                </HStack>
              </Card>
            </VStack>
          ) : (
            <VStack gap={4} padding={6} xstyle={styles.emptyCol}>
              <EmptyState
                icon={<Icon icon={Clapperboard} size="lg" color="secondary" />}
                title="Video Batch Studio"
                description="Hardware-accelerated CoreML + Metal + Apple VideoToolbox pipeline with automatic portrait orientation & VFR sync."
              />

              {!hasSource && (
                <Banner
                  status="info"
                  title="Select a source identity first"
                  description="Choose a persona or upload a portrait in the Identity panel before processing video."
                />
              )}

              <FileInput
                label="Target video"
                isLabelHidden
                mode="dropzone"
                accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.mkv"
                value={null}
                isDisabled={!canProcess}
                onChange={(f) => {
                  const file = Array.isArray(f) ? f[0] : f;
                  if (file) void processFile(file);
                }}
                placeholder="Drop an MP4 or MOV clip to swap…"
              />

              {sampleVideo && (
                <Center>
                  <Button
                    label={`Process Sample (${sampleVideo.name})`}
                    variant="secondary"
                    size="sm"
                    icon={<Icon icon={Film} size="sm" />}
                    isDisabled={!canProcess}
                    onClick={() => void processSample()}
                  />
                </Center>
              )}
            </VStack>
          )}
        </Center>
      </div>
    </Section>
  );
}

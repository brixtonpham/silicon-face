import { useCallback, useEffect, useRef, useState } from 'react';
import * as stylex from '@stylexjs/stylex';
import {
  Columns2,
  Download,
  Image as ImageIcon,
  RefreshCw,
} from 'lucide-react';
import { AspectRatio } from '@astryxdesign/core/AspectRatio';
import { Badge } from '@astryxdesign/core/Badge';
import { Banner } from '@astryxdesign/core/Banner';
import { Button } from '@astryxdesign/core/Button';
import { Center } from '@astryxdesign/core/Center';
import { ClickableCard } from '@astryxdesign/core/ClickableCard';
import { Divider } from '@astryxdesign/core/Divider';
import { EmptyState } from '@astryxdesign/core/EmptyState';
import { FileInput } from '@astryxdesign/core/FileInput';
import { Grid } from '@astryxdesign/core/Grid';
import { Icon } from '@astryxdesign/core/Icon';
import { IconButton } from '@astryxdesign/core/IconButton';
import { Layout, LayoutContent, LayoutFooter } from '@astryxdesign/core/Layout';
import { Popover } from '@astryxdesign/core/Popover';
import { Section } from '@astryxdesign/core/Section';
import { HStack, VStack } from '@astryxdesign/core/Stack';
import { Text } from '@astryxdesign/core/Text';
import { ToggleButton } from '@astryxdesign/core/ToggleButton';
import { api } from '../api/client';
import type { SampleAsset, StageTimings } from '../types/api';
import { BeforeAfterSlider } from './BeforeAfterSlider';

const styles = stylex.create({
  stageViewport: {
    width: '100%',
    height: '100%',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    minHeight: 0,
  },
  scrollBody: {
    width: '100%',
    height: '100%',
    overflowY: 'auto',
    overflowX: 'hidden',
    overscrollBehavior: 'contain',
  },
  emptyCol: {
    width: '100%',
    maxWidth: '580px',
  },
  sampleImg: {
    width: '100%',
    height: '100%',
    objectFit: 'cover',
    display: 'block',
  },
  popoverBody: {
    width: '320px',
  },
  dividerVert: {
    height: '20px',
    alignSelf: 'center',
  },
});

type ActiveTarget =
  | { kind: 'file'; file: File; previewUrl: string; name: string }
  | { kind: 'sample'; sample: SampleAsset; previewUrl: string; name: string };

interface PhotoStageProps {
  sampleTargets: SampleAsset[];
  configRevision: number;
  sourceRevision: number;
  hasSource: boolean;
  connected: boolean;
  showCompare: boolean;
  onToggleCompare: () => void;
  onTimings: (timings: StageTimings | null) => void;
  onNotify: (msg: string, isError?: boolean) => void;
}

export function PhotoStage({
  sampleTargets,
  configRevision,
  sourceRevision,
  hasSource,
  connected,
  showCompare,
  onToggleCompare,
  onTimings,
  onNotify,
}: PhotoStageProps) {
  const [target, setTarget] = useState<ActiveTarget | null>(null);
  const [swappedUrl, setSwappedUrl] = useState<string | null>(null);
  const [timings, setTimings] = useState<StageTimings | null>(null);
  const [isSwapping, setIsSwapping] = useState(false);
  const [pickerOpen, setPickerOpen] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const swappedUrlRef = useRef<string | null>(null);

  const runSwap = useCallback(
    async (activeTarget: ActiveTarget) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      setIsSwapping(true);

      try {
        const result =
          activeTarget.kind === 'file'
            ? await api.swapImageFile(activeTarget.file, ctrl.signal)
            : await api.swapSampleImage(activeTarget.sample.id, ctrl.signal);

        if (ctrl.signal.aborted) {
          URL.revokeObjectURL(result.blobUrl);
          return;
        }
        if (swappedUrlRef.current) {
          URL.revokeObjectURL(swappedUrlRef.current);
        }
        swappedUrlRef.current = result.blobUrl;
        setSwappedUrl(result.blobUrl);
        setTimings(result.timings);
        onTimings(result.timings);
      } catch (err) {
        if ((err as Error).name === 'AbortError') return;
        onNotify((err as Error).message || 'Photo swap failed.', true);
      } finally {
        if (!ctrl.signal.aborted) {
          setIsSwapping(false);
        }
      }
    },
    [onNotify, onTimings],
  );

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      if (swappedUrlRef.current) URL.revokeObjectURL(swappedUrlRef.current);
    };
  }, []);

  const targetRef = useRef<ActiveTarget | null>(null);
  targetRef.current = target;

  useEffect(() => {
    if (!targetRef.current || !connected || !hasSource) return;
    const handle = window.setTimeout(() => {
      if (targetRef.current) {
        void runSwap(targetRef.current);
      }
    }, 180);
    return () => window.clearTimeout(handle);
  }, [configRevision, sourceRevision, connected, hasSource, runSwap]);

  const selectFile = useCallback(
    (file: File) => {
      if (target?.kind === 'file') {
        URL.revokeObjectURL(target.previewUrl);
      }
      const next: ActiveTarget = {
        kind: 'file',
        file,
        previewUrl: URL.createObjectURL(file),
        name: file.name || 'target.jpg',
      };
      setTarget(next);
      setPickerOpen(false);
      void runSwap(next);
    },
    [target, runSwap],
  );

  const selectSample = useCallback(
    (sample: SampleAsset) => {
      if (target?.kind === 'file') {
        URL.revokeObjectURL(target.previewUrl);
      }
      const next: ActiveTarget = {
        kind: 'sample',
        sample,
        previewUrl: sample.url,
        name: sample.name,
      };
      setTarget(next);
      setPickerOpen(false);
      void runSwap(next);
    },
    [target, runSwap],
  );

  const handleDownload = () => {
    if (!swappedUrl || !target) return;
    const a = document.createElement('a');
    a.href = swappedUrl;
    const base = target.name.replace(/\.[^.]+$/, '');
    a.download = `${base}-silicon-face.jpg`;
    a.click();
  };

  const canSwap = connected && hasSource;

  return (
    <Section variant="muted" padding={0} height="100%">
      <Layout
        height="fill"
        padding={0}
        content={
          <LayoutContent padding={4} isScrollable={false}>
            {!target ? (
              <div {...stylex.props(styles.scrollBody)} role="region" aria-label="Photo target picker">
                <Center>
                  <VStack gap={4} padding={4} xstyle={styles.emptyCol}>
                    <EmptyState
                      icon={<Icon icon={ImageIcon} size="lg" color="secondary" />}
                      title="Photo Studio"
                      description="Drop a target portrait to preview and wipe before/after with real-time Inspector updates."
                    />

                    {!hasSource && (
                      <Banner
                        status="info"
                        title="Select a source identity first"
                        description="Choose a persona or upload a portrait in the Identity panel on the left."
                      />
                    )}

                    <FileInput
                      label="Target portrait"
                      isLabelHidden
                      mode="dropzone"
                      accept="image/*"
                      value={null}
                      isDisabled={!canSwap}
                      onChange={(f) => {
                        const file = Array.isArray(f) ? f[0] : f;
                        if (file) selectFile(file);
                      }}
                      placeholder="Drop a target photo (JPG, PNG, WebP)…"
                    />

                    {sampleTargets.length > 0 && (
                      <VStack gap={2}>
                        <Text type="label" weight="semibold" color="secondary">
                          Sample Targets
                        </Text>
                        <Grid columns={{ minWidth: 136, max: 4 }} gap={2}>
                          {sampleTargets.map((s) => (
                            <ClickableCard
                              key={s.id}
                              label={`Swap onto ${s.name}`}
                              padding={2}
                              isDisabled={!canSwap}
                              onClick={() => selectSample(s)}
                            >
                              <VStack gap={1.5}>
                                <AspectRatio ratio={1} fit="cover">
                                  <img
                                    src={s.url}
                                    alt={s.name}
                                    {...stylex.props(styles.sampleImg)}
                                  />
                                </AspectRatio>
                                <Text size="sm" weight="medium" maxLines={2}>
                                  {s.name}
                                </Text>
                              </VStack>
                            </ClickableCard>
                          ))}
                        </Grid>
                      </VStack>
                    )}
                  </VStack>
                </Center>
              </div>
            ) : (
              <div {...stylex.props(styles.stageViewport)}>
                <BeforeAfterSlider
                  beforeUrl={target.previewUrl}
                  afterUrl={swappedUrl}
                  beforeLabel="Original"
                  afterLabel="Silicon-Face"
                  isLoading={isSwapping}
                  showCompare={showCompare}
                />
              </div>
            )}
          </LayoutContent>
        }
        footer={
          target ? (
            <LayoutFooter padding={0}>
              <Section variant="section" padding={0} dividers={['top']}>
                <HStack
                  hAlign="between"
                  vAlign="center"
                  gap={3}
                  paddingBlock={2}
                  paddingInline={4}
                >
                  <HStack gap={2} vAlign="center">
                    <Popover
                      label="Choose target photo"
                      isOpen={pickerOpen}
                      onOpenChange={setPickerOpen}
                      placement="above"
                      alignment="start"
                      padding={3}
                      content={
                        <VStack gap={3} xstyle={styles.popoverBody}>
                          <Text type="label" weight="semibold">
                            Choose Target Photo
                          </Text>
                          <FileInput
                            label="Upload target image"
                            isLabelHidden
                            mode="input"
                            accept="image/*"
                            value={null}
                            isDisabled={!canSwap}
                            onChange={(f) => {
                              const file = Array.isArray(f) ? f[0] : f;
                              if (file) selectFile(file);
                            }}
                            placeholder="Browse local image…"
                          />
                          {sampleTargets.length > 0 && (
                            <Grid columns={{ minWidth: 96, max: 3 }} gap={2}>
                              {sampleTargets.map((s) => (
                                <ClickableCard
                                  key={s.id}
                                  label={`Load ${s.name}`}
                                  padding={1.5}
                                  isDisabled={!canSwap}
                                  onClick={() => selectSample(s)}
                                >
                                  <VStack gap={1}>
                                    <AspectRatio ratio={1} fit="cover">
                                      <img
                                        src={s.url}
                                        alt={s.name}
                                        {...stylex.props(styles.sampleImg)}
                                      />
                                    </AspectRatio>
                                    <Text size="xsm" maxLines={2}>
                                      {s.name}
                                    </Text>
                                  </VStack>
                                </ClickableCard>
                              ))}
                            </Grid>
                          )}
                        </VStack>
                      }
                    >
                      <Button
                        label="Change Target"
                        variant="ghost"
                        size="sm"
                        icon={<Icon icon={ImageIcon} size="sm" />}
                        onClick={() => setPickerOpen((o) => !o)}
                      />
                    </Popover>

                    {timings && (
                      <Badge
                        variant="neutral"
                        label={
                          <Text size="sm" hasTabularNumbers>
                            {timings.total_ms.toFixed(1)} ms
                          </Text>
                        }
                      />
                    )}
                  </HStack>

                  <HStack gap={1.5} vAlign="center">
                    <ToggleButton
                      label="Wipe"
                      tooltip="Before / After comparison wipe (S)"
                      size="sm"
                      isPressed={showCompare}
                      icon={<Icon icon={Columns2} size="sm" />}
                      onPressedChange={onToggleCompare}
                    />

                    <IconButton
                      label="Re-swap with current settings"
                      tooltip="Re-swap"
                      variant="ghost"
                      size="sm"
                      icon={<Icon icon={RefreshCw} size="sm" />}
                      isLoading={isSwapping}
                      isDisabled={!canSwap}
                      onClick={() => void runSwap(target)}
                    />

                    <Divider orientation="vertical" xstyle={styles.dividerVert} />

                    <Button
                      label="Download"
                      variant="primary"
                      size="sm"
                      icon={<Icon icon={Download} size="sm" />}
                      isDisabled={!swappedUrl}
                      onClick={handleDownload}
                    />
                  </HStack>
                </HStack>
              </Section>
            </LayoutFooter>
          ) : undefined
        }
      />
    </Section>
  );
}

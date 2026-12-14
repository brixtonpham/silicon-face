import { useState } from 'react';
import * as stylex from '@stylexjs/stylex';
import { Trash2, Upload } from 'lucide-react';
import { AlertDialog } from '@astryxdesign/core/AlertDialog';
import { Avatar } from '@astryxdesign/core/Avatar';
import { Badge } from '@astryxdesign/core/Badge';
import { Button } from '@astryxdesign/core/Button';
import { Collapsible } from '@astryxdesign/core/Collapsible';
import { EmptyState } from '@astryxdesign/core/EmptyState';
import { FileInput } from '@astryxdesign/core/FileInput';
import { Icon } from '@astryxdesign/core/Icon';
import { IconButton } from '@astryxdesign/core/IconButton';
import { Item } from '@astryxdesign/core/Item';
import { List } from '@astryxdesign/core/List';
import { Section } from '@astryxdesign/core/Section';
import { Selector } from '@astryxdesign/core/Selector';
import { HStack, VStack } from '@astryxdesign/core/Stack';
import { StatusDot } from '@astryxdesign/core/StatusDot';
import { Switch } from '@astryxdesign/core/Switch';
import { Text } from '@astryxdesign/core/Text';
import { api } from '../api/client';
import type {
  EnhancerModelInfo,
  SampleAsset,
  SourceView,
  StudioMode,
  SwapperModelInfo,
} from '../types/api';

const styles = stylex.create({
  root: {
    height: '100%',
    display: 'flex',
    flexDirection: 'column',
    backgroundColor: 'var(--color-background-surface)',
  },
  scrollBody: {
    flex: 1,
    minHeight: 0,
    overflowY: 'auto',
    overflowX: 'hidden',
    overscrollBehavior: 'contain',
  },
  compactAction: {
    width: '24px',
    height: '24px',
  },
});

interface IdentityDockProps {
  mode: StudioMode;
  sourceViews: SourceView[];
  samples: SampleAsset[];
  activeSampleId: string | null;
  thumbVersion: number;
  isUploading: boolean;
  swapperModels: SwapperModelInfo[];
  activeSwapperId: string;
  enhancerModels: EnhancerModelInfo[];
  activeEnhancerId: string;
  isSwitchingModel: boolean;
  onSelectSwapper: (id: string) => void;
  onSelectEnhancer: (id: string) => void;
  onSelectSample: (sample: SampleAsset) => void;
  onUploadFiles: (files: File[], append: boolean) => void;
  onDeleteView: (idx: number) => void;
  onOpenPoseBank: () => void;
}

function splitPersonaLabel(raw: string): { title: string; subtitle: string } {
  const m = raw.match(/^(.*?)\s*\((.*?)\)$/);
  if (m) {
    return { title: m[1].trim(), subtitle: m[2].trim() };
  }
  return { title: raw, subtitle: 'Built-in persona' };
}

export function IdentityDock({
  mode,
  sourceViews,
  samples,
  activeSampleId,
  thumbVersion,
  isUploading,
  swapperModels,
  activeSwapperId,
  enhancerModels,
  activeEnhancerId,
  isSwitchingModel,
  onSelectSwapper,
  onSelectEnhancer,
  onSelectSample,
  onUploadFiles,
  onDeleteView,
  onOpenPoseBank,
}: IdentityDockProps) {
  const [appendMode, setAppendMode] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [pendingDeleteIdx, setPendingDeleteIdx] = useState<number | null>(null);

  const handleFileChange = (files: File | File[] | null) => {
    if (!files) return;
    const list = Array.isArray(files) ? files : [files];
    if (list.length > 0) {
      onUploadFiles(list, appendMode);
    }
  };

  const swapperOptions = swapperModels.map((m) => ({
    value: m.id,
    label: m.name,
    description: m.description,
  }));

  const enhancerOptions = [
    {
      value: 'none',
      label: 'Off (Native Metal)',
      description: '30+ FPS real-time pipeline',
    },
    ...enhancerModels.map((e) => ({
      value: e.id,
      label: e.name,
      description: e.badge,
    })),
  ];

  const activeSwapper = swapperModels.find((m) => m.id === activeSwapperId);
  const pendingView =
    pendingDeleteIdx !== null
      ? sourceViews.find((v) => v.idx === pendingDeleteIdx) ?? null
      : null;

  return (
    <VStack height="100%" xstyle={styles.root}>
      <div {...stylex.props(styles.scrollBody)} role="region" aria-label="Identity and Engine panel">
        {/* 1. Personas — Clean Astryx List/Item rows (zero card-wrapping, zero truncation) */}
        {samples.length > 0 && (
          <Section padding={3} dividers={['bottom']}>
            <VStack gap={2}>
              <HStack hAlign="between" vAlign="center">
                <Text type="label" weight="semibold">
                  Personas
                </Text>
                {(isUploading || isSwitchingModel) && (
                  <Badge variant="info" label="Switching…" />
                )}
              </HStack>

              <List density="compact" edge="flush">
                {samples.map((sample) => {
                  const isActive = activeSampleId === sample.id;
                  const { title, subtitle } = splitPersonaLabel(sample.name);
                  return (
                    <Item
                      key={sample.id}
                      as="li"
                      density="compact"
                      label={title}
                      description={subtitle}
                      labelLines={1}
                      descriptionLines={1}
                      isSelected={isActive}
                      isDisabled={isUploading || isSwitchingModel}
                      onClick={() => onSelectSample(sample)}
                      startContent={
                        <Avatar
                          src={sample.url}
                          name={title}
                          size={36}
                          shape="rounded"
                          tooltip={false}
                        />
                      }
                      endContent={
                        isActive ? (
                          <StatusDot variant="accent" label="Active persona" />
                        ) : undefined
                      }
                    />
                  );
                })}
              </List>
            </VStack>
          </Section>
        )}

        {/* 2. Model Engine — Native Astryx Selectors with built-in labels & descriptions */}
        <Section padding={3} dividers={['bottom']}>
          <VStack gap={3}>
            <HStack hAlign="between" vAlign="center">
              <Text type="label" weight="semibold">
                Model Engine
              </Text>
              <Badge variant="neutral" label="CoreML" />
            </HStack>

            {swapperOptions.length > 0 && (
              <Selector
                label="Swapper"
                description={activeSwapper?.description}
                size="sm"
                options={swapperOptions}
                value={activeSwapperId}
                onChange={onSelectSwapper}
                isDisabled={isSwitchingModel}
                isLoading={isSwitchingModel}
                width="100%"
              />
            )}

            <Selector
              label="Face Enhancer"
              size="sm"
              options={enhancerOptions}
              value={activeEnhancerId}
              onChange={onSelectEnhancer}
              isDisabled={isSwitchingModel}
              width="100%"
            />
          </VStack>
        </Section>

        {/* 3. Active Pose Bank (omitted on Pose Bank tab to eliminate side-by-side duplication) */}
        {mode !== 'pose-bank' && (
          <Section padding={3} dividers={['bottom']}>
            <VStack gap={2}>
              <HStack hAlign="between" vAlign="center">
                <HStack gap={1.5} vAlign="center">
                  <Text type="label" weight="semibold">
                    Pose Bank
                  </Text>
                  <Badge
                    variant="neutral"
                    label={
                      <Text size="sm" hasTabularNumbers>
                        {sourceViews.length}
                      </Text>
                    }
                  />
                </HStack>
                <Button
                  label="Manage"
                  variant="ghost"
                  size="sm"
                  onClick={onOpenPoseBank}
                />
              </HStack>

              {sourceViews.length === 0 ? (
                <EmptyState
                  isCompact
                  title="No identity loaded"
                  description="Pick a persona above or upload a portrait below."
                />
              ) : (
                <List density="compact" edge="flush">
                  {sourceViews.map((view) => {
                    const yawDeg = Math.round(view.yaw * 62);
                    const pitchDeg = Math.round(view.pitch * 42);
                    return (
                      <Item
                        key={`${view.idx}-${view.name}`}
                        as="li"
                        density="compact"
                        label={view.name}
                        description={`Yaw ${yawDeg >= 0 ? '+' : ''}${yawDeg}° · Pitch ${pitchDeg >= 0 ? '+' : ''}${pitchDeg}°`}
                        labelLines={1}
                        descriptionLines={1}
                        startContent={
                          <Avatar
                            src={api.sourceThumbUrl(view.idx, thumbVersion)}
                            name={view.name}
                            size={24}
                            shape="rounded"
                            tooltip={false}
                          />
                        }
                        endContent={
                          <IconButton
                            label={`Remove ${view.name}`}
                            icon={<Icon icon={Trash2} size="sm" />}
                            variant="ghost"
                            size="sm"
                            onClick={() => setPendingDeleteIdx(view.idx)}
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
        )}

        {/* 4. Custom Source Upload */}
        <Section padding={3}>
          <Collapsible
            isOpen={uploadOpen}
            onOpenChange={setUploadOpen}
            chevronPosition="end"
            trigger={
              <HStack gap={1.5} vAlign="center">
                <Icon icon={Upload} size="sm" color="secondary" />
                <Text type="label" weight="semibold">
                  Upload Custom Face
                </Text>
              </HStack>
            }
          >
            <VStack gap={3} paddingBlockStart={3}>
              <Switch
                label="Append to Pose Bank"
                labelTooltip="Add uploaded photos as extra angle views instead of replacing the active identity."
                value={appendMode}
                onChange={setAppendMode}
                size="sm"
                labelPosition="start"
                labelSpacing="spread"
              />
              <FileInput
                label="Source portrait"
                isLabelHidden
                mode="dropzone"
                accept="image/*"
                isMultiple
                value={null}
                onChange={handleFileChange}
                isLoading={isUploading}
                placeholder="Drop portrait photo…"
              />
            </VStack>
          </Collapsible>
        </Section>
      </div>

      <AlertDialog
        isOpen={pendingView !== null}
        onOpenChange={(open) => {
          if (!open) setPendingDeleteIdx(null);
        }}
        title="Remove pose angle?"
        description={
          pendingView
            ? `Remove "${pendingView.name}" from the active Pose Bank?`
            : ''
        }
        actionLabel="Remove"
        actionVariant="destructive"
        onAction={() => {
          if (pendingDeleteIdx !== null) {
            onDeleteView(pendingDeleteIdx);
          }
          setPendingDeleteIdx(null);
        }}
      />
    </VStack>
  );
}

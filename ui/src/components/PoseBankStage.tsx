import { useState } from 'react';
import * as stylex from '@stylexjs/stylex';
import { ScanFace, Trash2 } from 'lucide-react';
import { AlertDialog } from '@astryxdesign/core/AlertDialog';
import { AspectRatio } from '@astryxdesign/core/AspectRatio';
import { Badge } from '@astryxdesign/core/Badge';
import { Button } from '@astryxdesign/core/Button';
import { Card } from '@astryxdesign/core/Card';
import { EmptyState } from '@astryxdesign/core/EmptyState';
import { FileInput } from '@astryxdesign/core/FileInput';
import { Grid } from '@astryxdesign/core/Grid';
import { Icon } from '@astryxdesign/core/Icon';
import { MetadataList, MetadataListItem } from '@astryxdesign/core/MetadataList';
import { Section } from '@astryxdesign/core/Section';
import { SelectableCard } from '@astryxdesign/core/SelectableCard';
import { HStack, VStack } from '@astryxdesign/core/Stack';
import { StatusDot } from '@astryxdesign/core/StatusDot';
import { Heading, Text } from '@astryxdesign/core/Text';
import { api } from '../api/client';
import type { SourceView } from '../types/api';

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
    maxWidth: '960px',
    marginInline: 'auto',
  },
  plotSvg: {
    width: '100%',
    height: '216px',
    display: 'block',
  },
  plotNode: {
    cursor: 'pointer',
    outline: 'none',
    ':focus-visible': {
      outlineWidth: 'var(--focus-outline-width)',
      outlineStyle: 'var(--focus-outline-style)',
      outlineColor: 'var(--focus-outline-color)',
    },
  },
  angleImg: {
    width: '100%',
    height: '100%',
    objectFit: 'cover',
    display: 'block',
  },
  detailThumb: {
    width: '72px',
    height: '72px',
    borderRadius: 'var(--radius-inner)',
    objectFit: 'cover',
    flexShrink: 0,
  },
});

interface PoseBankStageProps {
  sourceViews: SourceView[];
  thumbVersion: number;
  isUploading: boolean;
  connected: boolean;
  onUploadAngles: (files: File[], append: boolean) => void;
  onDeleteView: (idx: number) => void;
}

const YAW_MAX = 60;
const PITCH_MAX = 40;

function mapYawToX(yawNorm: number): number {
  const yawDeg = yawNorm * 62;
  const clamped = Math.max(-YAW_MAX, Math.min(YAW_MAX, yawDeg));
  return 190 + (clamped / YAW_MAX) * 96;
}

function mapPitchToY(pitchNorm: number): number {
  const pitchDeg = pitchNorm * 42;
  const clamped = Math.max(-PITCH_MAX, Math.min(PITCH_MAX, pitchDeg));
  // Negative pitch = looking up -> smaller SVG y (top of plot)
  return 110 + (clamped / PITCH_MAX) * 74;
}

export function PoseBankStage({
  sourceViews,
  thumbVersion,
  isUploading,
  connected,
  onUploadAngles,
  onDeleteView,
}: PoseBankStageProps) {
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [pendingDeleteIdx, setPendingDeleteIdx] = useState<number | null>(null);

  const selectedView =
    selectedIdx !== null
      ? sourceViews.find((v) => v.idx === selectedIdx) ?? null
      : null;

  const pendingView =
    pendingDeleteIdx !== null
      ? sourceViews.find((v) => v.idx === pendingDeleteIdx) ?? null
      : null;

  const hasFront = sourceViews.some(
    (v) => Math.abs(v.yaw * 62) <= 15 && Math.abs(v.pitch * 42) <= 15,
  );
  const hasLeft = sourceViews.some((v) => v.yaw * 62 < -15);
  const hasRight = sourceViews.some((v) => v.yaw * 62 > 15);
  const hasPitch = sourceViews.some((v) => Math.abs(v.pitch * 42) > 10);

  return (
    <Section variant="muted" padding={0} height="100%">
      <div {...stylex.props(styles.scrollBody)} role="region" aria-label="Pose Bank Studio">
        <VStack gap={5} padding={6} xstyle={styles.contentWrap}>
          {/* Header */}
          <HStack hAlign="between" vAlign="center" gap={4} wrap="wrap">
            <VStack gap={1}>
              <Heading level={2} weight="semibold">
                Pose Bank
              </Heading>
              <Text color="secondary">
                Interpolate identity embeddings across yaw and pitch from multi-angle portrait references.
              </Text>
            </VStack>
            <Badge
              variant="neutral"
              icon={
                <StatusDot
                  variant={sourceViews.length >= 3 ? 'success' : 'neutral'}
                  label={sourceViews.length >= 3 ? 'Multi-angle ready' : 'Single-angle'}
                />
              }
              label={
                <Text size="sm" hasTabularNumbers>
                  {sourceViews.length} {sourceViews.length === 1 ? 'angle' : 'angles'} loaded
                </Text>
              }
            />
          </HStack>

          {/* Coverage Plot + Add Angles */}
          <Grid columns={{ minWidth: 300, max: 2 }} gap={4}>
            <Card padding={4} elevation="low">
              <VStack gap={3}>
                <HStack hAlign="between" vAlign="center">
                  <Text type="label" weight="semibold">
                    Yaw × Pitch Coverage
                  </Text>
                  <Text size="xsm" color="secondary" hasTabularNumbers>
                    Yaw ±60° · Pitch ±40°
                  </Text>
                </HStack>

                <svg
                  viewBox="0 0 380 220"
                  role="img"
                  aria-label="Head angle coverage scatter plot"
                  {...stylex.props(styles.plotSvg)}
                >
                  <circle
                    cx="190"
                    cy="110"
                    r="74"
                    fill="none"
                    stroke="var(--color-border)"
                    strokeDasharray="3 4"
                  />
                  <circle
                    cx="190"
                    cy="110"
                    r="37"
                    fill="none"
                    stroke="var(--color-border)"
                    strokeDasharray="2 4"
                  />
                  <line x1="84" y1="110" x2="296" y2="110" stroke="var(--color-border)" />
                  <line x1="190" y1="26" x2="190" y2="194" stroke="var(--color-border)" />

                  {/* Corrected sign convention: negative pitch = Tilt Up (top), positive pitch = Tilt Down (bottom) */}
                  <text
                    x="190"
                    y="15"
                    textAnchor="middle"
                    fill="var(--color-text-secondary)"
                    fontSize="10"
                  >
                    TILT UP (−40°)
                  </text>
                  <text
                    x="190"
                    y="214"
                    textAnchor="middle"
                    fill="var(--color-text-secondary)"
                    fontSize="10"
                  >
                    TILT DOWN (+40°)
                  </text>
                  <text
                    x="8"
                    y="113"
                    textAnchor="start"
                    fill="var(--color-text-secondary)"
                    fontSize="10"
                  >
                    LEFT (−60°)
                  </text>
                  <text
                    x="372"
                    y="113"
                    textAnchor="end"
                    fill="var(--color-text-secondary)"
                    fontSize="10"
                  >
                    RIGHT (+60°)
                  </text>

                  {sourceViews.map((v) => {
                    const x = mapYawToX(v.yaw);
                    const y = mapPitchToY(v.pitch);
                    const yawDeg = Math.round(v.yaw * 62);
                    const pitchDeg = Math.round(v.pitch * 42);
                    const isSel = selectedIdx === v.idx;
                    return (
                      <g
                        key={v.idx}
                        role="button"
                        tabIndex={0}
                        aria-label={`Select ${v.name}, yaw ${yawDeg}°, pitch ${pitchDeg}°`}
                        onClick={() => setSelectedIdx(isSel ? null : v.idx)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            setSelectedIdx(isSel ? null : v.idx);
                          }
                        }}
                        {...stylex.props(styles.plotNode)}
                      >
                        <circle
                          cx={x}
                          cy={y}
                          r={isSel ? 12 : 8}
                          fill="var(--color-accent)"
                          fillOpacity={isSel ? 0.24 : 0.14}
                        />
                        <circle
                          cx={x}
                          cy={y}
                          r={isSel ? 5.5 : 4.5}
                          fill="var(--color-accent)"
                          stroke="var(--color-background-surface)"
                          strokeWidth="1.5"
                        />
                        <text
                          x={x}
                          y={y - 10}
                          textAnchor="middle"
                          fill="var(--color-text-primary)"
                          fontSize="9"
                          fontWeight="600"
                        >
                          #{v.idx + 1}
                        </text>
                      </g>
                    );
                  })}
                </svg>

                <HStack gap={2} wrap="wrap">
                  {[
                    { label: 'Front', ok: hasFront },
                    { label: 'Left 3/4', ok: hasLeft },
                    { label: 'Right 3/4', ok: hasRight },
                    { label: 'Up / Down', ok: hasPitch },
                  ].map((item) => (
                    <Badge
                      key={item.label}
                      variant="neutral"
                      icon={
                        <StatusDot
                          variant={item.ok ? 'success' : 'neutral'}
                          label={item.ok ? `${item.label} covered` : `${item.label} missing`}
                        />
                      }
                      label={item.label}
                    />
                  ))}
                </HStack>
              </VStack>
            </Card>

            <Card padding={4} elevation="low">
              <VStack gap={3}>
                <VStack gap={0.5}>
                  <Text type="label" weight="semibold">
                    Add Angle References
                  </Text>
                  <Text size="sm" color="secondary">
                    Upload front, left/right 3/4, and tilt up/down portraits. Each image is automatically aligned and indexed by pose.
                  </Text>
                </VStack>

                <FileInput
                  label="Add pose angles"
                  isLabelHidden
                  mode="dropzone"
                  accept="image/*"
                  isMultiple
                  value={null}
                  isLoading={isUploading}
                  isDisabled={!connected}
                  onChange={(f) => {
                    if (!f) return;
                    const list = Array.isArray(f) ? f : [f];
                    if (list.length > 0) onUploadAngles(list, true);
                  }}
                  placeholder="Drop 1 or more angle photos…"
                />

                <Text size="xsm" color="secondary">
                  Tip: Use the Capture tab or FaceLift 3DGS to generate matched multi-angle sets from a single photo.
                </Text>
              </VStack>
            </Card>
          </Grid>

          {/* Selected Angle Detail Panel (gives plot & card selection a real purpose!) */}
          {selectedView && (
            <Card padding={4} elevation="low">
              <HStack hAlign="between" vAlign="center" gap={4} wrap="wrap">
                <HStack gap={3} vAlign="center">
                  <img
                    src={api.sourceThumbUrl(selectedView.idx, thumbVersion)}
                    alt={selectedView.name}
                    {...stylex.props(styles.detailThumb)}
                  />
                  <VStack gap={1.5}>
                    <Text type="label" weight="semibold">
                      #{selectedView.idx + 1} · {selectedView.name}
                    </Text>
                    <MetadataList orientation="horizontal">
                      <MetadataListItem label="Yaw">
                        <Text size="sm" hasTabularNumbers>
                          {selectedView.yaw * 62 >= 0 ? '+' : ''}
                          {(selectedView.yaw * 62).toFixed(1)}°
                        </Text>
                      </MetadataListItem>
                      <MetadataListItem label="Pitch">
                        <Text size="sm" hasTabularNumbers>
                          {selectedView.pitch * 42 >= 0 ? '+' : ''}
                          {(selectedView.pitch * 42).toFixed(1)}°
                        </Text>
                      </MetadataListItem>
                    </MetadataList>
                  </VStack>
                </HStack>

                <HStack gap={2} vAlign="center">
                  <Button
                    label="Deselect"
                    variant="ghost"
                    size="sm"
                    onClick={() => setSelectedIdx(null)}
                  />
                  <Button
                    label="Remove Angle"
                    variant="destructive"
                    size="sm"
                    icon={<Icon icon={Trash2} size="sm" />}
                    onClick={() => setPendingDeleteIdx(selectedView.idx)}
                  />
                </HStack>
              </HStack>
            </Card>
          )}

          {/* Loaded Angles Grid */}
          {sourceViews.length === 0 ? (
            <EmptyState
              icon={<Icon icon={ScanFace} size="lg" color="secondary" />}
              title="Pose Bank is empty"
              description="Drop one or more portrait photos above, or select a persona in the Identity panel."
            />
          ) : (
            <VStack gap={2}>
              <Text type="label" weight="semibold" color="secondary">
                Loaded Angles ({sourceViews.length})
              </Text>
              <Grid columns={{ minWidth: 156, max: 5 }} gap={3}>
                {sourceViews.map((v) => {
                  const isSel = selectedIdx === v.idx;
                  const yawDeg = Math.round(v.yaw * 62);
                  const pitchDeg = Math.round(v.pitch * 42);
                  return (
                    <SelectableCard
                      key={`${v.idx}-${v.name}`}
                      label={`Inspect ${v.name}`}
                      isSelected={isSel}
                      onChange={() => setSelectedIdx(isSel ? null : v.idx)}
                      padding={2}
                    >
                      <VStack gap={2}>
                        <AspectRatio ratio={1} fit="cover">
                          <img
                            src={api.sourceThumbUrl(v.idx, thumbVersion)}
                            alt={v.name}
                            {...stylex.props(styles.angleImg)}
                          />
                        </AspectRatio>
                        <VStack gap={0.5}>
                          <Text size="sm" weight="medium" maxLines={1}>
                            #{v.idx + 1} · {v.name}
                          </Text>
                          <Text size="xsm" color="secondary" hasTabularNumbers>
                            Yaw {yawDeg >= 0 ? '+' : ''}
                            {yawDeg}° · Pitch {pitchDeg >= 0 ? '+' : ''}
                            {pitchDeg}°
                          </Text>
                        </VStack>
                      </VStack>
                    </SelectableCard>
                  );
                })}
              </Grid>
            </VStack>
          )}
        </VStack>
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
            if (selectedIdx === pendingDeleteIdx) setSelectedIdx(null);
            onDeleteView(pendingDeleteIdx);
          }
          setPendingDeleteIdx(null);
        }}
      />
    </Section>
  );
}

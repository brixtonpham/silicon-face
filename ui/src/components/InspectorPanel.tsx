import * as stylex from '@stylexjs/stylex';
import { RotateCcw } from 'lucide-react';
import { Button } from '@astryxdesign/core/Button';
import { Collapsible } from '@astryxdesign/core/Collapsible';
import { Divider } from '@astryxdesign/core/Divider';
import { Grid } from '@astryxdesign/core/Grid';
import { Icon } from '@astryxdesign/core/Icon';
import { MetadataList, MetadataListItem } from '@astryxdesign/core/MetadataList';
import { ProgressBar } from '@astryxdesign/core/ProgressBar';
import { Section } from '@astryxdesign/core/Section';
import { Slider } from '@astryxdesign/core/Slider';
import { HStack, VStack } from '@astryxdesign/core/Stack';
import { Switch } from '@astryxdesign/core/Switch';
import { Text } from '@astryxdesign/core/Text';
import type { EngineStatus, PipelineConfig, PresetKey, StageTimings } from '../types/api';
import { matchPreset } from '../types/api';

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
  subSwitches: {
    paddingInlineStart: 'var(--spacing-3)',
    borderInlineStartWidth: '1px',
    borderInlineStartStyle: 'solid',
    borderInlineStartColor: 'var(--color-border)',
  },
});

interface InspectorPanelProps {
  config: PipelineConfig;
  status: EngineStatus | null;
  activeTimings: StageTimings | null;
  onPatchConfig: (patch: Partial<PipelineConfig>) => void;
  onApplyPreset: (preset: PresetKey) => void;
}

const pct = (v: number) => `${Math.round(v * 100)}%`;

export function InspectorPanel({
  config,
  status,
  activeTimings,
  onPatchConfig,
  onApplyPreset,
}: InspectorPanelProps) {
  const activePreset = matchPreset(config);
  const timings = activeTimings ?? status?.last_timings ?? null;
  const hasBisenet = status ? status.has_bisenet : true;

  const stages = timings
    ? [
        { label: 'Detect', ms: timings.det_ms },
        { label: 'Warp', ms: timings.warp_ms },
        { label: 'GPU Swap & ANE Parse', ms: timings.infer_ms },
        { label: 'Mask & Lab', ms: timings.mask_lab_ms },
        { label: 'Metal Composite', ms: timings.metal_blend_ms },
      ]
    : [];

  const totalForBars = timings && timings.total_ms > 0 ? timings.total_ms : 1;

  return (
    <VStack height="100%" xstyle={styles.root}>
      <div {...stylex.props(styles.scrollBody)} role="region" aria-label="Engine Inspector">
        {/* 1. Quality Preset */}
        <Section padding={3} dividers={['bottom']}>
          <VStack gap={2}>
            <HStack hAlign="between" vAlign="center">
              <Text type="label" weight="semibold">
                Preset
              </Text>
              {activePreset === null && (
                <Button
                  label="Reset"
                  variant="ghost"
                  size="sm"
                  icon={<Icon icon={RotateCcw} size="sm" />}
                  onClick={() => onApplyPreset('natural')}
                />
              )}
            </HStack>

            <Grid columns={3} gap={1.5}>
              {(
                [
                  { id: 'natural', label: 'Natural' },
                  { id: 'high-fidelity', label: 'High' },
                  { id: 'ultra-fast', label: 'Fast' },
                ] as const
              ).map((preset) => (
                <Button
                  key={preset.id}
                  label={preset.label}
                  size="sm"
                  variant={activePreset === preset.id ? 'secondary' : 'ghost'}
                  width="100%"
                  onClick={() => onApplyPreset(preset.id)}
                />
              ))}
            </Grid>
          </VStack>
        </Section>

        {/* 2. Identity & Geometry */}
        <Section padding={3} dividers={['bottom']}>
          <Collapsible
            defaultIsOpen
            chevronPosition="end"
            trigger={
              <Text type="label" weight="semibold">
                Identity & Shape
              </Text>
            }
          >
            <VStack gap={3} paddingBlockStart={3}>
              <Slider
                label="Identity Strength"
                labelTooltip="Controls how strongly the target persona's ArcFace embedding overrides the driving face."
                min={0.15}
                max={1.0}
                step={0.01}
                value={config.id_weight}
                onChange={(v: number | [number, number]) =>
                  onPatchConfig({ id_weight: Array.isArray(v) ? v[0] : v })
                }
                formatValue={pct}
                valueDisplay="text"
              />

              <Slider
                label="Face Shape Match"
                labelTooltip="Warps outer jaw, cheek, and brow proportions toward the target persona's 3D craniofacial structure."
                min={0}
                max={1.0}
                step={0.05}
                value={config.face_shape_strength ?? 0.55}
                onChange={(v: number | [number, number]) =>
                  onPatchConfig({ face_shape_strength: Array.isArray(v) ? v[0] : v })
                }
                formatValue={pct}
                valueDisplay="text"
              />

              {(config.enhancer_model ?? 'none') !== 'none' && (
                <Slider
                  label="Enhancer Blend"
                  labelTooltip="Mix strength of the neural face restoration pass over the swapped output."
                  min={0}
                  max={1.0}
                  step={0.05}
                  value={config.enhancer_blend ?? 0.55}
                  onChange={(v: number | [number, number]) =>
                    onPatchConfig({ enhancer_blend: Array.isArray(v) ? v[0] : v })
                  }
                  formatValue={pct}
                  valueDisplay="text"
                />
              )}
            </VStack>
          </Collapsible>
        </Section>

        {/* 3. Color & Texture */}
        <Section padding={3} dividers={['bottom']}>
          <Collapsible
            defaultIsOpen
            chevronPosition="end"
            trigger={
              <Text type="label" weight="semibold">
                Color & Texture
              </Text>
            }
          >
            <VStack gap={3} paddingBlockStart={3}>
              <Slider
                label="Skin Color Match"
                labelTooltip="Adapts ambient room lighting and white balance from the live camera onto the swapped face."
                min={0}
                max={1.0}
                step={0.05}
                value={config.color_strength}
                onChange={(v: number | [number, number]) =>
                  onPatchConfig({ color_strength: Array.isArray(v) ? v[0] : v })
                }
                formatValue={pct}
                valueDisplay="text"
              />

              <Slider
                label="Source Skin Tone"
                labelTooltip="Preserves the target persona's natural skin undertone rather than shifting completely to the camera subject's tone."
                min={0}
                max={1.0}
                step={0.02}
                value={config.skin_tone_preserve ?? 0.88}
                onChange={(v: number | [number, number]) =>
                  onPatchConfig({ skin_tone_preserve: Array.isArray(v) ? v[0] : v })
                }
                formatValue={pct}
                valueDisplay="text"
              />

              <Slider
                label="Clarity / Sharpness"
                labelTooltip="Metal unsharp mask restoring micro-contrast after 256px CoreML inference."
                min={0}
                max={0.8}
                step={0.05}
                value={config.sharpen_strength}
                onChange={(v: number | [number, number]) =>
                  onPatchConfig({ sharpen_strength: Array.isArray(v) ? v[0] : v })
                }
                formatValue={pct}
                valueDisplay="text"
              />

              <Slider
                label="Micro-Pore Transfer"
                labelTooltip="Transfers subtle high-frequency camera skin grain to eliminate smooth synthetic texture."
                min={0}
                max={0.45}
                step={0.02}
                value={config.pore_transfer}
                onChange={(v: number | [number, number]) =>
                  onPatchConfig({ pore_transfer: Array.isArray(v) ? v[0] : v })
                }
                formatValue={pct}
                valueDisplay="text"
              />
            </VStack>
          </Collapsible>
        </Section>

        {/* 4. Pipeline & Masks */}
        <Section padding={3} dividers={['bottom']}>
          <Collapsible
            defaultIsOpen={false}
            chevronPosition="end"
            trigger={
              <Text type="label" weight="semibold">
                Pipeline & Masks
              </Text>
            }
          >
            <VStack gap={3} paddingBlockStart={3}>
              <Switch
                label="4-Level Metal Laplacian"
                labelTooltip="Frequency-band pyramid blending eliminates visible jaw and hairline seams."
                value={config.use_laplacian}
                onChange={(checked) => onPatchConfig({ use_laplacian: checked })}
                size="sm"
                labelPosition="start"
                labelSpacing="spread"
              />

              <Switch
                label="BiSeNet Semantic Mask"
                labelTooltip="ANE face parsing keeps hands, hair, and eyeglasses naturally in front of the swapped face."
                value={config.use_semantic_mask}
                onChange={(checked) => onPatchConfig({ use_semantic_mask: checked })}
                isDisabled={!hasBisenet}
                size="sm"
                labelPosition="start"
                labelSpacing="spread"
              />

              {config.use_semantic_mask && hasBisenet && (
                <VStack gap={2} xstyle={styles.subSwitches}>
                  <Switch
                    label="Protect Eyes & Glasses"
                    value={config.protect_glasses}
                    onChange={(checked) => onPatchConfig({ protect_glasses: checked })}
                    size="sm"
                    labelPosition="start"
                    labelSpacing="spread"
                  />
                  <Switch
                    label="Protect Mouth & Teeth"
                    value={config.protect_mouth}
                    onChange={(checked) => onPatchConfig({ protect_mouth: checked })}
                    size="sm"
                    labelPosition="start"
                    labelSpacing="spread"
                  />
                </VStack>
              )}

              <Switch
                label="Dual One-Euro Stabilizer"
                labelTooltip="Adaptive landmark smoothing that removes micro-jitter without adding lag on fast turns."
                value={config.use_one_euro}
                onChange={(checked) => onPatchConfig({ use_one_euro: checked })}
                size="sm"
                labelPosition="start"
                labelSpacing="spread"
              />

              <Switch
                label="Before / After Split"
                value={config.split_screen}
                onChange={(checked) => onPatchConfig({ split_screen: checked })}
                size="sm"
                labelPosition="start"
                labelSpacing="spread"
              />

              <Divider />

              <Slider
                label="Mask Tightness"
                labelTooltip="Higher values pull the blend mask inward away from hair and collar edges."
                min={0.1}
                max={0.65}
                step={0.02}
                value={config.mask_low ?? 0.3}
                onChange={(v: number | [number, number]) => {
                  const low = Array.isArray(v) ? v[0] : v;
                  onPatchConfig({
                    mask_low: low,
                    mask_high: Math.max(low + 0.18, config.mask_high ?? 0.72),
                  });
                }}
                formatValue={pct}
                valueDisplay="text"
              />

              <Slider
                label="Mask Feather"
                labelTooltip="Gaussian feather radius in pixels along the face boundary."
                min={1.0}
                max={12.0}
                step={0.5}
                value={config.mask_blur_sigma ?? 4.5}
                onChange={(v: number | [number, number]) =>
                  onPatchConfig({ mask_blur_sigma: Array.isArray(v) ? v[0] : v })
                }
                formatValue={(v) => `${v.toFixed(1)} px`}
                valueDisplay="text"
              />
            </VStack>
          </Collapsible>
        </Section>

        {/* 5. Performance Telemetry */}
        <Section padding={3}>
          <Collapsible
            defaultIsOpen={false}
            chevronPosition="end"
            trigger={
              <Text type="label" weight="semibold">
                Stage Telemetry
              </Text>
            }
          >
            <VStack gap={3} paddingBlockStart={3}>
              <MetadataList label={{ position: 'start', width: 92 }}>
                <MetadataListItem label="Device">
                  <Text size="sm">{status?.device || 'Apple Silicon'}</Text>
                </MetadataListItem>
                <MetadataListItem label="Model">
                  <Text size="sm" maxLines={1}>
                    {status?.model || 'CoreML'}
                  </Text>
                </MetadataListItem>
                <MetadataListItem label="Frame Time">
                  <Text size="sm" weight="semibold" hasTabularNumbers>
                    {timings ? `${timings.total_ms.toFixed(1)} ms` : '—'}
                  </Text>
                </MetadataListItem>
              </MetadataList>

              {stages.length > 0 && (
                <VStack gap={2}>
                  {stages.map((s) => (
                    <ProgressBar
                      key={s.label}
                      label={s.label}
                      value={Math.min(100, (s.ms / totalForBars) * 100)}
                      max={100}
                      hasValueLabel
                      formatValueLabel={() => `${s.ms.toFixed(1)} ms`}
                      variant="accent"
                    />
                  ))}
                </VStack>
              )}
            </VStack>
          </Collapsible>
        </Section>
      </div>
    </VStack>
  );
}

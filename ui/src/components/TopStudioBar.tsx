import * as stylex from '@stylexjs/stylex';
import {
  Camera,
  Clapperboard,
  Focus,
  Image as ImageIcon,
  Keyboard,
  Moon,
  PanelLeft,
  PanelRight,
  ScanFace,
  ShieldCheck,
  Sun,
} from 'lucide-react';
import { Badge } from '@astryxdesign/core/Badge';
import { Divider } from '@astryxdesign/core/Divider';
import { Icon } from '@astryxdesign/core/Icon';
import { IconButton } from '@astryxdesign/core/IconButton';
import { Kbd } from '@astryxdesign/core/Kbd';
import { MetadataList, MetadataListItem } from '@astryxdesign/core/MetadataList';
import { Popover } from '@astryxdesign/core/Popover';
import { HStack, VStack } from '@astryxdesign/core/Stack';
import { StatusDot } from '@astryxdesign/core/StatusDot';
import { Tab, TabList } from '@astryxdesign/core/TabList';
import { Text } from '@astryxdesign/core/Text';
import { ToggleButton } from '@astryxdesign/core/ToggleButton';
import { TopNav } from '@astryxdesign/core/TopNav';
import type { EngineStatus, StageTimings, StudioMode } from '../types/api';

const styles = stylex.create({
  dividerVert: {
    height: '18px',
    alignSelf: 'center',
  },
  shortcutsBox: {
    minWidth: '256px',
  },
  brandTitle: {
    whiteSpace: 'nowrap',
  },
});

interface TopStudioBarProps {
  mode: StudioMode;
  onModeChange: (mode: StudioMode) => void;
  status: EngineStatus | null;
  connected: boolean;
  activeTimings: StageTimings | null;
  colorMode: 'light' | 'dark';
  onToggleColorMode: () => void;
  isDockCollapsed: boolean;
  onToggleDock: () => void;
  isInspectorCollapsed: boolean;
  onToggleInspector: () => void;
  hasRightPanel: boolean;
  rightPanelLabel: string;
}

const SHORTCUTS: Array<{ label: string; keys: string }> = [
  { label: 'Live stage', keys: '1' },
  { label: 'Guided capture', keys: '2' },
  { label: 'Photo swap', keys: '3' },
  { label: 'Video batch', keys: '4' },
  { label: 'Pose bank', keys: '5' },
  { label: 'Anti-Deepfake lab', keys: '6' },
  { label: 'Start / Stop live', keys: 'Space' },
  { label: 'Split / Wipe preview', keys: 'S' },
  { label: 'Toggle right panel', keys: 'I' },
  { label: 'Toggle color theme', keys: 'T' },
];

export function TopStudioBar({
  mode,
  onModeChange,
  status,
  connected,
  activeTimings,
  colorMode,
  onToggleColorMode,
  isDockCollapsed,
  onToggleDock,
  isInspectorCollapsed,
  onToggleInspector,
  hasRightPanel,
  rightPanelLabel,
}: TopStudioBarProps) {
  const isBooting = status?.boot_state === 'loading';
  const isBootError = status?.boot_state === 'error';

  const statusVariant = !connected || isBootError
    ? 'error'
    : isBooting
      ? 'warning'
      : status?.live_running
        ? 'success'
        : 'accent';

  const statusTooltip = !connected
    ? 'Engine offline'
    : isBootError
      ? status?.boot_error || 'Engine error'
      : isBooting
        ? `${status?.boot_stage || 'Warming up CoreML'} (${status?.boot_progress ?? 0}%)`
        : `${status?.device || 'Apple Silicon'} · ${status?.model || 'CoreML Ready'}`;

  const totalMs = activeTimings?.total_ms ?? status?.last_timings?.total_ms ?? null;
  const fpsValue = status?.live_running && status.fps > 0 ? status.fps : null;
  const statusBadgeText = isBooting
    ? `Warming ${status?.boot_progress ?? 0}%`
    : fpsValue !== null && totalMs !== null
      ? `${fpsValue.toFixed(1)} FPS · ${totalMs.toFixed(1)} ms`
      : totalMs !== null
        ? `${totalMs.toFixed(1)} ms`
        : status?.live_running
          ? 'Live'
          : status?.model || (connected ? 'Ready' : 'Offline');

  return (
    <TopNav
      label="Silicon-Face Studio navigation"
      startContent={
        <HStack gap={2} vAlign="center">
          <ToggleButton
            label={isDockCollapsed ? 'Show Identity panel' : 'Hide Identity panel'}
            tooltip={isDockCollapsed ? 'Show Identity panel' : 'Hide Identity panel'}
            isPressed={!isDockCollapsed}
            onPressedChange={onToggleDock}
            size="sm"
            isIconOnly
            icon={<Icon icon={PanelLeft} size="sm" />}
          />
          <HStack gap={1.5} vAlign="center">
            <Icon icon={ScanFace} size="sm" color="primary" />
            <Text type="label" weight="semibold" xstyle={styles.brandTitle}>
              Silicon-Face
            </Text>
          </HStack>
        </HStack>
      }
      centerContent={
        <TabList
          value={mode}
          onChange={(v) => onModeChange(v as StudioMode)}
          size="sm"
        >
          <Tab value="live" label="Live" icon={<Icon icon={Camera} size="sm" />} />
          <Tab value="capture" label="Capture" icon={<Icon icon={Focus} size="sm" />} />
          <Tab value="photo" label="Photo" icon={<Icon icon={ImageIcon} size="sm" />} />
          <Tab value="video" label="Video" icon={<Icon icon={Clapperboard} size="sm" />} />
          <Tab value="pose-bank" label="Pose Bank" icon={<Icon icon={ScanFace} size="sm" />} />
          <Tab value="kyc" label="Anti-Deepfake" icon={<Icon icon={ShieldCheck} size="sm" />} />
        </TabList>
      }
      endContent={
        <HStack gap={1.5} vAlign="center">
          <HStack gap={1.5} vAlign="center">
            <StatusDot
              variant={statusVariant}
              label={statusTooltip}
              tooltip={statusTooltip}
              isPulsing={Boolean(status?.live_running || isBooting)}
            />
            <Badge
              variant={
                !connected || isBootError
                  ? 'error'
                  : status?.live_running
                    ? 'success'
                    : 'neutral'
              }
              label={
                <Text size="sm" hasTabularNumbers>
                  {statusBadgeText}
                </Text>
              }
            />
          </HStack>

          <Divider orientation="vertical" xstyle={styles.dividerVert} />

          <Popover
            label="Keyboard shortcuts"
            placement="below"
            alignment="end"
            padding={3}
            content={
              <VStack gap={2} xstyle={styles.shortcutsBox}>
                <Text type="label" weight="semibold">
                  Keyboard Shortcuts
                </Text>
                <MetadataList label={{ position: 'start', width: 176 }}>
                  {SHORTCUTS.map((s) => (
                    <MetadataListItem key={s.keys} label={s.label}>
                      <Kbd keys={s.keys} />
                    </MetadataListItem>
                  ))}
                </MetadataList>
              </VStack>
            }
          >
            <IconButton
              label="Keyboard shortcuts"
              tooltip="Keyboard shortcuts"
              icon={<Icon icon={Keyboard} size="sm" />}
              variant="ghost"
              size="sm"
              onClick={() => {}}
            />
          </Popover>

          <IconButton
            label={colorMode === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            tooltip={colorMode === 'dark' ? 'Switch to light mode (T)' : 'Switch to dark mode (T)'}
            icon={<Icon icon={colorMode === 'dark' ? Sun : Moon} size="sm" />}
            variant="ghost"
            size="sm"
            onClick={onToggleColorMode}
          />

          {hasRightPanel && (
            <ToggleButton
              label={isInspectorCollapsed ? `Show ${rightPanelLabel}` : `Hide ${rightPanelLabel}`}
              tooltip={isInspectorCollapsed ? `Show ${rightPanelLabel} (I)` : `Hide ${rightPanelLabel} (I)`}
              isPressed={!isInspectorCollapsed}
              onPressedChange={onToggleInspector}
              size="sm"
              isIconOnly
              icon={<Icon icon={PanelRight} size="sm" />}
            />
          )}
        </HStack>
      }
    />
  );
}

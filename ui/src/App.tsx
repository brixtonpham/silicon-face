import { useCallback, useEffect, useRef, useState } from 'react';
import * as stylex from '@stylexjs/stylex';
import { Banner } from '@astryxdesign/core/Banner';
import { Button } from '@astryxdesign/core/Button';
import { Card } from '@astryxdesign/core/Card';
import { LayerProvider } from '@astryxdesign/core/Layer';
import {
  Layout,
  LayoutContent,
  LayoutHeader,
  LayoutPanel,
} from '@astryxdesign/core/Layout';
import { ProgressBar } from '@astryxdesign/core/ProgressBar';
import { ResizeHandle, useResizable } from '@astryxdesign/core/Resizable';
import { Section } from '@astryxdesign/core/Section';
import { Spinner } from '@astryxdesign/core/Spinner';
import { HStack, VStack } from '@astryxdesign/core/Stack';
import { Heading, Text } from '@astryxdesign/core/Text';
import { Theme } from '@astryxdesign/core/theme';
import { useToast } from '@astryxdesign/core/Toast';
import { themes, defaultThemeSlug } from './astryx-themes';
import { api } from './api/client';
import {
  CaptureSidePanel,
  CaptureStage,
  useCaptureController,
} from './components/CaptureStage';
import { IdentityDock } from './components/IdentityDock';
import { InspectorPanel } from './components/InspectorPanel';
import { KycStage } from './components/KycStage';
import { LiveStage } from './components/LiveStage';
import { PhotoStage } from './components/PhotoStage';
import { PoseBankStage } from './components/PoseBankStage';
import { TopStudioBar } from './components/TopStudioBar';
import { VideoStage } from './components/VideoStage';
import type {
  EngineStatus,
  PipelineConfig,
  PresetKey,
  SampleAsset,
  SamplesResponse,
  StageTimings,
  StudioMode,
} from './types/api';
import { DEFAULT_CONFIG, PRESET_CONFIGS } from './types/api';

const styles = stylex.create({
  canvasColumn: {
    height: '100%',
    width: '100%',
    display: 'flex',
    flexDirection: 'column',
    backgroundColor: 'var(--color-background-body)',
    overflow: 'hidden',
  },
  stageArea: {
    flex: 1,
    minHeight: 0,
    position: 'relative',
    overflow: 'hidden',
  },
  bootBackdrop: {
    position: 'absolute',
    inset: 0,
    zIndex: 20,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'var(--color-background-body)',
    padding: 'var(--spacing-6)',
  },
});

const VALID_MODES: StudioMode[] = ['live', 'capture', 'photo', 'video', 'pose-bank', 'kyc'];

function readInitialMode(): StudioMode {
  const params = new URLSearchParams(window.location.search);
  const queryTab = params.get('tab') as StudioMode | null;
  if (queryTab && VALID_MODES.includes(queryTab)) return queryTab;
  const hash = window.location.hash.replace(/^#/, '') as StudioMode;
  return VALID_MODES.includes(hash) ? hash : 'live';
}

function readInitialColorMode(): 'light' | 'dark' {
  const theme = new URLSearchParams(window.location.search).get('theme');
  return theme === 'light' ? 'light' : 'dark';
}

interface StudioWorkspaceProps {
  colorMode: 'light' | 'dark';
  onToggleColorMode: () => void;
}

function StudioWorkspace({ colorMode, onToggleColorMode }: StudioWorkspaceProps) {
  const showToast = useToast();

  const [mode, setMode] = useState<StudioMode>(readInitialMode);
  const [photoCompare, setPhotoCompare] = useState(true);
  const [status, setStatus] = useState<EngineStatus | null>(null);
  const [connected, setConnected] = useState(false);
  const [offlineMsg, setOfflineMsg] = useState<string | null>(null);

  const [config, setConfig] = useState<PipelineConfig>(DEFAULT_CONFIG);
  const [configRevision, setConfigRevision] = useState(0);
  const [sourceRevision, setSourceRevision] = useState(0);
  const [thumbVersion, setThumbVersion] = useState(1);

  const [samples, setSamples] = useState<SamplesResponse>({
    sources: [],
    targets: [],
    video: null,
  });
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);
  const [selectedCamera, setSelectedCamera] = useState(0);
  const [virtualCamEnabled, setVirtualCamEnabled] = useState(false);
  const [isLiveBusy, setIsLiveBusy] = useState(false);
  const [isSwitchingModel, setIsSwitchingModel] = useState(false);
  const [isUploadingSource, setIsUploadingSource] = useState(false);
  const [photoTimings, setPhotoTimings] = useState<StageTimings | null>(null);

  const hasHydratedConfigRef = useRef(false);
  const hasPickedDefaultCameraRef = useRef(false);
  const hasConnectedOnceRef = useRef(false);
  const mountedAtRef = useRef(Date.now());
  const pendingPatchRef = useRef<Partial<PipelineConfig>>({});
  const patchTimerRef = useRef<number | null>(null);
  const lastLocalEditAtRef = useRef(0);

  const dockResizable = useResizable({
    defaultSize: 256,
    minSize: 220,
    maxSize: 336,
    collapsible: true,
    autoSaveId: 'silicon-face-dock-width',
  });

  const inspectorResizable = useResizable({
    defaultSize: 296,
    minSize: 264,
    maxSize: 380,
    collapsible: true,
    autoSaveId: 'silicon-face-inspector-width',
  });

  const notify = useCallback(
    (msg: string, isError = false) => {
      showToast({
        body: msg,
        type: isError ? 'error' : 'info',
        isAutoHide: !isError,
        autoHideDuration: 3200,
        uniqueID: isError ? undefined : `sf-toast-${msg}`,
      });
    },
    [showToast],
  );

  const fetchStatus = useCallback(async (signal?: AbortSignal) => {
    try {
      const next = await api.getStatus(signal);
      if (signal?.aborted) return;
      hasConnectedOnceRef.current = true;
      setStatus(next);
      setConnected(true);
      setOfflineMsg(null);
      if (next.active_camera !== null) {
        hasPickedDefaultCameraRef.current = true;
        setSelectedCamera(next.active_camera);
      } else if (!hasPickedDefaultCameraRef.current && next.cameras.length > 0) {
        hasPickedDefaultCameraRef.current = true;
        const physicalIdx = next.cameras.findIndex(
          (name) => !name.toLowerCase().includes('obs virtual camera'),
        );
        if (physicalIdx >= 0) {
          setSelectedCamera(physicalIdx);
        }
      }
      // Hydrate active persona highlight from loaded source views
      if (next.source_views.length > 0) {
        const firstName = next.source_views[0].name;
        setActiveSampleId((prev) => {
          if (prev !== null) return prev;
          if (firstName.includes('Sample A') || firstName.includes('Target 1')) return 'src_user';
          if (firstName.includes('Sample C') || firstName.includes('Target 3')) return 'src_target3';
          if (firstName.includes('Sample B') || firstName.includes('Target 2')) return 'src_target2';
          return prev;
        });
      }
      // Hydrate config from server initially or when user hasn't edited recently
      const sinceEdit = Date.now() - lastLocalEditAtRef.current;
      if (!hasHydratedConfigRef.current || sinceEdit > 1500) {
        hasHydratedConfigRef.current = true;
        setConfig((prev) => ({ ...prev, ...next.config }));
      }
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
      setConnected(false);
      // Grace period during initial localhost server startup so we never flash an error banner at boot
      if (hasConnectedOnceRef.current || Date.now() - mountedAtRef.current > 2500) {
        setOfflineMsg(
          'Cannot reach the Silicon-Face Rust engine on /api. Start `silicon-face serve` to enable live Metal processing.',
        );
      }
    }
  }, []);

  // Load samples once when connected
  useEffect(() => {
    const ctrl = new AbortController();
    api
      .getSamples(ctrl.signal)
      .then((data) => {
        if (!ctrl.signal.aborted) {
          setSamples(data);
        }
      })
      .catch(() => {
        // Handled by status banner
      });
    return () => ctrl.abort();
  }, [connected]);

  // Poll engine status cleanly (fast during warm-up boot, medium while live, gentle when idle)
  const isEngineBooting = status?.boot_state === 'loading' || (!connected && !offlineMsg);
  useEffect(() => {
    const ctrl = new AbortController();
    void fetchStatus(ctrl.signal);

    const intervalMs = isEngineBooting ? 250 : status?.live_running ? 1200 : 3500;
    const timer = window.setInterval(() => {
      void fetchStatus();
    }, intervalMs);

    return () => {
      ctrl.abort();
      window.clearInterval(timer);
    };
  }, [fetchStatus, isEngineBooting, status?.live_running]);

  const flushConfigPatch = useCallback(async () => {
    const patch = pendingPatchRef.current;
    if (Object.keys(patch).length === 0) return;
    pendingPatchRef.current = {};

    try {
      const updated = await api.patchConfig(patch);
      setConfig((prev) => ({ ...prev, ...updated }));
      setConfigRevision((r) => r + 1);
    } catch (err) {
      notify((err as Error).message || 'Failed to update engine config.', true);
    }
  }, [notify]);

  const handlePatchConfig = useCallback(
    (patch: Partial<PipelineConfig>, immediate = false) => {
      lastLocalEditAtRef.current = Date.now();
      setConfig((prev) => ({ ...prev, ...patch }));
      pendingPatchRef.current = { ...pendingPatchRef.current, ...patch };

      if (patchTimerRef.current !== null) {
        window.clearTimeout(patchTimerRef.current);
        patchTimerRef.current = null;
      }

      if (immediate) {
        void flushConfigPatch();
      } else {
        patchTimerRef.current = window.setTimeout(() => {
          patchTimerRef.current = null;
          void flushConfigPatch();
        }, 120);
      }
    },
    [flushConfigPatch],
  );

  const handleApplyPreset = useCallback(
    (preset: PresetKey) => {
      const values = PRESET_CONFIGS[preset];
      handlePatchConfig(values, true);
      const targetEnhancer =
        preset === 'high-fidelity' ? 'gfpgan_1.4.onnx' : 'none';
      const hasTargetEnhancer =
        targetEnhancer === 'none' ||
        (status?.enhancer_models ?? []).some((e) => e.id === targetEnhancer);
      if (hasTargetEnhancer && (config.enhancer_model ?? 'none') !== targetEnhancer) {
        void api.selectEnhancerModel(targetEnhancer).then((res) => {
          setStatus((prev) =>
            prev
              ? {
                  ...prev,
                  config: { ...prev.config, enhancer_model: res.enhancer_model },
                }
              : prev,
          );
          setConfig((prev) => ({ ...prev, enhancer_model: res.enhancer_model }));
        });
      }
    },
    [config.enhancer_model, handlePatchConfig, status?.enhancer_models],
  );

  const handleSelectSampleSource = useCallback(
    async (sample: SampleAsset) => {
      setIsUploadingSource(true);
      setIsSwitchingModel(true);
      try {
        const res = await api.loadSampleSource(sample.id);
        setActiveSampleId(sample.id);
        setStatus((prev) =>
          prev
            ? {
                ...prev,
                source_views: res.source_views,
                model: res.model ?? prev.model,
                config: {
                  ...prev.config,
                  swapper_model: res.swapper_model ?? prev.config.swapper_model,
                },
              }
            : prev,
        );
        if (res.swapper_model) {
          setConfig((prev) => ({ ...prev, swapper_model: res.swapper_model }));
        }
        setThumbVersion((v) => v + 1);
        setSourceRevision((r) => r + 1);
      } catch (err) {
        notify((err as Error).message || 'Failed to load sample source.', true);
      } finally {
        setIsUploadingSource(false);
        setIsSwitchingModel(false);
      }
    },
    [notify],
  );

  const handleUploadSourceFiles = useCallback(
    async (files: File[], appendFirst: boolean) => {
      setIsUploadingSource(true);
      try {
        let latestViews = status?.source_views ?? [];
        for (let i = 0; i < files.length; i += 1) {
          const shouldAppend = i === 0 ? appendFirst : true;
          const res = await api.uploadSource(files[i], shouldAppend);
          latestViews = res.source_views;
        }
        setActiveSampleId(null);
        setStatus((prev) => (prev ? { ...prev, source_views: latestViews } : prev));
        setThumbVersion((v) => v + 1);
        setSourceRevision((r) => r + 1);
      } catch (err) {
        notify((err as Error).message || 'Failed to upload source face.', true);
      } finally {
        setIsUploadingSource(false);
      }
    },
    [notify, status?.source_views],
  );

  const handleDeleteSourceView = useCallback(
    async (idx: number) => {
      try {
        const res = await api.deleteSourceView(idx);
        setStatus((prev) => (prev ? { ...prev, source_views: res.source_views } : prev));
        setThumbVersion((v) => v + 1);
        setSourceRevision((r) => r + 1);
      } catch (err) {
        notify((err as Error).message || 'Failed to remove source view.', true);
      }
    },
    [notify],
  );

  const handleToggleLive = useCallback(async () => {
    if (!connected || isLiveBusy || status?.boot_state === 'loading') return;
    setIsLiveBusy(true);
    try {
      if (status?.live_running) {
        await api.stopLive();
        setStatus((prev) =>
          prev ? { ...prev, live_running: false, virtual_cam_active: false, fps: 0 } : prev,
        );
      } else {
        const res = await api.startLive(selectedCamera, 1280, 720, virtualCamEnabled);
        setStatus((prev) =>
          prev
            ? {
                ...prev,
                live_running: true,
                active_camera: selectedCamera,
                virtual_cam_active: Boolean(res.virtual_cam_active),
              }
            : prev,
        );
      }
    } catch (err) {
      notify((err as Error).message || 'Could not toggle live camera.', true);
    } finally {
      setIsLiveBusy(false);
    }
  }, [connected, isLiveBusy, notify, selectedCamera, status?.boot_state, status?.live_running, virtualCamEnabled]);

  const handleToggleVirtualCam = useCallback(async () => {
    if (!connected) return;
    const next = !virtualCamEnabled;
    if (next && status?.virtual_cam_available === false) {
      notify(
        'OBS Virtual Camera driver not active. Open OBS once and enable Camera Extensions in System Settings.',
        true,
      );
      return;
    }
    try {
      await api.setVirtualCam(next);
      setVirtualCamEnabled(next);
      setStatus((prev) =>
        prev
          ? {
              ...prev,
              virtual_cam_active: Boolean(prev.live_running && next),
            }
          : prev,
      );
    } catch (err) {
      notify((err as Error).message || 'Could not toggle Virtual Cam.', true);
    }
  }, [connected, notify, status?.virtual_cam_available, virtualCamEnabled]);

  const handleSelectCamera = useCallback(
    async (idx: number) => {
      setSelectedCamera(idx);
      if (status?.live_running) {
        setIsLiveBusy(true);
        try {
          await api.startLive(idx, 1280, 720);
          setStatus((prev) => (prev ? { ...prev, active_camera: idx } : prev));
        } catch (err) {
          notify((err as Error).message || 'Failed to switch camera.', true);
        } finally {
          setIsLiveBusy(false);
        }
      }
    },
    [notify, status?.live_running],
  );

  const handleToggleSplit = useCallback(() => {
    handlePatchConfig({ split_screen: !config.split_screen }, true);
  }, [config.split_screen, handlePatchConfig]);

  const handleSelectSwapper = useCallback(
    async (id: string) => {
      if (!connected || isSwitchingModel) return;
      setIsSwitchingModel(true);
      try {
        const res = await api.selectSwapperModel(id);
        setStatus((prev) =>
          prev
            ? {
                ...prev,
                model: res.model,
                config: { ...prev.config, swapper_model: res.swapper_model },
              }
            : prev,
        );
        setConfig((prev) => ({ ...prev, swapper_model: res.swapper_model }));
        setSourceRevision((r) => r + 1);
      } catch (err) {
        notify((err as Error).message || 'Failed to switch swapper model.', true);
      } finally {
        setIsSwitchingModel(false);
      }
    },
    [connected, isSwitchingModel, notify],
  );

  const handleSelectEnhancer = useCallback(
    async (id: string) => {
      if (!connected || isSwitchingModel) return;
      setIsSwitchingModel(true);
      try {
        const res = await api.selectEnhancerModel(id);
        setStatus((prev) =>
          prev
            ? {
                ...prev,
                config: { ...prev.config, enhancer_model: res.enhancer_model },
              }
            : prev,
        );
        setConfig((prev) => ({ ...prev, enhancer_model: res.enhancer_model }));
        setSourceRevision((r) => r + 1);
      } catch (err) {
        notify((err as Error).message || 'Failed to load Face Enhancer.', true);
      } finally {
        setIsSwitchingModel(false);
      }
    },
    [connected, isSwitchingModel, notify],
  );

  // Global keyboard shortcuts (non-intrusive: ignores form fields and modifier combos)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }

      if (e.key === '1') {
        setMode('live');
      } else if (e.key === '2') {
        setMode('capture');
      } else if (e.key === '3') {
        setMode('photo');
      } else if (e.key === '4') {
        setMode('video');
      } else if (e.key === '5') {
        setMode('pose-bank');
      } else if (e.key === '6') {
        setMode('kyc');
      } else if (e.key === 't' || e.key === 'T') {
        onToggleColorMode();
      } else if (e.key === 'i' || e.key === 'I') {
        if (mode !== 'kyc') {
          if (inspectorResizable.isCollapsed) {
            inspectorResizable.expand();
          } else {
            inspectorResizable.collapse();
          }
        }
      } else if (e.key === 's' || e.key === 'S') {
        if (mode === 'photo') {
          setPhotoCompare((c) => !c);
        } else {
          handleToggleSplit();
        }
      } else if (e.key === ' ' && mode === 'live') {
        e.preventDefault();
        void handleToggleLive();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleToggleLive, handleToggleSplit, inspectorResizable, mode, onToggleColorMode]);

  useEffect(() => {
    if (window.location.hash !== `#${mode}`) {
      window.history.replaceState(null, '', `${window.location.search}#${mode}`);
    }
  }, [mode]);

  useEffect(() => {
    const onHashChange = () => {
      const hash = window.location.hash.replace(/^#/, '') as StudioMode;
      if (VALID_MODES.includes(hash)) {
        setMode(hash);
      }
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const captureCtrl = useCaptureController({
    active: mode === 'capture',
    status,
    connected,
    selectedCamera,
    onSelectCamera: (idx) => setSelectedCamera(idx),
    onSourceViewsUpdated: (views) => {
      setStatus((prev) => (prev ? { ...prev, source_views: views } : prev));
      setThumbVersion((v) => v + 1);
      setSourceRevision((r) => r + 1);
    },
    onNotify: notify,
  });

  const activeTimings =
    mode === 'photo' ? (photoTimings ?? status?.last_timings ?? null) : (status?.last_timings ?? null);
  const sourceViews = status?.source_views ?? [];
  const hasRightPanel = mode !== 'kyc';
  const rightPanelLabel = mode === 'capture' ? 'Capture Guide' : 'Engine Inspector';

  return (
    <Section variant="section" padding={0} height="100%">
      <Layout
        height="fill"
        padding={0}
        header={
          <LayoutHeader hasDivider padding={0}>
            <TopStudioBar
              mode={mode}
              onModeChange={setMode}
              status={status}
              connected={connected}
              activeTimings={activeTimings}
              colorMode={colorMode}
              onToggleColorMode={onToggleColorMode}
              isDockCollapsed={dockResizable.isCollapsed}
              onToggleDock={() =>
                dockResizable.isCollapsed ? dockResizable.expand() : dockResizable.collapse()
              }
              isInspectorCollapsed={inspectorResizable.isCollapsed}
              onToggleInspector={() =>
                inspectorResizable.isCollapsed
                  ? inspectorResizable.expand()
                  : inspectorResizable.collapse()
              }
              hasRightPanel={hasRightPanel}
              rightPanelLabel={rightPanelLabel}
            />
          </LayoutHeader>
        }
        start={
          <>
            <LayoutPanel
              resizable={dockResizable}
              padding={0}
              isScrollable={false}
              label="Identity Dock"
              role="complementary"
            >
              <IdentityDock
                mode={mode}
                sourceViews={sourceViews}
                samples={samples.sources}
                activeSampleId={activeSampleId}
                thumbVersion={thumbVersion}
                isUploading={isUploadingSource}
                swapperModels={status?.swapper_models ?? []}
                activeSwapperId={config.swapper_model ?? 'hyperswap_1c_256_coreml.onnx'}
                enhancerModels={status?.enhancer_models ?? []}
                activeEnhancerId={config.enhancer_model ?? 'none'}
                isSwitchingModel={isSwitchingModel}
                onSelectSwapper={(id) => void handleSelectSwapper(id)}
                onSelectEnhancer={(id) => void handleSelectEnhancer(id)}
                onSelectSample={(s) => void handleSelectSampleSource(s)}
                onUploadFiles={(files, append) => void handleUploadSourceFiles(files, append)}
                onDeleteView={(idx) => void handleDeleteSourceView(idx)}
                onOpenPoseBank={() => setMode('pose-bank')}
              />
            </LayoutPanel>
            <ResizeHandle
              resizable={dockResizable}
              hasDivider
              label="Resize Identity Dock"
            />
          </>
        }
        content={
          <LayoutContent padding={0} isScrollable={false}>
            <div {...stylex.props(styles.canvasColumn)}>
              {offlineMsg && (
                <Banner
                  status="warning"
                  container="section"
                  title="Backend engine offline"
                  description={offlineMsg}
                  endContent={
                    <Button
                      variant="secondary"
                      size="sm"
                      label="Retry"
                      onClick={() => void fetchStatus()}
                    />
                  }
                />
              )}

              {status?.boot_state === 'error' && (
                <Banner
                  status="error"
                  container="section"
                  title="Engine initialization failed"
                  description={status.boot_error || 'Failed to initialize Metal/CoreML pipeline.'}
                />
              )}

              <div {...stylex.props(styles.stageArea)}>
                {isEngineBooting && (
                  <div {...stylex.props(styles.bootBackdrop)}>
                    <Card padding={5} elevation="high" width={380}>
                      <VStack gap={3}>
                        <HStack gap={2} vAlign="center">
                          <Spinner size="sm" />
                          <Heading level={3} weight="semibold">
                            Preparing Silicon-Face Engine
                          </Heading>
                        </HStack>
                        <ProgressBar
                          label={status?.boot_stage || 'Starting local Apple Silicon Metal & CoreML runtime…'}
                          value={Math.max(8, Math.min(100, status?.boot_progress ?? 8))}
                          max={100}
                          hasValueLabel
                        />
                        <Text size="xsm" color="secondary">
                          First launch compiles CoreML neural graphs for your Apple Silicon chip.
                        </Text>
                      </VStack>
                    </Card>
                  </div>
                )}

                {mode === 'live' && (
                  <LiveStage
                    status={status}
                    connected={connected}
                    splitScreen={config.split_screen}
                    virtualCamEnabled={virtualCamEnabled}
                    isBusy={isLiveBusy}
                    isSwitchingModel={isSwitchingModel}
                    selectedCamera={selectedCamera}
                    onSelectCamera={(idx) => void handleSelectCamera(idx)}
                    onToggleLive={() => void handleToggleLive()}
                    onToggleVirtualCam={() => void handleToggleVirtualCam()}
                    onToggleSplit={handleToggleSplit}
                    onSnapshotNotify={notify}
                  />
                )}

                {mode === 'capture' && <CaptureStage controller={captureCtrl} />}

                {mode === 'photo' && (
                  <PhotoStage
                    sampleTargets={samples.targets}
                    configRevision={configRevision}
                    sourceRevision={sourceRevision}
                    hasSource={sourceViews.length > 0}
                    connected={connected}
                    showCompare={photoCompare}
                    onToggleCompare={() => setPhotoCompare((c) => !c)}
                    onTimings={setPhotoTimings}
                    onNotify={notify}
                  />
                )}

                {mode === 'video' && (
                  <VideoStage
                    sampleVideo={samples.video}
                    connected={connected}
                    hasSource={sourceViews.length > 0}
                    onNotify={notify}
                  />
                )}

                {mode === 'pose-bank' && (
                  <PoseBankStage
                    sourceViews={sourceViews}
                    thumbVersion={thumbVersion}
                    isUploading={isUploadingSource}
                    connected={connected}
                    onUploadAngles={(files, append) =>
                      void handleUploadSourceFiles(files, append)
                    }
                    onDeleteView={(idx) => void handleDeleteSourceView(idx)}
                  />
                )}

                {mode === 'kyc' && (
                  <KycStage
                    status={status}
                    connected={connected}
                    hasSource={sourceViews.length > 0}
                    thumbVersion={thumbVersion}
                    isLiveBusy={isLiveBusy}
                    onToggleLive={() => void handleToggleLive()}
                    onNotify={notify}
                  />
                )}
              </div>
            </div>
          </LayoutContent>
        }
        end={
          !hasRightPanel ? undefined : (
            <>
              <ResizeHandle
                resizable={inspectorResizable}
                isReversed
                hasDivider
                label={`Resize ${rightPanelLabel}`}
              />
              <LayoutPanel
                resizable={inspectorResizable}
                padding={0}
                isScrollable={false}
                label={rightPanelLabel}
                role="complementary"
              >
                {mode === 'capture' ? (
                  <CaptureSidePanel controller={captureCtrl} />
                ) : (
                  <InspectorPanel
                    config={config}
                    status={status}
                    activeTimings={activeTimings}
                    onPatchConfig={(p) => {
                      const isToggle =
                        'use_laplacian' in p ||
                        'use_semantic_mask' in p ||
                        'protect_glasses' in p ||
                        'protect_mouth' in p ||
                        'use_one_euro' in p ||
                        'split_screen' in p;
                      handlePatchConfig(p, isToggle);
                    }}
                    onApplyPreset={handleApplyPreset}
                  />
                )}
              </LayoutPanel>
            </>
          )
        }
      />
    </Section>
  );
}

export function App() {
  const [colorMode, setColorMode] = useState<'light' | 'dark'>(readInitialColorMode);

  const toggleColorMode = useCallback(() => {
    setColorMode((m) => (m === 'dark' ? 'light' : 'dark'));
  }, []);

  return (
    <Theme theme={themes[defaultThemeSlug]} mode={colorMode}>
      <LayerProvider>
        <StudioWorkspace colorMode={colorMode} onToggleColorMode={toggleColorMode} />
      </LayerProvider>
    </Theme>
  );
}

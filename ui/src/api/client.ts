import type {
  CaptureSessionManifest,
  CaptureState,
  EngineStatus,
  ImageSwapResult,
  KycEvalResponse,
  KycSessionResponse,
  KycTelemetryResponse,
  PipelineConfig,
  SamplesResponse,
  SourceView,
  StageTimings,
  VideoSwapResult,
} from '../types/api';

class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function parseErrorMessage(res: Response): Promise<string> {
  try {
    const text = await res.text();
    if (!text) return `Request failed (${res.status})`;
    try {
      const json = JSON.parse(text) as { error?: string; message?: string };
      return json.error || json.message || text;
    } catch {
      return text.slice(0, 200);
    }
  } catch {
    return `Request failed (${res.status})`;
  }
}

async function fetchJson<T>(input: string, init?: RequestInit): Promise<T> {
  const res = await fetch(input, init);
  if (!res.ok) {
    throw new ApiError(await parseErrorMessage(res), res.status);
  }
  return (await res.json()) as T;
}

function parseTimingHeaders(headers: Headers): StageTimings | null {
  const readNum = (name: string): number | null => {
    const raw = headers.get(name);
    if (raw === null) return null;
    const n = Number.parseFloat(raw);
    return Number.isFinite(n) ? n : null;
  };
  const total = readNum('X-SF-Total-Ms');
  if (total === null) return null;
  return {
    det_ms: readNum('X-SF-Det-Ms') ?? 0,
    warp_ms: readNum('X-SF-Warp-Ms') ?? 0,
    infer_ms: readNum('X-SF-Infer-Ms') ?? 0,
    mask_lab_ms: readNum('X-SF-Mask-Ms') ?? 0,
    metal_blend_ms: readNum('X-SF-Metal-Ms') ?? 0,
    total_ms: total,
  };
}

export const api = {
  getStatus(signal?: AbortSignal): Promise<EngineStatus> {
    return fetchJson<EngineStatus>('/api/status', { signal });
  },

  getConfig(): Promise<PipelineConfig> {
    return fetchJson<PipelineConfig>('/api/config');
  },

  patchConfig(patch: Partial<PipelineConfig>): Promise<PipelineConfig> {
    return fetchJson<PipelineConfig>('/api/config', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
  },

  getSamples(signal?: AbortSignal): Promise<SamplesResponse> {
    return fetchJson<SamplesResponse>('/api/samples', { signal });
  },

  async uploadSource(file: File, append: boolean): Promise<{ source_views: SourceView[] }> {
    const params = new URLSearchParams({
      name: file.name || 'face.jpg',
      append: append ? '1' : '0',
    });
    const buffer = await file.arrayBuffer();
    return fetchJson<{ source_views: SourceView[] }>(`/api/source?${params.toString()}`, {
      method: 'POST',
      headers: {
        'Content-Type': file.type || 'application/octet-stream',
      },
      body: buffer,
    });
  },

  loadSampleSource(
    id: string,
  ): Promise<{ source_views: SourceView[]; swapper_model?: string; model?: string }> {
    const params = new URLSearchParams({ id });
    return fetchJson<{ source_views: SourceView[]; swapper_model?: string; model?: string }>(
      `/api/source/sample?${params.toString()}`,
      {
        method: 'POST',
      },
    );
  },

  deleteSourceView(idx: number): Promise<{ source_views: SourceView[] }> {
    return fetchJson<{ source_views: SourceView[] }>(`/api/source/${idx}`, {
      method: 'DELETE',
    });
  },

  sourceThumbUrl(idx: number, cacheBust?: number): string {
    return cacheBust ? `/api/source/${idx}/thumb?v=${cacheBust}` : `/api/source/${idx}/thumb`;
  },

  async swapImageFile(file: File | Blob, signal?: AbortSignal): Promise<ImageSwapResult> {
    const buffer = await file.arrayBuffer();
    const res = await fetch('/api/swap/image', {
      method: 'POST',
      headers: {
        'Content-Type': file.type || 'application/octet-stream',
      },
      body: buffer,
      signal,
    });
    if (!res.ok) {
      throw new ApiError(await parseErrorMessage(res), res.status);
    }
    const blob = await res.blob();
    return {
      blobUrl: URL.createObjectURL(blob),
      timings: parseTimingHeaders(res.headers),
    };
  },

  async swapSampleImage(id: string, signal?: AbortSignal): Promise<ImageSwapResult> {
    const params = new URLSearchParams({ id });
    const res = await fetch(`/api/swap/image/sample?${params.toString()}`, {
      method: 'POST',
      signal,
    });
    if (!res.ok) {
      throw new ApiError(await parseErrorMessage(res), res.status);
    }
    const blob = await res.blob();
    return {
      blobUrl: URL.createObjectURL(blob),
      timings: parseTimingHeaders(res.headers),
    };
  },

  async swapVideoFile(file: File, signal?: AbortSignal): Promise<VideoSwapResult> {
    const buffer = await file.arrayBuffer();
    return fetchJson<VideoSwapResult>('/api/swap/video', {
      method: 'POST',
      headers: {
        'Content-Type': file.type || 'video/mp4',
      },
      body: buffer,
      signal,
    });
  },

  swapSampleVideo(signal?: AbortSignal): Promise<VideoSwapResult> {
    return fetchJson<VideoSwapResult>('/api/swap/video?sample=1', {
      method: 'POST',
      signal,
    });
  },

  startLive(
    cameraIdx: number,
    width = 1280,
    height = 720,
    virtualCam?: boolean,
  ): Promise<{ ok: boolean; virtual_cam_active?: boolean }> {
    return fetchJson<{ ok: boolean; virtual_cam_active?: boolean }>('/api/live/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        camera_idx: cameraIdx,
        width,
        height,
        ...(virtualCam !== undefined ? { virtual_cam: virtualCam } : {}),
      }),
    });
  },

  setVirtualCam(
    enabled: boolean,
  ): Promise<{ ok: boolean; enabled: boolean; virtual_cam_available: boolean }> {
    return fetchJson<{ ok: boolean; enabled: boolean; virtual_cam_available: boolean }>(
      '/api/live/virtual-cam',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled }),
      },
    );
  },

  stopLive(): Promise<{ ok: boolean }> {
    return fetchJson<{ ok: boolean }>('/api/live/stop', {
      method: 'POST',
    });
  },

  async closeLiveStream(): Promise<void> {
    await fetch('/api/live/stream/close', { method: 'POST' }).catch(() => {});
  },

  selectSwapperModel(
    id: string,
  ): Promise<{ swapper_model: string; model: string; load_ms: number }> {
    return fetchJson<{ swapper_model: string; model: string; load_ms: number }>(
      '/api/swapper/select',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id }),
      },
    );
  },

  selectEnhancerModel(
    id: string,
  ): Promise<{ enhancer_model: string; name: string; load_ms: number }> {
    return fetchJson<{ enhancer_model: string; name: string; load_ms: number }>(
      '/api/enhancer/select',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id }),
      },
    );
  },

  selectDfmModel(
    id: string | null,
  ): Promise<{ active_dfm_id: string | null; model: string; load_ms: number }> {
    return fetchJson<{ active_dfm_id: string | null; model: string; load_ms: number }>(
      '/api/dfm/select',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id }),
      },
    );
  },

  // ---- Guided Face Capture Studio APIs ----
  getCaptureState(signal?: AbortSignal): Promise<CaptureState> {
    return fetchJson<CaptureState>('/api/capture/state', { signal });
  },

  startCapturePreview(cameraIdx: number, width = 1280, height = 720): Promise<CaptureState> {
    return fetchJson<CaptureState>('/api/capture/preview/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ camera_idx: cameraIdx, width, height }),
    });
  },

  stopCapturePreview(): Promise<CaptureState> {
    return fetchJson<CaptureState>('/api/capture/preview/stop', {
      method: 'POST',
    });
  },

  startCaptureRecording(): Promise<CaptureState> {
    return fetchJson<CaptureState>('/api/capture/record/start', {
      method: 'POST',
    });
  },

  skipCaptureStep(): Promise<CaptureState> {
    return fetchJson<CaptureState>('/api/capture/record/skip', {
      method: 'POST',
    });
  },

  retakeCaptureStep(stepIdx?: number): Promise<CaptureState> {
    const qs = stepIdx !== undefined ? `?step=${stepIdx}` : '';
    return fetchJson<CaptureState>(`/api/capture/record/retake${qs}`, {
      method: 'POST',
    });
  },

  stopCaptureRecording(): Promise<CaptureSessionManifest> {
    return fetchJson<CaptureSessionManifest>('/api/capture/record/stop', {
      method: 'POST',
    });
  },

  async importCaptureVideoFile(file: File, signal?: AbortSignal): Promise<CaptureSessionManifest> {
    const params = new URLSearchParams({ name: file.name || 'capture.mp4' });
    const buffer = await file.arrayBuffer();
    return fetchJson<CaptureSessionManifest>(`/api/capture/import-video?${params.toString()}`, {
      method: 'POST',
      headers: { 'Content-Type': file.type || 'video/mp4' },
      body: buffer,
      signal,
    });
  },

  importSampleCaptureVideo(signal?: AbortSignal): Promise<CaptureSessionManifest> {
    return fetchJson<CaptureSessionManifest>('/api/capture/import-video?sample=1', {
      method: 'POST',
      signal,
    });
  },

  listCaptureSessions(signal?: AbortSignal): Promise<{ sessions: CaptureSessionManifest[] }> {
    return fetchJson<{ sessions: CaptureSessionManifest[] }>('/api/capture/sessions', { signal });
  },

  getCaptureSession(sessionId: string, signal?: AbortSignal): Promise<CaptureSessionManifest> {
    return fetchJson<CaptureSessionManifest>(`/api/capture/sessions/${encodeURIComponent(sessionId)}`, {
      signal,
    });
  },

  deleteCaptureSession(sessionId: string): Promise<{ ok: boolean }> {
    return fetchJson<{ ok: boolean }>(`/api/capture/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'DELETE',
    });
  },

  loadCaptureToPoseBank(
    sessionId: string,
  ): Promise<{ loaded: number; source_views: SourceView[] }> {
    return fetchJson<{ loaded: number; source_views: SourceView[] }>(
      `/api/capture/sessions/${encodeURIComponent(sessionId)}/load-posebank`,
      { method: 'POST' },
    );
  },

  captureVideoUrl(sessionId: string): string {
    return `/api/capture/sessions/${encodeURIComponent(sessionId)}/video`;
  },

  captureFrameUrl(sessionId: string, filename: string): string {
    return `/api/capture/sessions/${encodeURIComponent(sessionId)}/frame/${encodeURIComponent(filename)}`;
  },

  getKycTelemetry(signal?: AbortSignal): Promise<KycTelemetryResponse> {
    return fetchJson<KycTelemetryResponse>('/api/kyc/telemetry', { signal });
  },

  startKycSession(): Promise<KycSessionResponse> {
    return fetchJson<KycSessionResponse>('/api/kyc/session', { method: 'POST' });
  },

  captureKycFrame(
    sessionId: string,
    kind: 'center' | 'left' | 'right' | 'up' | 'down' | 'neutral' | 'flash',
  ): Promise<{ ok: boolean; count: number; timestamp_ms: number }> {
    const params = new URLSearchParams({ sid: sessionId, kind });
    return fetchJson<{ ok: boolean; count: number; timestamp_ms: number }>(
      `/api/kyc/capture?${params.toString()}`,
      { method: 'POST' },
    );
  },

  evaluateKycSession(
    sessionId: string,
    mode: 'full' | 'quick',
    clientSignals?: Record<string, unknown>,
  ): Promise<KycEvalResponse> {
    return fetchJson<KycEvalResponse>('/api/kyc/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: sessionId,
        mode,
        client_signals: clientSignals ?? {},
      }),
    });
  },

  runQuickKyc(): Promise<KycEvalResponse> {
    return fetchJson<KycEvalResponse>('/api/kyc/quick', { method: 'POST' });
  },

  async verifyKycPhoto(file: File): Promise<KycEvalResponse> {
    const buffer = await file.arrayBuffer();
    return fetchJson<KycEvalResponse>('/api/kyc/photo', {
      method: 'POST',
      headers: { 'Content-Type': file.type || 'application/octet-stream' },
      body: buffer,
    });
  },
};

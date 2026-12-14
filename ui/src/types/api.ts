export type StudioMode = 'live' | 'capture' | 'photo' | 'video' | 'pose-bank' | 'kyc';

export type PresetKey = 'natural' | 'high-fidelity' | 'ultra-fast';

export interface PipelineConfig {
  swapper_model?: string;
  enhancer_model?: string;
  enhancer_blend?: number;
  id_weight: number;
  color_strength: number;
  skin_tone_preserve?: number;
  face_shape_strength?: number;
  sharpen_strength: number;
  pore_transfer: number;
  mask_low?: number;
  mask_high?: number;
  mask_blur_sigma?: number;
  use_laplacian: boolean;
  use_semantic_mask: boolean;
  protect_glasses: boolean;
  protect_mouth: boolean;
  use_one_euro: boolean;
  split_screen: boolean;
}

export interface StageTimings {
  det_ms: number;
  warp_ms: number;
  infer_ms: number;
  mask_lab_ms: number;
  metal_blend_ms: number;
  total_ms: number;
}

export interface SourceView {
  idx: number;
  name: string;
  yaw: number;
  pitch: number;
}

export interface SwapperModelInfo {
  id: string;
  name: string;
  badge: string;
  description: string;
  size_mb: number;
}

export interface EnhancerModelInfo {
  id: string;
  name: string;
  badge: string;
  description: string;
  crop_size: number;
  size_mb: number;
}

export interface DfmModelInfo {
  id: string;
  name: string;
  mode: 'wholeface' | 'fullhead';
  size_mb: number;
  path: string;
}

export interface EngineStatus {
  boot_state?: 'loading' | 'ready' | 'error';
  boot_stage?: string;
  boot_progress?: number;
  boot_error?: string | null;
  device: string;
  model: string;
  has_bisenet: boolean;
  coreml_load_ms?: number;
  cameras: string[];
  active_camera: number | null;
  live_running: boolean;
  fps: number;
  virtual_cam_available?: boolean;
  virtual_cam_active?: boolean;
  last_timings: StageTimings | null;
  source_views: SourceView[];
  swapper_models?: SwapperModelInfo[];
  enhancer_models?: EnhancerModelInfo[];
  dfm_models?: DfmModelInfo[];
  active_dfm_id?: string | null;
  config: PipelineConfig;
}

export interface SampleAsset {
  id: string;
  name: string;
  url: string;
}

export interface SamplesResponse {
  sources: SampleAsset[];
  targets: SampleAsset[];
  video: SampleAsset | null;
}

export interface VideoSwapResult {
  url: string;
  frames: number;
  fps: number;
  elapsed_s: number;
}

export interface ImageSwapResult {
  blobUrl: string;
  timings: StageTimings | null;
}

export type CaptureStepId =
  | 'center'
  | 'left'
  | 'right'
  | 'up'
  | 'down'
  | 'orbit'
  | 'expressions';

export interface CaptureStepProgress {
  id: CaptureStepId;
  index: number;
  title: string;
  instruction: string;
  captured: number;
  target: number;
  completed: boolean;
  skipped: boolean;
}

export interface CaptureFrameTelemetry {
  face_detected: boolean;
  yaw: number;
  yaw_deg: number;
  pitch: number;
  pitch_deg: number;
  roll_deg: number;
  bbox_norm: [number, number, number, number];
  face_scale: number;
  sharpness: number;
  brightness: number;
  distance_status: 'good' | 'too_far' | 'too_close' | 'no_face' | string;
  lighting_status: 'good' | 'too_dark' | 'too_bright' | 'no_face' | string;
  centered: boolean;
  sharp_ok: boolean;
  quality_ok: boolean;
  hint: string;
}

export interface CuratedFrameMeta {
  filename: string;
  step_id: CaptureStepId;
  yaw: number;
  pitch: number;
  roll_deg: number;
  sharpness: number;
  brightness: number;
  bbox_norm: [number, number, number, number];
  timestamp_s: number;
}

export interface CaptureSessionManifest {
  session_id: string;
  label: string;
  created_at_unix: number;
  source_kind: 'webcam' | 'imported_video' | string;
  width: number;
  height: number;
  fps: number;
  duration_s: number;
  total_frames: number;
  coverage_score: number;
  center_hits: number;
  sectors: number[];
  avg_sharpness: number;
  avg_brightness: number;
  face_detection_rate: number;
  has_video: boolean;
  bundle_dir: string;
  steps: CaptureStepProgress[];
  curated_frames: CuratedFrameMeta[];
}

export interface CaptureState {
  preview_running: boolean;
  recording: boolean;
  active_camera: number | null;
  preview_fps: number;
  current_step_idx: number;
  all_steps_done: boolean;
  elapsed_s: number;
  recorded_frames: number;
  curated_count: number;
  coverage_score: number;
  center_hits: number;
  sectors: number[];
  steps: CaptureStepProgress[];
  telemetry: CaptureFrameTelemetry;
  last_completed_session_id: string | null;
  active_session_id: string | null;
}

export const DEFAULT_CONFIG: PipelineConfig = {
  swapper_model: 'hyperswap_1c_256_coreml.onnx',
  enhancer_model: 'gfpgan_1.4.onnx',
  enhancer_blend: 0.55,
  id_weight: 0.78,
  color_strength: 0.9,
  skin_tone_preserve: 0.9,
  face_shape_strength: 0.68,
  sharpen_strength: 0.45,
  pore_transfer: 0.18,
  use_laplacian: true,
  use_semantic_mask: true,
  protect_glasses: true,
  protect_mouth: true,
  use_one_euro: true,
  split_screen: false,
};

export const PRESET_CONFIGS: Record<PresetKey, Partial<PipelineConfig>> = {
  natural: {
    id_weight: 0.65,
    color_strength: 0.85,
    skin_tone_preserve: 0.88,
    face_shape_strength: 0.55,
    sharpen_strength: 0.35,
    pore_transfer: 0.14,
    use_laplacian: true,
    use_semantic_mask: true,
    protect_glasses: true,
    protect_mouth: true,
    use_one_euro: true,
  },
  'high-fidelity': {
    id_weight: 0.78,
    color_strength: 0.9,
    skin_tone_preserve: 0.9,
    face_shape_strength: 0.68,
    sharpen_strength: 0.45,
    pore_transfer: 0.18,
    use_laplacian: true,
    use_semantic_mask: true,
    protect_glasses: true,
    protect_mouth: true,
    use_one_euro: true,
  },
  'ultra-fast': {
    id_weight: 0.65,
    color_strength: 0.5,
    skin_tone_preserve: 0.8,
    face_shape_strength: 0.0,
    sharpen_strength: 0.15,
    pore_transfer: 0.0,
    use_laplacian: false,
    use_semantic_mask: false,
    protect_glasses: false,
    protect_mouth: false,
    use_one_euro: true,
  },
};

export function matchPreset(config: PipelineConfig): PresetKey | null {
  const keys: PresetKey[] = ['natural', 'high-fidelity', 'ultra-fast'];
  for (const key of keys) {
    const preset = PRESET_CONFIGS[key];
    const matches = (Object.keys(preset) as (keyof PipelineConfig)[]).every((field) => {
      const a = config[field];
      const b = preset[field];
      if (typeof a === 'number' && typeof b === 'number') {
        return Math.abs(a - b) < 0.015;
      }
      return a === b;
    });
    if (matches) return key;
  }
  return null;
}

export interface KycSessionResponse {
  session_id: string;
  color_sequence: [number, number, number][];
}

export interface KycGateResult {
  id: string;
  title: string;
  score: number;
  max: number;
  status: 'PASS' | 'REVIEW' | 'FAIL' | 'SKIPPED';
  summary: string;
  detail: string;
}

export interface KycMetrics {
  arcface: number;
  adaface: number;
  pad_live_pct: number;
  df_real_pct?: number;
  pred_age: number;
  ref_age: number;
  age_gap: number;
  gender_match: boolean;
  iris_neg_b: number;
  ref_iris_neg_b: number;
  lid_db: number;
  skin_b: number;
  ref_skin_b: number;
  contour33_err: number;
  boundary_dlab: number;
  ref_eyeglass_pct: number;
  selfie_eyeglass_pct: number;
}

export interface LivePoseTelemetry {
  face_detected: boolean;
  yaw: number;
  pitch: number;
  yaw_deg: number;
  pitch_deg: number;
  cx: number;
  cy: number;
  face_scale: number;
}

export interface KycTelemetryResponse {
  live_running: boolean;
  pose: LivePoseTelemetry;
}

export interface KycPoseScore {
  detected: boolean;
  arcface: number;
  adaface: number;
  df_real_pct?: number;
  yaw_deg: number;
  pitch_deg?: number;
}

export interface KycEvalResponse {
  ok: boolean;
  error?: string;
  mode?: 'full' | 'quick' | 'photo';
  decision?: 'PASS' | 'REVIEW' | 'FAIL';
  verdict_label?: string;
  score?: number;
  elapsed_ms?: number;
  frames_evaluated?: number;
  flags?: string[];
  gates?: KycGateResult[];
  pose_scores?: Record<string, KycPoseScore>;
  pose_preview_urls?: Record<string, string>;
  head_turn_span_deg?: number;
  saved_dataset_dir?: string;
  metrics?: KycMetrics;
  preview_url?: string;
}

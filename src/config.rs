use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineConfig {
    pub models_dir: PathBuf,
    pub insightface_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub ort_dylib_path: Option<PathBuf>,

    pub swapper_model: String,
    /// Optional real-time CoreML Face Enhancer ("none", "gpen_bfr_256_coreml.onnx", "gfpgan_1.4.onnx")
    pub enhancer_model: String,
    /// Blend strength between enhanced face and raw HyperSwap output (0.0..1.0)
    pub enhancer_blend: f32,
    pub det_size: u32,
    pub det_thresh: f32,
    pub nms_thresh: f32,

    /// Source identity push weight (FaceFusion convention: 0.5 = neutral, 0.7..0.85 = stronger ID)
    pub id_weight: f32,
    /// CIE Lab skin-only color transfer strength (0.0..1.0)
    pub color_strength: f32,
    /// Preserve source skin complexion chroma (0.0 = match target skin color, 0.7 = keep rosy European skin + harmonize neck!)
    pub skin_tone_preserve: f32,
    /// Automatic 2d106det craniofacial face-shape reshaping strength (0.0..1.0)
    pub face_shape_strength: f32,
    /// Edge-aware unsharp clarity strength (0.0..1.0)
    pub sharpen_strength: f32,
    /// Target high-frequency luminance micro-pore transfer (0.0..0.5)
    pub pore_transfer: f32,
    /// 4-level Metal Laplacian multi-band blending (vs feathered alpha)
    pub use_laplacian: bool,
    /// Use BiSeNet-R18 semantic parsing for skin-only Lab stats, eye/glasses/mouth protection
    pub use_semantic_mask: bool,
    /// Protect target inner mouth / teeth (BiSeNet class 11)
    pub protect_mouth: bool,
    /// Protect target glasses (BiSeNet class 6)
    pub protect_glasses: bool,
    /// Enable Dual One-Euro filter for video / live landmark stabilization
    pub use_one_euro: bool,
    /// HyperSwap built-in mask low/high threshold remap to eliminate outer halo
    pub mask_low: f32,
    pub mask_high: f32,
    /// Gaussian blur sigma applied to the swap mask (in 256px crop coords)
    pub mask_blur_sigma: f32,
    /// Left/right split-screen before/after mode
    pub split_screen: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
        let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()));

        // Resolve models dir: .app/Contents/Resources/models -> ~/.silicon-face/models -> project/models
        let models_dir = exe_dir
            .as_ref()
            .map(|d| d.join("../Resources/models"))
            .filter(|p| p.exists())
            .or_else(|| {
                let p = PathBuf::from(&home).join(".silicon-face/models");
                p.exists().then_some(p)
            })
            .unwrap_or_else(|| project_root.join("models"));

        let cache_dir = if project_root.join(".coreml_cache").exists() {
            project_root.join(".coreml_cache")
        } else {
            PathBuf::from(&home).join(".cache/silicon-face/coreml")
        };

        let default_swapper = if models_dir.join("hyperswap_1c_custom_ft_coreml.onnx").exists() {
            "hyperswap_1c_custom_ft_coreml.onnx".into()
        } else if models_dir.join("hyperswap_1c_blueeye_ft_coreml.onnx").exists() {
            "hyperswap_1c_blueeye_ft_coreml.onnx".into()
        } else {
            "hyperswap_1c_256_coreml.onnx".into()
        };
        let default_enhancer = if models_dir.join("gfpgan_1.4.onnx").exists() {
            "gfpgan_1.4.onnx".into()
        } else {
            "none".into()
        };

        // Startup defaults synced with StudioPreset::High + GFPGAN 1.4 (512px)
        Self {
            models_dir,
            insightface_dir: PathBuf::from(&home).join(".insightface/models/buffalo_l"),
            cache_dir,
            ort_dylib_path: None,
            swapper_model: default_swapper,
            enhancer_model: default_enhancer,
            enhancer_blend: 0.55,
            det_size: 640,
            det_thresh: 0.5,
            nms_thresh: 0.4,
            id_weight: 0.78,
            color_strength: 0.90,
            skin_tone_preserve: 0.90,
            face_shape_strength: 0.68,
            sharpen_strength: 0.45,
            pore_transfer: 0.18,
            use_laplacian: true,
            use_semantic_mask: true,
            protect_mouth: true,
            protect_glasses: true,
            use_one_euro: true,
            mask_low: 0.28,
            mask_high: 0.72,
            mask_blur_sigma: 4.0,
            split_screen: false,
        }
    }
}

impl PipelineConfig {
    pub fn resolve_ui_dist_dir() -> PathBuf {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let bundled = dir.join("../Resources/ui");
                if bundled.join("index.html").exists() {
                    return bundled;
                }
            }
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("ui/dist")
    }

    pub fn resolve_ort_dylib(&self) -> Result<PathBuf> {
        if let Some(p) = &self.ort_dylib_path {
            if p.exists() {
                return Ok(p.clone());
            }
        }
        if let Ok(env_p) = std::env::var("ORT_DYLIB_PATH") {
            let p = PathBuf::from(env_p);
            if p.exists() {
                return Ok(p);
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let bundled = dir.join("../Frameworks/libonnxruntime.dylib");
                if bundled.exists() {
                    return Ok(bundled);
                }
            }
        }
        let candidates = [
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../repo/venv/lib/python3.14/site-packages/onnxruntime/capi/libonnxruntime.1.28.0.dylib"),
            PathBuf::from("/opt/homebrew/lib/libonnxruntime.dylib"),
            PathBuf::from("/usr/local/lib/libonnxruntime.dylib"),
        ];
        for c in &candidates {
            if c.exists() {
                return Ok(c.clone());
            }
        }
        // Fallback: glob inside sibling venv capi
        let capi_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../repo/venv/lib/python3.14/site-packages/onnxruntime/capi");
        if let Ok(entries) = std::fs::read_dir(&capi_dir) {
            for e in entries.flatten() {
                let name = e.file_name();
                let s = name.to_string_lossy();
                if s.starts_with("libonnxruntime.") && s.ends_with(".dylib") {
                    return Ok(e.path());
                }
            }
        }
        anyhow::bail!(
            "Could not locate libonnxruntime.dylib. Set ORT_DYLIB_PATH or pass --ort-dylib."
        )
    }

    pub fn det_model_path(&self) -> PathBuf {
        let opt = self
            .insightface_dir
            .join(format!("det_10g_coreml_1x3x{}x{}.onnx", self.det_size, self.det_size));
        if opt.exists() {
            opt
        } else {
            self.insightface_dir.join("det_10g.onnx")
        }
    }

    pub fn rec_model_path(&self) -> PathBuf {
        self.insightface_dir.join("w600k_r50.onnx")
    }

    pub fn swapper_model_path(&self) -> PathBuf {
        self.models_dir.join(&self.swapper_model)
    }

    pub fn bisenet_model_path(&self) -> PathBuf {
        self.models_dir.join("bisenet_resnet_18.onnx")
    }

    pub fn lmk106_model_path(&self) -> Option<PathBuf> {
        let local = self.models_dir.join("2d106det.onnx");
        if local.exists() {
            return Some(local);
        }
        let ins = self.insightface_dir.join("2d106det.onnx");
        if ins.exists() {
            return Some(ins);
        }
        None
    }
    /// Map built-in persona samples to their fine-tuned CoreML swapper checkpoint if installed.
    pub fn preferred_swapper_for_sample(&self, sample_id: &str) -> Option<&'static str> {
        let candidate = match sample_id {
            "src_custom" => "hyperswap_1c_custom_ft_coreml.onnx",
            "src_user" => "hyperswap_1c_blueeye_ft_coreml.onnx",
            "src_target3" => "hyperswap_1c_target3_ft_coreml.onnx",
            _ => return None,
        };
        if self.models_dir.join(candidate).exists() {
            return Some(candidate);
        }
        let project_models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
        if project_models.join(candidate).exists() {
            return Some(candidate);
        }
        None
    }
}

/// Content-addressed CoreML cache directory keyed by file size + full-file streaming SHA-256
/// + EP options tag. Hashing the entire ONNX file (not just head/tail) guarantees surgical
/// mid-file weight fine-tunes always invalidate stale CoreML compiled graphs.
pub fn content_addressed_cache_dir(
    cache_root: &Path,
    model_path: &Path,
    tag: &str,
) -> Result<PathBuf> {
    let mut f = File::open(model_path)
        .with_context(|| format!("Failed to open model for cache key: {}", model_path.display()))?;
    let len = f.metadata()?.len();
    let mut hasher = Sha256::new();
    hasher.update(len.to_le_bytes());
    hasher.update(tag.as_bytes());
    let mut buf = vec![0_u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let short_hex: String = digest[..6].iter().map(|b| format!("{b:02x}")).collect();
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let dir = cache_root.join(format!("{stem}_{tag}_{short_hex}"));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn content_addressed_cache_key_detects_mid_file_weight_edit() {
        let base = std::env::temp_dir().join(format!(
            "sf_cache_hash_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let model = base.join("dummy_swapper.onnx");
        // 4.5 MiB file — offset 2.5 MiB sits strictly between old 2 MiB head & 1 MiB tail slices
        let mut data = vec![0x42_u8; 4 * 1024 * 1024 + 512 * 1024];
        {
            let mut f = File::create(&model).unwrap();
            f.write_all(&data).unwrap();
        }
        let cache_root = base.join("cache");
        let dir_v1 = content_addressed_cache_dir(&cache_root, &model, "gpu_fp16").unwrap();

        // Flip a single weight byte in the middle (reproduces in-place surgical fine-tuning)
        data[2 * 1024 * 1024 + 512 * 1024] ^= 0xFF;
        {
            let mut f = File::create(&model).unwrap();
            f.write_all(&data).unwrap();
        }
        let dir_v2 = content_addressed_cache_dir(&cache_root, &model, "gpu_fp16").unwrap();

        let _ = std::fs::remove_dir_all(&base);
        assert_ne!(
            dir_v1, dir_v2,
            "Mid-file weight edit must produce a distinct CoreML cache directory"
        );
    }

    #[test]
    fn preferred_swapper_maps_known_personas_when_present() {
        let base = std::env::temp_dir().join(format!(
            "sf_persona_map_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        File::create(base.join("hyperswap_1c_custom_ft_coreml.onnx")).unwrap();
        File::create(base.join("hyperswap_1c_blueeye_ft_coreml.onnx")).unwrap();
        File::create(base.join("hyperswap_1c_target3_ft_coreml.onnx")).unwrap();

        let mut cfg = PipelineConfig::default();
        cfg.models_dir = base.clone();
        assert_eq!(
            cfg.preferred_swapper_for_sample("src_custom"),
            Some("hyperswap_1c_custom_ft_coreml.onnx")
        );
        assert_eq!(
            cfg.preferred_swapper_for_sample("src_user"),
            Some("hyperswap_1c_blueeye_ft_coreml.onnx")
        );
        assert_eq!(
            cfg.preferred_swapper_for_sample("src_target3"),
            Some("hyperswap_1c_target3_ft_coreml.onnx")
        );
        assert_eq!(cfg.preferred_swapper_for_sample("src_synth"), None);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn default_config_starts_with_high_preset_and_gfpgan_when_present() {
        let cfg = PipelineConfig::default();
        assert!((cfg.id_weight - 0.78).abs() < 1e-6);
        assert!((cfg.face_shape_strength - 0.68).abs() < 1e-6);
        assert!((cfg.color_strength - 0.90).abs() < 1e-6);
        assert!((cfg.skin_tone_preserve - 0.90).abs() < 1e-6);
        assert!((cfg.sharpen_strength - 0.45).abs() < 1e-6);
        assert!((cfg.pore_transfer - 0.18).abs() < 1e-6);
        assert!((cfg.mask_low - 0.28).abs() < 1e-6);
        assert!((cfg.mask_blur_sigma - 4.0).abs() < 1e-6);
        if cfg.models_dir.join("gfpgan_1.4.onnx").exists() {
            assert_eq!(cfg.enhancer_model, "gfpgan_1.4.onnx");
        } else {
            assert_eq!(cfg.enhancer_model, "none");
        }
    }
}

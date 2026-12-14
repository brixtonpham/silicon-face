mod align;
mod capture;
mod color_blend;
mod config;
mod gui;
mod head_swap;
mod live_portrait;
mod metal;
mod one_euro;
mod ort_engine;
mod pipeline;
mod pose_bank;
mod server;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use config::PipelineConfig;
use pipeline::FaceSwapPipeline;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "silicon-face",
    version,
    about = "Apple Silicon native real-time face swap engine (Rust + Metal + CoreML)"
)]
struct Cli {
    #[command(flatten)]
    opts: CommonOpts,

    #[command(subcommand)]
    cmd: Option<Command>,
}

#[derive(Args, Clone)]
struct CommonOpts {
    #[arg(long)]
    swapper: Option<String>,
    #[arg(long)]
    enhancer: Option<String>,
    #[arg(long, default_value_t = 0.55)]
    enhancer_blend: f32,
    #[arg(long, default_value_t = 0.78)]
    id_weight: f32,
    #[arg(long, default_value_t = 0.90)]
    color_strength: f32,
    #[arg(long, default_value_t = 0.90)]
    skin_tone_preserve: f32,
    #[arg(long, default_value_t = 0.68)]
    face_shape_strength: f32,
    #[arg(long, default_value_t = 0.45)]
    sharpen: f32,
    #[arg(long, default_value_t = 0.18)]
    pore_transfer: f32,
    #[arg(long, default_value_t = 0.28)]
    mask_low: f32,
    #[arg(long, default_value_t = 0.72)]
    mask_high: f32,
    #[arg(long, default_value_t = 4.0)]
    mask_blur: f32,
    #[arg(long)]
    no_laplacian: bool,
    #[arg(long)]
    no_semantic: bool,
    #[arg(long)]
    no_one_euro: bool,
    #[arg(long)]
    split_screen: bool,
    #[arg(long, default_value_t = 640)]
    det_size: u32,
    #[arg(long)]
    ort_dylib: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Command {
    /// Swap source face onto a single target image
    Image {
        #[arg(short, long)]
        source: PathBuf,
        #[arg(short, long)]
        target: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Swap source face onto a video via zero-temp-file ffmpeg VideoToolbox pipe
    Video {
        #[arg(short, long)]
        source: PathBuf,
        #[arg(short, long)]
        target: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Profile per-stage Apple Silicon latency (Metal + CoreML GPU/ANE)
    Bench {
        #[arg(short, long)]
        source: PathBuf,
        #[arg(short, long)]
        target: PathBuf,
        #[arg(short, long, default_value_t = 30)]
        iters: usize,
    },
    /// Launch native macOS AVFoundation webcam + Metal live preview
    Live {
        #[arg(short, long)]
        source: PathBuf,
        #[arg(long, default_value_t = 0)]
        camera: i32,
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
        /// Output swapped frames to OBS Virtual Camera (CoreMediaIO sink)
        #[arg(long)]
        virtual_cam: bool,
    },
    /// Launch native macOS desktop app (100% Rust + Apple Metal GPUI Studio, zero WebKit/Electron)
    App {
        #[arg(short, long, default_value_t = 0)]
        port: u16,
        #[arg(short, long)]
        source: Option<PathBuf>,
    },
    /// Launch embedded HTTP + MJPEG Studio Server serving the Astryx web UI
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(short, long, default_value_t = 7860)]
        port: u16,
        #[arg(short, long)]
        source: Option<PathBuf>,
    },
    /// Full-Head 100% Portrait Reenactment (Apple Silicon CoreML ANE || GPU + Metal + Rust NEON)
    Reenact {
        #[arg(short, long)]
        source: PathBuf,
        #[arg(short, long)]
        driving: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Engine tier: "turbo" (28M, 35 FPS ANE||GPU) or "studio" (101M lossless, 8.5 FPS)
        #[arg(long, default_value = "turbo")]
        tier: String,
        /// Seamless inverse-affine paste-back onto full-res source portrait
        #[arg(long)]
        paste_back: bool,
        /// Composite 100% swapped full head directly onto driving photo's real background & body
        #[arg(long)]
        live_bg: bool,
        /// Optional PoseBank directory (left.jpg, right.jpg, up.jpg, down.jpg) for Multi-View 3D volume caching
        #[arg(long)]
        posebank_dir: Option<PathBuf>,
        /// Optional Clean Room Plate background image for pixel-exact background erasure
        #[arg(long)]
        room_plate: Option<PathBuf>,
        /// Room relighting strength for --live-bg (0.0..1.0)
        #[arg(long, default_value_t = 0.88)]
        relight: f32,
        /// Head scale factor for --live-bg (0.85..1.20)
        #[arg(long, default_value_t = 1.00)]
        head_scale: f32,
        /// Optional sustained streaming benchmark iterations (tests 3-stage ANE || GPU throughput)
        #[arg(long, default_value_t = 0)]
        bench_iters: usize,
    },
    /// List available macOS AVFoundation cameras
    Cameras,
}

fn build_config(o: &CommonOpts) -> PipelineConfig {
    let mut cfg = PipelineConfig::default();
    if let Some(swapper) = &o.swapper {
        cfg.swapper_model = swapper.clone();
    }
    if let Some(enhancer) = &o.enhancer {
        cfg.enhancer_model = enhancer.clone();
    }
    cfg.enhancer_blend = o.enhancer_blend;
    cfg.id_weight = o.id_weight;
    cfg.color_strength = o.color_strength;
    cfg.skin_tone_preserve = o.skin_tone_preserve;
    cfg.face_shape_strength = o.face_shape_strength;
    cfg.sharpen_strength = o.sharpen;
    cfg.pore_transfer = o.pore_transfer;
    cfg.mask_low = o.mask_low;
    cfg.mask_high = o.mask_high;
    cfg.mask_blur_sigma = o.mask_blur;
    cfg.use_laplacian = !o.no_laplacian;
    cfg.use_semantic_mask = !o.no_semantic;
    cfg.use_one_euro = !o.no_one_euro;
    cfg.split_screen = o.split_screen;
    cfg.det_size = o.det_size;
    cfg.ort_dylib_path = o.ort_dylib.clone();
    cfg
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cmd = cli.cmd.unwrap_or(Command::App {
        port: 0,
        source: None,
    });

    if let Command::Cameras = cmd {
        let cams = metal::list_cameras();
        if cams.is_empty() {
            println!("No macOS cameras found.");
        } else {
            for (i, name) in cams.iter().enumerate() {
                println!("[{i}] {name}");
            }
        }
        let vcam_status = if metal::is_virtual_camera_available() {
            "available"
        } else {
            "not installed (install OBS & enable Camera Extension)"
        };
        println!("Virtual Camera Sink (OBS CMIO): {vcam_status}");
        return Ok(());
    }

    let cfg = build_config(&cli.opts);

    if let Command::App { port: _, source } = cmd {
        // Launch 100% native Rust + Apple Metal GPUI Studio (zero WKWebView, zero Electron)
        // while booting Metal/CoreML asynchronously with live progress telemetry.
        return gui::run_gpui_app(cfg, source.as_deref());
    }

    let mut pipe = FaceSwapPipeline::new(cfg)?;

    match cmd {
        Command::Image { source, target, output } => {
            let t = pipe.swap_image(&source, &target, &output)?;
            println!(
                "[silicon-face] Saved {} | total={:.2}ms (det={:.1} warp={:.1} infer={:.1} mask={:.1} metal={:.1})",
                output.display(),
                t.total_ms,
                t.det_ms,
                t.warp_ms,
                t.infer_ms,
                t.mask_lab_ms,
                t.metal_blend_ms
            );
        }
        Command::Video { source, target, output } => {
            pipe.swap_video(&source, &target, &output)?;
        }
        Command::Bench { source, target, iters } => {
            pipe.benchmark(&source, &target, iters)?;
        }
        Command::Live { source, camera, width, height, virtual_cam } => {
            pipe.run_live(&source, camera, width, height, virtual_cam)?;
        }
        Command::Serve { host, port, source } => {
            server::run_server(pipe, &host, port, source.as_deref())?;
        }
        Command::Reenact {
            source,
            driving,
            output,
            tier,
            paste_back,
            live_bg,
            posebank_dir,
            room_plate,
            relight,
            head_scale,
            bench_iters,
        } => {
            use live_portrait::{
                LivePortraitEngine, ReenactFraming, ReenactSettings, ReenactTier, SourceViewInput,
                compute_lp_crop_matrices, discover_liveportrait_models_root,
            };
            let root = discover_liveportrait_models_root(&pipe.cfg.models_dir)
                .ok_or_else(|| anyhow::anyhow!("LivePortrait CoreML models missing under models/liveportrait/"))?;
            let mut lp = LivePortraitEngine::new(&root)?;
            println!(
                "[silicon-face reenact] Ready | turbo={} studio={} ane_dec_ok={} ane_psnr={:.1}dB custom_ft={} (psnr={:.1}dB) rust_stitch={}",
                lp.info.turbo_available,
                lp.info.studio_available,
                lp.info.ane_decoder_ok,
                lp.info.ane_decoder_psnr,
                lp.info.custom_ft_available,
                lp.info.custom_ft_ane_psnr,
                lp.has_rust_stitcher()
            );

            // Load primary portrait + optional Dreamina Multi-View PoseBank (left/right/up/down)
            let mut owned_views: Vec<(String, Vec<u8>, u32, u32, Option<align::DetectedFace>, Option<Vec<[f32; 2]>>)> = Vec::new();
            let src_im = image::open(&source)?.to_rgb8();
            let (sw, sh) = src_im.dimensions();
            let src_rgb = src_im.into_raw();
            let src_face = pipe.models.detect_primary_face(&src_rgb, sw, sh).ok().flatten();
            let src_lmk = src_face.as_ref().and_then(|f| {
                let tmpl = align::scale_template(&align::ARCFACE_128, 256);
                let m_256 = align::estimate_similarity_2d(&f.kps, &tmpl);
                let inv_m = align::invert_affine_2x3(&m_256);
                let mut nchw = vec![0.0f32; 3 * 256 * 256];
                let mut hwc = vec![0.0f32; 3 * 256 * 256];
                pipe.metal.warp_align_nchw(&src_rgb, sw, sh, &inv_m, 256, [0.0; 3], [1.0; 3], &mut nchw, Some(&mut hwc)).ok()?;
                let pts_c = pipe.models.extract_landmarks_106(&hwc).ok().flatten()?;
                Some(pts_c.iter().map(|&[u, v]| [inv_m[0] * u + inv_m[1] * v + inv_m[2], inv_m[3] * u + inv_m[4] * v + inv_m[5]]).collect::<Vec<_>>())
            });
            owned_views.push(("center".into(), src_rgb, sw, sh, src_face, src_lmk));

            // Auto-discover sibling `<stem>_posebank/` when --posebank-dir is omitted
            let pb_dir = posebank_dir.or_else(|| {
                let stem = source.file_stem()?.to_str()?;
                let cand = source.parent()?.join(format!("{stem}_posebank"));
                cand.is_dir().then_some(cand)
            });
            if let Some(dir) = pb_dir {
                let mut seen = std::collections::HashSet::new();
                let mut cand_files: Vec<(String, PathBuf)> = Vec::new();
                for label in ["left", "right", "up", "down"] {
                    for ext in ["jpg", "png", "jpeg"] {
                        let p = dir.join(format!("{label}.{ext}"));
                        if p.exists() {
                            if let Some(fnm) = p.file_name().and_then(|s| s.to_str()) {
                                seen.insert(fnm.to_ascii_lowercase());
                            }
                            cand_files.push((label.into(), p));
                            break;
                        }
                    }
                }
                if let Ok(rd) = std::fs::read_dir(&dir) {
                    let mut extra: Vec<PathBuf> = rd
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            let Some(ext) = p.extension().and_then(|e| e.to_str()) else {
                                return false;
                            };
                            if !matches!(ext.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png") {
                                return false;
                            }
                            let fnm = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                            !seen.contains(&fnm)
                        })
                        .collect();
                    extra.sort();
                    for p in extra.into_iter().take(11) {
                        let lbl = p.file_stem().and_then(|s| s.to_str()).unwrap_or("view").to_string();
                        cand_files.push((lbl, p));
                    }
                }
                for (label, p) in cand_files {
                    if let Ok(im) = image::open(&p) {
                        let rgb8 = im.to_rgb8();
                        let (vw, vh) = rgb8.dimensions();
                        let raw = rgb8.into_raw();
                        let vf = pipe.models.detect_primary_face(&raw, vw, vh).ok().flatten();
                        owned_views.push((label, raw, vw, vh, vf, None));
                    }
                }
            }
            let view_refs: Vec<SourceViewInput<'_>> = owned_views
                .iter()
                .map(|(lbl, rgb, w, h, f, l)| SourceViewInput {
                    label: lbl.clone(),
                    rgb: rgb.as_slice(),
                    w: *w,
                    h: *h,
                    face_opt: f.as_ref(),
                    lmk106_opt: l.as_deref(),
                })
                .collect();
            lp.set_source_views_rgb(source.display().to_string(), &view_refs)?;

            let drv_im = image::open(&driving)?.to_rgb8();
            let (dw, dh) = drv_im.dimensions();
            let drv_rgb = drv_im.into_raw();
            let drv_face = pipe.models.detect_primary_face(&drv_rgb, dw, dh).ok().flatten();

            let mut rcfg = ReenactSettings::default();
            rcfg.tier = if tier.eq_ignore_ascii_case("studio") {
                ReenactTier::Studio
            } else {
                ReenactTier::Turbo
            };
            rcfg.framing = if live_bg {
                ReenactFraming::LiveBgSwap
            } else if paste_back {
                ReenactFraming::SourcePasteBack
            } else {
                ReenactFraming::Full512
            };
            rcfg.room_relight = relight;
            rcfg.head_scale = head_scale;

            let (mut out_rgb, mut ow, mut oh, mut t) = lp.reenact_photo_rgb(
                &drv_rgb,
                dw,
                dh,
                drv_face.as_ref(),
                None,
                &rcfg,
            )?;

            if rcfg.framing == ReenactFraming::LiveBgSwap {
                let t_bg = std::time::Instant::now();
                let plate_owned = room_plate.and_then(|p| image::open(p).ok()).map(|im| {
                    let r = im.to_rgb8();
                    let (pw, ph) = r.dimensions();
                    (r.into_raw(), pw, ph)
                });
                let head_face = pipe.models.detect_primary_face(&out_rgb, 512, 512).ok().flatten();
                let src_map = pipe.models.run_bisenet_head_map(&out_rgb, 512, 512)?;
                let live_map = pipe.models.run_bisenet_head_map(&drv_rgb, dw, dh)?;
                if let (Some(sm), Some(lm)) = (src_map, live_map) {
                    let m_s2t = if let (Some(hf), Some(df)) = (head_face.as_ref(), drv_face.as_ref()) {
                        let dst_kps = head_swap::scale_target_kps(&df.kps, rcfg.head_scale);
                        head_swap::estimate_similarity_5pt(&hf.kps, &dst_kps)
                    } else {
                        compute_lp_crop_matrices(dw, dh, 512, drv_face.as_ref(), None, true).1
                    };
                    let (metal, rvm) = lp.run_rvm_matting_and_metal(&out_rgb);
                    out_rgb = head_swap::composite_live_bg_headswap(
                        metal,
                        &out_rgb,
                        &sm,
                        &drv_rgb,
                        dw,
                        dh,
                        &lm,
                        &m_s2t,
                        rcfg.room_relight,
                        plate_owned.as_ref().map(|(b, pw, ph)| (b.as_slice(), *pw, *ph)),
                        rvm,
                    )?;
                    ow = dw;
                    oh = dh;
                    t.bg_swap_ms = t_bg.elapsed().as_secs_f32() * 1000.0;
                    t.total_ms += t.bg_swap_ms;
                }
            }

            let out_im = image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::from_raw(ow, oh, out_rgb)
                .ok_or_else(|| anyhow::anyhow!("Invalid output buffer"))?;
            out_im.save(&output)?;
            println!(
                "[silicon-face reenact] Saved {} ({}x{}) | tier={:?} framing={:?} views={} (active={}) | total={:.2}ms (crop={:.1} M_ane={:.1} S_rust={:.2} W_gpu={:.1} G={:.1} metal={:.1} bg_swap={:.1})",
                output.display(),
                ow,
                oh,
                rcfg.tier,
                rcfg.framing,
                t.view_count,
                t.active_view_idx,
                t.total_ms,
                t.crop_ms,
                t.motion_ms,
                t.stitch_ms,
                t.warp_ms,
                t.decode_ms,
                t.metal_post_ms,
                t.bg_swap_ms
            );

            if bench_iters > 0 {
                lp.reset_stream();
                // 3 warmup ticks to fill 3-stage ANE || GPU ring
                for _ in 0..3 {
                    let _ = lp.step_live_frame(&drv_rgb, dw, dh, drv_face.as_ref(), &rcfg, 0.033)?;
                }
                let live_map_cached = if rcfg.framing == ReenactFraming::LiveBgSwap {
                    pipe.models.run_bisenet_head_map(&drv_rgb, dw, dh)?
                } else {
                    None
                };
                let mut cached_hf: Option<align::DetectedFace> = None;
                let t0 = std::time::Instant::now();
                let mut produced = 0usize;
                let mut last_t = t;
                for bi in 0..bench_iters {
                    if let Some((head_rgb, _, _, mut st)) = lp.step_live_frame(&drv_rgb, dw, dh, drv_face.as_ref(), &rcfg, 0.033)? {
                        if rcfg.framing == ReenactFraming::LiveBgSwap {
                            if let Some(ref lm) = live_map_cached {
                                let tb = std::time::Instant::now();
                                let t_det0 = std::time::Instant::now();
                                if bi % 4 == 0 || cached_hf.is_none() {
                                    if let Some(nhf) = pipe.models.detect_primary_face(&head_rgb, 512, 512).ok().flatten() {
                                        cached_hf = Some(nhf);
                                    }
                                }
                                let det_ms = t_det0.elapsed().as_secs_f32() * 1000.0;
                                let t_bn0 = std::time::Instant::now();
                                let sm_opt = pipe.models.run_bisenet_head_map(&head_rgb, 512, 512)?;
                                let bn_ms = t_bn0.elapsed().as_secs_f32() * 1000.0;
                                if let Some(sm) = sm_opt {
                                    let t_comp0 = std::time::Instant::now();
                                    let m_s2t = if let (Some(h), Some(d)) = (cached_hf.as_ref(), drv_face.as_ref()) {
                                        head_swap::estimate_similarity_5pt(&h.kps, &head_swap::scale_target_kps(&d.kps, rcfg.head_scale))
                                    } else {
                                        compute_lp_crop_matrices(dw, dh, 512, drv_face.as_ref(), None, true).1
                                    };
                                    let (metal, rvm) = lp.run_rvm_matting_and_metal(&head_rgb);
                                    let _ = head_swap::composite_live_bg_headswap(
                                        metal, &head_rgb, &sm, &drv_rgb, dw, dh, lm, &m_s2t, rcfg.room_relight, None, rvm
                                    )?;
                                    let comp_ms = t_comp0.elapsed().as_secs_f32() * 1000.0;
                                    if produced == bench_iters - 1 {
                                        println!("[bg-breakdown] det={det_ms:.1}ms bisenet={bn_ms:.1}ms rust+metal_comp={comp_ms:.1}ms");
                                    }
                                }
                                st.bg_swap_ms = tb.elapsed().as_secs_f32() * 1000.0;
                            }
                        }
                        produced += 1;
                        last_t = st;
                    }
                }
                let wall_avg = t0.elapsed().as_secs_f64() * 1000.0 / produced.max(1) as f64;
                println!(
                    "[silicon-face reenact-bench] {} frames ({:?}, {:?}, overlapped={}) | avg={:.2} ms/frame ({:.1} FPS) | speedup={:.1}x vs Stock ONNX (1359.7ms) | last(M={:.1} S={:.2} W={:.1} G={:.1} bg={:.1})",
                    produced,
                    rcfg.tier,
                    rcfg.framing,
                    last_t.overlapped_ane_gpu,
                    wall_avg,
                    1000.0 / wall_avg,
                    1359.7 / wall_avg,
                    last_t.motion_ms,
                    last_t.stitch_ms,
                    last_t.warp_ms,
                    last_t.decode_ms,
                    last_t.bg_swap_ms
                );
            }
        }
        Command::App { .. } | Command::Cameras => unreachable!(),
    }
    Ok(())
}

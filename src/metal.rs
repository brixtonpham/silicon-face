//! Safe Rust FFI wrappers around Apple Metal Compute, AVFoundation Camera,
//! and AppKit + CAMetalLayer Live Preview Window (`native/apple_bridge.mm`).

use anyhow::{Result, bail};
use std::ffi::{CStr, CString};
use std::os::raw::c_char;

const SHADER_SOURCE: &str = include_str!("../native/shaders.metal");

#[repr(C)]
pub struct BlendParams {
    pub crop_size: u32,
    pub inv_m: [f32; 6],
    pub color_strength: f32,
    pub chroma_ratio: f32,
    pub sharpen_strength: f32,
    pub pore_transfer: f32,
    pub use_laplacian: u32,
    pub split_screen: u32,
    pub src_lab_mean: [f32; 3],
    pub src_lab_std: [f32; 3],
    pub tgt_lab_mean: [f32; 3],
    pub tgt_lab_std: [f32; 3],
    pub neck_delta_a: f32,
    pub neck_delta_b: f32,
    pub roi_x: u32,
    pub roi_y: u32,
    pub roi_w: u32,
    pub roi_h: u32,
}

#[repr(C)]
struct MetalCtxOpaque {
    _unused: [u8; 0],
}
#[repr(C)]
struct MacCameraOpaque {
    _unused: [u8; 0],
}
#[repr(C)]
struct MacVirtualCamOpaque {
    _unused: [u8; 0],
}
#[repr(C)]
struct MacWindowOpaque {
    _unused: [u8; 0],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveKey {
    None,
    Quit,
    ToggleLaplacian,
    ToggleColor,
    ToggleSplit,
    ToggleSemantic,
    ToggleStabilize,
    TogglePause,
    ToggleSharpen,
}

#[allow(dead_code)]
unsafe extern "C" {
    fn sf_metal_create(shader_source: *const c_char) -> *mut MetalCtxOpaque;
    fn sf_metal_destroy(ctx: *mut MetalCtxOpaque);
    fn sf_metal_device_name(ctx: *mut MetalCtxOpaque) -> *const c_char;
    fn sf_metal_upload_frame(
        ctx: *mut MetalCtxOpaque,
        frame_rgb: *const u8,
        frame_w: u32,
        frame_h: u32,
    ) -> bool;
    fn sf_metal_scrfd_letterbox(
        ctx: *mut MetalCtxOpaque,
        det_size: u32,
        out_nchw: *mut f32,
        out_det_scale: *mut f32,
    ) -> bool;
    fn sf_metal_warp_align_nchw(
        ctx: *mut MetalCtxOpaque,
        frame_rgb: *const u8,
        frame_w: u32,
        frame_h: u32,
        inv_m: *const f32,
        dst_size: u32,
        mean: *const f32,
        std_dev: *const f32,
        out_nchw: *mut f32,
        out_rgb_crop_opt: *mut f32,
    ) -> bool;
    fn sf_metal_warp_dual_nchw_uploaded(
        ctx: *mut MetalCtxOpaque,
        inv_m_256: *const f32,
        mean_256: *const f32,
        std_256: *const f32,
        out_nchw_256: *mut f32,
        out_hwc_256_opt: *mut f32,
        run_512: bool,
        inv_m_512: *const f32,
        mean_512: *const f32,
        std_512: *const f32,
        out_nchw_512_opt: *mut f32,
        out_hwc_512_opt: *mut f32,
    ) -> bool;
    fn sf_metal_cranio_shape_warp(
        ctx: *mut MetalCtxOpaque,
        frame_rgb_inout: *mut u8,
        frame_w: u32,
        frame_h: u32,
        m_256: *const f32,
        inv_m_256: *const f32,
        roi_x: u32,
        roi_y: u32,
        roi_w: u32,
        roi_h: u32,
        expand_x: f32,
        compact_y: f32,
        split_screen: u32,
    ) -> bool;
    fn sf_metal_cranio_shape_warp_uploaded(
        ctx: *mut MetalCtxOpaque,
        frame_rgb_inout: *mut u8,
        frame_w: u32,
        frame_h: u32,
        m_256: *const f32,
        inv_m_256: *const f32,
        roi_x: u32,
        roi_y: u32,
        roi_w: u32,
        roi_h: u32,
        expand_x: f32,
        compact_y: f32,
        split_screen: u32,
    ) -> bool;
    fn sf_metal_blend_and_composite(
        ctx: *mut MetalCtxOpaque,
        fake_rgb_crop: *const f32,
        tgt_rgb_crop: *const f32,
        mask_crop: *const f32,
        eye_protect: *const f32,
        neck_ear_mask: *const f32,
        params: *const BlendParams,
        frame_rgb_inout: *mut u8,
        frame_w: u32,
        frame_h: u32,
    ) -> bool;
    fn sf_metal_blend_and_composite_ex(
        ctx: *mut MetalCtxOpaque,
        fake_rgb_crop: *const f32,
        tgt_rgb_crop: *const f32,
        mask_crop: *const f32,
        eye_protect: *const f32,
        neck_ear_mask: *const f32,
        params: *const BlendParams,
        frame_rgb_inout: *mut u8,
        frame_w: u32,
        frame_h: u32,
        frame_already_uploaded: bool,
    ) -> bool;
    fn sf_rgb_to_bgra(rgb: *const u8, bgra: *mut u8, w: u32, h: u32);
    fn sf_metal_lp_crop_rgb(
        ctx: *mut MetalCtxOpaque,
        frame_rgb: *const u8,
        frame_w: u32,
        frame_h: u32,
        inv_m: *const f32,
        dst_size: u32,
        out_rgb: *mut u8,
    ) -> bool;
    fn sf_metal_lp_postprocess(
        ctx: *mut MetalCtxOpaque,
        crop_512_rgb: *const u8,
        sharpen_amount: f32,
        out_512_rgb: *mut u8,
        base_frame_rgb_opt: *const u8,
        frame_w: u32,
        frame_h: u32,
        m_o2c_opt: *const f32,
        out_frame_rgb_opt: *mut u8,
    ) -> bool;
    fn sf_metal_grid_sample_3d(
        ctx: *mut MetalCtxOpaque,
        inp: *const f32,
        grid: *const f32,
        out: *mut f32,
        n: u32,
        c: u32,
        d: u32,
        h: u32,
        w: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
    ) -> bool;
    fn sf_metal_lp_headswap_composite(
        ctx: *mut MetalCtxOpaque,
        live_rgb: *const u8,
        frame_w: u32,
        frame_h: u32,
        bg_clean_rgb: *const u8,
        bg_w: u32,
        bg_h: u32,
        head_512_rgb: *const u8,
        head_alpha_512: *const f32,
        live_erase_256: *const f32,
        live_collar_256: *const f32,
        m_t2s: *const f32,
        chin_y_512: f32,
        noise_sigma: f32,
        out_rgb: *mut u8,
    ) -> bool;

    fn sf_cam_list_count() -> i32;
    fn sf_cam_list_name(idx: i32, buf: *mut c_char, buf_len: u32) -> bool;
    fn sf_cam_open(device_idx: i32, req_w: u32, req_h: u32, req_fps: u32) -> *mut MacCameraOpaque;
    fn sf_cam_close(cam: *mut MacCameraOpaque);
    fn sf_cam_grab_rgb(
        cam: *mut MacCameraOpaque,
        out_rgb: *mut u8,
        max_bytes: usize,
        out_w: *mut u32,
        out_h: *mut u32,
        timeout_ms: u32,
    ) -> i32;

    fn sf_vcam_is_available() -> bool;
    fn sf_vcam_open(width: u32, height: u32) -> *mut MacVirtualCamOpaque;
    fn sf_vcam_close(vcam: *mut MacVirtualCamOpaque);
    fn sf_vcam_send_rgb(
        vcam: *mut MacVirtualCamOpaque,
        rgb: *const u8,
        w: u32,
        h: u32,
    ) -> bool;

    fn sf_win_create(title: *const c_char, width: u32, height: u32) -> *mut MacWindowOpaque;
    fn sf_win_destroy(win: *mut MacWindowOpaque);
    fn sf_win_set_title(win: *mut MacWindowOpaque, title: *const c_char);
    fn sf_win_present_rgb(win: *mut MacWindowOpaque, rgb: *const u8, w: u32, h: u32) -> bool;
    fn sf_win_is_open(win: *mut MacWindowOpaque) -> bool;
    fn sf_win_poll_key(win: *mut MacWindowOpaque) -> i32;
    fn sf_webview_run(url: *const c_char, title: *const c_char, width: u32, height: u32) -> bool;
}

pub struct MetalEngine {
    ptr: *mut MetalCtxOpaque,
}

unsafe impl Send for MetalEngine {}

impl MetalEngine {
    pub fn new() -> Result<Self> {
        let c_src = CString::new(SHADER_SOURCE)?;
        let ptr = unsafe { sf_metal_create(c_src.as_ptr()) };
        if ptr.is_null() {
            bail!("Failed to initialize Apple Metal compute context");
        }
        Ok(Self { ptr })
    }

    pub fn device_name(&self) -> String {
        unsafe {
            let p = sf_metal_device_name(self.ptr);
            if p.is_null() {
                "Unknown".into()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    pub fn upload_frame(&mut self, frame_rgb: &[u8], frame_w: u32, frame_h: u32) -> Result<()> {
        if frame_w == 0 || frame_h == 0 {
            bail!("Zero dimension passed to upload_frame");
        }
        let frame_needed = (frame_w as usize)
            .checked_mul(frame_h as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| anyhow::anyhow!("frame dimension overflow"))?;
        anyhow::ensure!(frame_rgb.len() >= frame_needed, "frame_rgb buffer too small");
        let ok = unsafe { sf_metal_upload_frame(self.ptr, frame_rgb.as_ptr(), frame_w, frame_h) };
        if !ok {
            bail!("Metal upload_frame failed");
        }
        Ok(())
    }

    pub fn scrfd_letterbox(&mut self, det_size: u32, out_nchw: &mut [f32]) -> Result<f32> {
        if det_size == 0 {
            bail!("Zero det_size passed to scrfd_letterbox");
        }
        let needed = (det_size as usize)
            .checked_mul(det_size as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| anyhow::anyhow!("det_size overflow"))?;
        anyhow::ensure!(out_nchw.len() >= needed, "scrfd out_nchw buffer too small");
        let mut det_scale = 1.0_f32;
        let ok = unsafe {
            sf_metal_scrfd_letterbox(self.ptr, det_size, out_nchw.as_mut_ptr(), &mut det_scale)
        };
        if !ok {
            bail!("Metal scrfd_letterbox failed");
        }
        Ok(det_scale)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn warp_dual_nchw_uploaded(
        &mut self,
        inv_m_256: &[f32; 6],
        mean_256: [f32; 3],
        std_256: [f32; 3],
        out_nchw_256: &mut [f32],
        mut out_hwc_256: Option<&mut [f32]>,
        warp_512: Option<(&[f32; 6], [f32; 3], [f32; 3], &mut [f32], Option<&mut [f32]>)>,
    ) -> Result<()> {
        anyhow::ensure!(out_nchw_256.len() >= 3 * 256 * 256, "out_nchw_256 too small");
        let hwc_256_ptr = match &mut out_hwc_256 {
            Some(buf) => {
                anyhow::ensure!(buf.len() >= 3 * 256 * 256, "out_hwc_256 too small");
                buf.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        let ok = if let Some((inv_m_512, mean_512, std_512, out_nchw_512, mut out_hwc_512)) =
            warp_512
        {
            anyhow::ensure!(out_nchw_512.len() >= 3 * 512 * 512, "out_nchw_512 too small");
            let hwc_512_ptr = match &mut out_hwc_512 {
                Some(buf) => {
                    anyhow::ensure!(buf.len() >= 3 * 512 * 512, "out_hwc_512 too small");
                    buf.as_mut_ptr()
                }
                None => std::ptr::null_mut(),
            };
            unsafe {
                sf_metal_warp_dual_nchw_uploaded(
                    self.ptr,
                    inv_m_256.as_ptr(),
                    mean_256.as_ptr(),
                    std_256.as_ptr(),
                    out_nchw_256.as_mut_ptr(),
                    hwc_256_ptr,
                    true,
                    inv_m_512.as_ptr(),
                    mean_512.as_ptr(),
                    std_512.as_ptr(),
                    out_nchw_512.as_mut_ptr(),
                    hwc_512_ptr,
                )
            }
        } else {
            unsafe {
                sf_metal_warp_dual_nchw_uploaded(
                    self.ptr,
                    inv_m_256.as_ptr(),
                    mean_256.as_ptr(),
                    std_256.as_ptr(),
                    out_nchw_256.as_mut_ptr(),
                    hwc_256_ptr,
                    false,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            }
        };
        if !ok {
            bail!("Metal warp_dual_nchw_uploaded failed");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn warp_align_nchw(
        &mut self,
        frame_rgb: &[u8],
        frame_w: u32,
        frame_h: u32,
        inv_m: &[f32; 6],
        dst_size: u32,
        mean: [f32; 3],
        std_dev: [f32; 3],
        out_nchw: &mut [f32],
        mut out_rgb_crop: Option<&mut [f32]>,
    ) -> Result<()> {
        let needed = (dst_size as usize)
            .checked_mul(dst_size as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| anyhow::anyhow!("dst_size overflow"))?;
        let frame_needed = (frame_w as usize)
            .checked_mul(frame_h as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| anyhow::anyhow!("frame dimension overflow"))?;
        if frame_w == 0 || frame_h == 0 || dst_size == 0 {
            bail!("Zero dimension passed to warp_align_nchw");
        }
        anyhow::ensure!(frame_rgb.len() >= frame_needed, "frame_rgb buffer too small");
        anyhow::ensure!(out_nchw.len() >= needed, "out_nchw buffer too small");
        let hwc_ptr = match &mut out_rgb_crop {
            Some(buf) => {
                anyhow::ensure!(buf.len() >= needed, "out_rgb_crop buffer too small");
                buf.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        let ok = unsafe {
            sf_metal_warp_align_nchw(
                self.ptr,
                frame_rgb.as_ptr(),
                frame_w,
                frame_h,
                inv_m.as_ptr(),
                dst_size,
                mean.as_ptr(),
                std_dev.as_ptr(),
                out_nchw.as_mut_ptr(),
                hwc_ptr,
            )
        };
        if !ok {
            bail!("Metal warp_align_nchw failed");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn cranio_shape_warp(
        &mut self,
        frame_rgb_inout: &mut [u8],
        frame_w: u32,
        frame_h: u32,
        m_256: &[f32; 6],
        inv_m_256: &[f32; 6],
        roi: (u32, u32, u32, u32),
        expand_x: f32,
        compact_y: f32,
        split_screen: bool,
    ) -> Result<()> {
        let (roi_x, roi_y, roi_w, roi_h) = roi;
        if roi_w == 0 || roi_h == 0 || (expand_x.abs() < 0.002 && compact_y.abs() < 0.002) {
            return Ok(());
        }
        let ok = unsafe {
            sf_metal_cranio_shape_warp(
                self.ptr,
                frame_rgb_inout.as_mut_ptr(),
                frame_w,
                frame_h,
                m_256.as_ptr(),
                inv_m_256.as_ptr(),
                roi_x,
                roi_y,
                roi_w,
                roi_h,
                expand_x,
                compact_y,
                u32::from(split_screen),
            )
        };
        if !ok {
            bail!("Metal cranio_shape_warp failed");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cranio_shape_warp_uploaded(
        &mut self,
        frame_rgb_inout: &mut [u8],
        frame_w: u32,
        frame_h: u32,
        m_256: &[f32; 6],
        inv_m_256: &[f32; 6],
        roi: (u32, u32, u32, u32),
        expand_x: f32,
        compact_y: f32,
        split_screen: bool,
    ) -> Result<()> {
        let (roi_x, roi_y, roi_w, roi_h) = roi;
        if roi_w == 0 || roi_h == 0 || (expand_x.abs() < 0.002 && compact_y.abs() < 0.002) {
            return Ok(());
        }
        let ok = unsafe {
            sf_metal_cranio_shape_warp_uploaded(
                self.ptr,
                frame_rgb_inout.as_mut_ptr(),
                frame_w,
                frame_h,
                m_256.as_ptr(),
                inv_m_256.as_ptr(),
                roi_x,
                roi_y,
                roi_w,
                roi_h,
                expand_x,
                compact_y,
                u32::from(split_screen),
            )
        };
        if !ok {
            bail!("Metal cranio_shape_warp_uploaded failed");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn blend_and_composite(
        &mut self,
        fake_rgb_crop: &[f32],
        tgt_rgb_crop: &[f32],
        mask_crop: &[f32],
        eye_protect: &[f32],
        neck_ear_mask: Option<&[f32]>,
        params: &BlendParams,
        frame_rgb_inout: &mut [u8],
        frame_w: u32,
        frame_h: u32,
    ) -> Result<()> {
        self.blend_and_composite_inner(
            fake_rgb_crop,
            tgt_rgb_crop,
            mask_crop,
            eye_protect,
            neck_ear_mask,
            params,
            frame_rgb_inout,
            frame_w,
            frame_h,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn blend_and_composite_uploaded(
        &mut self,
        fake_rgb_crop: &[f32],
        tgt_rgb_crop: &[f32],
        mask_crop: &[f32],
        eye_protect: &[f32],
        neck_ear_mask: Option<&[f32]>,
        params: &BlendParams,
        frame_rgb_inout: &mut [u8],
        frame_w: u32,
        frame_h: u32,
    ) -> Result<()> {
        self.blend_and_composite_inner(
            fake_rgb_crop,
            tgt_rgb_crop,
            mask_crop,
            eye_protect,
            neck_ear_mask,
            params,
            frame_rgb_inout,
            frame_w,
            frame_h,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn blend_and_composite_inner(
        &mut self,
        fake_rgb_crop: &[f32],
        tgt_rgb_crop: &[f32],
        mask_crop: &[f32],
        eye_protect: &[f32],
        neck_ear_mask: Option<&[f32]>,
        params: &BlendParams,
        frame_rgb_inout: &mut [u8],
        frame_w: u32,
        frame_h: u32,
        frame_already_uploaded: bool,
    ) -> Result<()> {
        if params.crop_size == 0 || frame_w == 0 || frame_h == 0 {
            bail!("Zero dimension passed to blend_and_composite");
        }
        let s = params.crop_size as usize;
        let mask_len = s.checked_mul(s).ok_or_else(|| anyhow::anyhow!("crop_size overflow"))?;
        let rgb_len = mask_len.checked_mul(3).ok_or_else(|| anyhow::anyhow!("crop_size overflow"))?;
        let frame_len = (frame_w as usize)
            .checked_mul(frame_h as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| anyhow::anyhow!("frame dimension overflow"))?;
        anyhow::ensure!(fake_rgb_crop.len() >= rgb_len, "fake_rgb_crop too small");
        anyhow::ensure!(tgt_rgb_crop.len() >= rgb_len, "tgt_rgb_crop too small");
        anyhow::ensure!(mask_crop.len() >= mask_len, "mask_crop too small");
        anyhow::ensure!(eye_protect.len() >= mask_len, "eye_protect too small");
        if let Some(nm) = neck_ear_mask {
            anyhow::ensure!(nm.len() >= mask_len, "neck_ear_mask too small");
        }
        anyhow::ensure!(frame_rgb_inout.len() >= frame_len, "frame_rgb_inout too small");
        anyhow::ensure!(
            params.roi_x.saturating_add(params.roi_w) <= frame_w
                && params.roi_y.saturating_add(params.roi_h) <= frame_h,
            "ROI out of frame bounds"
        );
        let neck_ptr = neck_ear_mask.map(|m| m.as_ptr()).unwrap_or(std::ptr::null());
        let ok = unsafe {
            sf_metal_blend_and_composite_ex(
                self.ptr,
                fake_rgb_crop.as_ptr(),
                tgt_rgb_crop.as_ptr(),
                mask_crop.as_ptr(),
                eye_protect.as_ptr(),
                neck_ptr,
                params as *const BlendParams,
                frame_rgb_inout.as_mut_ptr(),
                frame_w,
                frame_h,
                frame_already_uploaded,
            )
        };
        if !ok {
            bail!("Metal blend_and_composite failed");
        }
        Ok(())
    }

    pub fn lp_crop_rgb(
        &mut self,
        frame_rgb: &[u8],
        frame_w: u32,
        frame_h: u32,
        inv_m: &[f32; 6],
        dst_size: u32,
        out_rgb: &mut [u8],
    ) -> Result<()> {
        let need_in = (frame_w as usize) * (frame_h as usize) * 3;
        let need_out = (dst_size as usize) * (dst_size as usize) * 3;
        anyhow::ensure!(frame_rgb.len() >= need_in && out_rgb.len() >= need_out, "lp_crop_rgb buffer too small");
        let ok = unsafe {
            sf_metal_lp_crop_rgb(
                self.ptr,
                frame_rgb.as_ptr(),
                frame_w,
                frame_h,
                inv_m.as_ptr(),
                dst_size,
                out_rgb.as_mut_ptr(),
            )
        };
        if !ok {
            bail!("Metal lp_crop_rgb failed");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lp_postprocess(
        &mut self,
        crop_512_rgb: &[u8],
        sharpen_amount: f32,
        out_512_rgb: &mut [u8],
        pasteback: Option<(&[u8], u32, u32, &[f32; 6], &mut [u8])>,
    ) -> Result<()> {
        anyhow::ensure!(
            crop_512_rgb.len() >= 512 * 512 * 3 && out_512_rgb.len() >= 512 * 512 * 3,
            "lp_postprocess 512 buffer too small"
        );
        let (base_ptr, fw, fh, m_ptr, out_f_ptr) = if let Some((base, w, h, m, out_f)) = pasteback {
            let need = (w as usize) * (h as usize) * 3;
            anyhow::ensure!(base.len() >= need && out_f.len() >= need, "lp_postprocess frame buffer too small");
            (base.as_ptr(), w, h, m.as_ptr(), out_f.as_mut_ptr())
        } else {
            (std::ptr::null(), 0, 0, std::ptr::null(), std::ptr::null_mut())
        };
        let ok = unsafe {
            sf_metal_lp_postprocess(
                self.ptr,
                crop_512_rgb.as_ptr(),
                sharpen_amount,
                out_512_rgb.as_mut_ptr(),
                base_ptr,
                fw,
                fh,
                m_ptr,
                out_f_ptr,
            )
        };
        if !ok {
            bail!("Metal lp_postprocess failed");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn grid_sample_3d(
        &mut self,
        inp: &[f32],
        grid: &[f32],
        out: &mut [f32],
        n: u32,
        c: u32,
        d: u32,
        h: u32,
        w: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
    ) -> Result<()> {
        let need_in = (n as usize) * (c as usize) * (d as usize) * (h as usize) * (w as usize);
        let need_gr = (n as usize) * (d_out as usize) * (h_out as usize) * (w_out as usize) * 3;
        let need_ou = (n as usize) * (c as usize) * (d_out as usize) * (h_out as usize) * (w_out as usize);
        anyhow::ensure!(
            inp.len() >= need_in && grid.len() >= need_gr && out.len() >= need_ou,
            "grid_sample_3d buffer mismatch"
        );
        let ok = unsafe {
            sf_metal_grid_sample_3d(
                self.ptr,
                inp.as_ptr(),
                grid.as_ptr(),
                out.as_mut_ptr(),
                n,
                c,
                d,
                h,
                w,
                d_out,
                h_out,
                w_out,
            )
        };
        if !ok {
            bail!("Metal grid_sample_3d failed");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lp_headswap_composite(
        &mut self,
        live_rgb: &[u8],
        frame_w: u32,
        frame_h: u32,
        bg_clean_rgb: &[u8],
        bg_w: u32,
        bg_h: u32,
        head_512_rgb: &[u8],
        head_alpha_512: &[f32],
        live_erase_256: &[f32],
        live_collar_256: &[f32],
        m_t2s: &[f32; 6],
        chin_y_512: f32,
        noise_sigma: f32,
        out_rgb: &mut [u8],
    ) -> Result<()> {
        let need_f = (frame_w as usize) * (frame_h as usize) * 3;
        let need_bg = (bg_w as usize) * (bg_h as usize) * 3;
        anyhow::ensure!(
            live_rgb.len() >= need_f
                && out_rgb.len() >= need_f
                && bg_clean_rgb.len() >= need_bg
                && head_512_rgb.len() >= 512 * 512 * 3
                && head_alpha_512.len() >= 512 * 512
                && live_erase_256.len() >= 256 * 256
                && live_collar_256.len() >= 256 * 256,
            "lp_headswap_composite buffer size mismatch"
        );
        let ok = unsafe {
            sf_metal_lp_headswap_composite(
                self.ptr,
                live_rgb.as_ptr(),
                frame_w,
                frame_h,
                bg_clean_rgb.as_ptr(),
                bg_w,
                bg_h,
                head_512_rgb.as_ptr(),
                head_alpha_512.as_ptr(),
                live_erase_256.as_ptr(),
                live_collar_256.as_ptr(),
                m_t2s.as_ptr(),
                chin_y_512,
                noise_sigma,
                out_rgb.as_mut_ptr(),
            )
        };
        if !ok {
            bail!("Metal lp_headswap_composite failed");
        }
        Ok(())
    }
}

/// Hardware-SIMD Accelerate `vImage` RGB24 -> BGRA8888 (alpha=255) conversion for zero-latency GPUI Metal frames.
#[allow(dead_code)]
pub fn rgb_to_bgra(rgb: &[u8], bgra: &mut [u8], w: u32, h: u32) {
    let px = (w as usize).saturating_mul(h as usize);
    if px == 0 || rgb.len() < px * 3 || bgra.len() < px * 4 {
        return;
    }
    unsafe {
        sf_rgb_to_bgra(rgb.as_ptr(), bgra.as_mut_ptr(), w, h);
    }
}

impl Drop for MetalEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sf_metal_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub fn list_cameras() -> Vec<String> {
    let n = unsafe { sf_cam_list_count() };
    let mut out = Vec::new();
    for i in 0..n {
        let mut buf = [0_i8; 256];
        if unsafe { sf_cam_list_name(i, buf.as_mut_ptr(), buf.len() as u32) } {
            let s = unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() };
            out.push(s);
        }
    }
    out
}

pub struct MacCamera {
    ptr: *mut MacCameraOpaque,
}

unsafe impl Send for MacCamera {}

impl MacCamera {
    pub fn open(device_idx: i32, req_w: u32, req_h: u32, req_fps: u32) -> Result<Self> {
        let ptr = unsafe { sf_cam_open(device_idx, req_w, req_h, req_fps) };
        if ptr.is_null() {
            bail!("Failed to open macOS AVFoundation camera index {device_idx}");
        }
        Ok(Self { ptr })
    }

    /// Grab latest RGB24 frame, automatically growing `buf` if camera resolution exceeds capacity
    /// (prevents busy-spin on 4K/Continuity/Studio Display cameras).
    pub fn grab_rgb(&mut self, buf: &mut Vec<u8>, timeout_ms: u32) -> Option<(u32, u32)> {
        let mut w = 0_u32;
        let mut h = 0_u32;
        let rc = unsafe {
            sf_cam_grab_rgb(
                self.ptr,
                buf.as_mut_ptr(),
                buf.len(),
                &mut w,
                &mut h,
                timeout_ms,
            )
        };
        if rc == 1 {
            return Some((w, h));
        }
        if rc == -1 && w > 0 && h > 0 {
            if let Some(needed) = (w as usize)
                .checked_mul(h as usize)
                .and_then(|v| v.checked_mul(3))
            {
                buf.resize(needed, 0);
                let rc2 = unsafe {
                    sf_cam_grab_rgb(self.ptr, buf.as_mut_ptr(), buf.len(), &mut w, &mut h, 50)
                };
                if rc2 == 1 {
                    return Some((w, h));
                }
            }
        }
        None
    }
}

impl Drop for MacCamera {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sf_cam_close(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Returns true when the OBS Virtual Camera CoreMediaIO system extension is installed and active.
pub fn is_virtual_camera_available() -> bool {
    unsafe { sf_vcam_is_available() }
}

/// Native macOS CoreMediaIO sink output targeting the OBS Virtual Camera CMIOExtension.
pub struct MacVirtualCamera {
    ptr: *mut MacVirtualCamOpaque,
}

unsafe impl Send for MacVirtualCamera {}

impl MacVirtualCamera {
    pub fn open(width: u32, height: u32) -> Result<Self> {
        let ptr = unsafe { sf_vcam_open(width, height) };
        if ptr.is_null() {
            bail!(
                "OBS Virtual Camera CMIOExtension is not active. Open OBS once and enable Camera Extensions in System Settings."
            );
        }
        Ok(Self { ptr })
    }

    pub fn send_rgb(&mut self, rgb: &[u8], w: u32, h: u32) -> bool {
        let Some(needed) = (w as usize)
            .checked_mul(h as usize)
            .and_then(|v| v.checked_mul(3))
        else {
            return false;
        };
        if w < 2 || h < 2 || rgb.len() < needed {
            return false;
        }
        unsafe { sf_vcam_send_rgb(self.ptr, rgb.as_ptr(), w, h) }
    }
}

impl Drop for MacVirtualCamera {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sf_vcam_close(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct MacWindow {
    ptr: *mut MacWindowOpaque,
}

impl MacWindow {
    pub fn new(title: &str, width: u32, height: u32) -> Result<Self> {
        let c_title = CString::new(title)?;
        let ptr = unsafe { sf_win_create(c_title.as_ptr(), width, height) };
        if ptr.is_null() {
            bail!("Failed to create macOS Metal preview window");
        }
        Ok(Self { ptr })
    }

    pub fn set_title(&mut self, title: &str) {
        if let Ok(c) = CString::new(title) {
            unsafe { sf_win_set_title(self.ptr, c.as_ptr()) };
        }
    }

    pub fn present_rgb(&mut self, rgb: &[u8], w: u32, h: u32) -> bool {
        let Some(needed) = (w as usize)
            .checked_mul(h as usize)
            .and_then(|v| v.checked_mul(3))
        else {
            return false;
        };
        if w == 0 || h == 0 || rgb.len() < needed {
            return false;
        }
        unsafe { sf_win_present_rgb(self.ptr, rgb.as_ptr(), w, h) }
    }

    pub fn is_open(&self) -> bool {
        unsafe { sf_win_is_open(self.ptr) }
    }

    pub fn poll_key(&mut self) -> LiveKey {
        match unsafe { sf_win_poll_key(self.ptr) } {
            1 => LiveKey::Quit,
            2 => LiveKey::ToggleLaplacian,
            3 => LiveKey::ToggleColor,
            4 => LiveKey::ToggleSplit,
            5 => LiveKey::ToggleSemantic,
            6 => LiveKey::ToggleStabilize,
            7 => LiveKey::TogglePause,
            8 => LiveKey::ToggleSharpen,
            _ => LiveKey::None,
        }
    }
}

impl Drop for MacWindow {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sf_win_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Run the native macOS desktop app window (AppKit + WKWebView) on the main thread.
#[allow(dead_code)]
pub fn run_webview_app(url: &str, title: &str, width: u32, height: u32) -> Result<()> {
    let c_url = CString::new(url)?;
    let c_title = CString::new(title)?;
    let ok = unsafe { sf_webview_run(c_url.as_ptr(), c_title.as_ptr(), width, height) };
    if !ok {
        bail!("Failed to launch macOS WKWebView desktop window");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vcam_probe_and_null_guard() {
        // Must safely query CoreMediaIO without panicking regardless of extension state.
        let _avail = is_virtual_camera_available();
        let mut fake = MacVirtualCamera {
            ptr: std::ptr::null_mut(),
        };
        // Reject undersized buffers before touching FFI.
        assert!(!fake.send_rgb(&[0_u8; 4], 640, 480));
        assert!(!fake.send_rgb(&[0_u8; 12], 1, 2));
        std::mem::forget(fake);
    }
}

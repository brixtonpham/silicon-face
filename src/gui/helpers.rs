use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::component::ActiveTheme;
use gpui_kit::*;
use std::sync::Arc;

/// Crisp Apple Studio / Zed semantic color palette (Dark & Light) designed for zero box-in-box slop:
/// hierarchy comes from subtle surface luminance steps + 1px hairlines rather than nested heavy borders.
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub struct StudioPalette {
    pub is_dark: bool,
    pub bg_canvas: Hsla,
    pub bg_panel: Hsla,
    pub bg_elevated: Hsla,
    pub bg_hover: Hsla,
    pub bg_active: Hsla,
    pub bg_viewport: Hsla,
    pub border: Hsla,
    pub border_subtle: Hsla,
    pub text_primary: Hsla,
    pub text_secondary: Hsla,
    pub text_muted: Hsla,
    pub accent: Hsla,
    pub accent_soft: Hsla,
    pub success: Hsla,
    pub success_soft: Hsla,
    pub warning: Hsla,
    pub warning_soft: Hsla,
    pub danger: Hsla,
    pub danger_soft: Hsla,
    pub primary_btn_bg: Hsla,
    pub primary_btn_fg: Hsla,
}

impl StudioPalette {
    pub fn from_app(cx: &App) -> Self {
        let is_dark = cx.theme().mode.is_dark();
        if is_dark {
            Self {
                is_dark: true,
                bg_canvas: rgb(0x0E0F12).into(),
                bg_panel: rgb(0x131519).into(),
                bg_elevated: rgb(0x1B1E24).into(),
                bg_hover: rgb(0x232730).into(),
                bg_active: rgb(0x282D38).into(),
                bg_viewport: rgb(0x090A0C).into(),
                border: hsla(0.0, 0.0, 1.0, 0.09),
                border_subtle: hsla(0.0, 0.0, 1.0, 0.055),
                text_primary: rgb(0xF3F4F6).into(),
                text_secondary: rgb(0xA6ADBB).into(),
                text_muted: rgb(0x6E7685).into(),
                accent: rgb(0x3B82F6).into(),
                accent_soft: hsla(217.0 / 360.0, 0.91, 0.60, 0.16),
                success: rgb(0x22C55E).into(),
                success_soft: hsla(142.0 / 360.0, 0.71, 0.45, 0.15),
                warning: rgb(0xF59E0B).into(),
                warning_soft: hsla(38.0 / 360.0, 0.92, 0.50, 0.16),
                danger: rgb(0xEF4444).into(),
                danger_soft: hsla(0.0, 0.84, 0.60, 0.16),
                primary_btn_bg: rgb(0xF3F4F6).into(),
                primary_btn_fg: rgb(0x0E0F12).into(),
            }
        } else {
            Self {
                is_dark: false,
                bg_canvas: rgb(0xF4F5F7).into(),
                bg_panel: rgb(0xFFFFFF).into(),
                bg_elevated: rgb(0xECEEF2).into(),
                bg_hover: rgb(0xE3E6EC).into(),
                bg_active: rgb(0xDBE0EA).into(),
                bg_viewport: rgb(0x111317).into(),
                border: hsla(220.0 / 360.0, 0.15, 0.12, 0.10),
                border_subtle: hsla(220.0 / 360.0, 0.15, 0.12, 0.06),
                text_primary: rgb(0x111318).into(),
                text_secondary: rgb(0x4E5666).into(),
                text_muted: rgb(0x7D8596).into(),
                accent: rgb(0x2563EB).into(),
                accent_soft: hsla(221.0 / 360.0, 0.83, 0.53, 0.12),
                success: rgb(0x16A34A).into(),
                success_soft: hsla(142.0 / 360.0, 0.76, 0.36, 0.12),
                warning: rgb(0xD97706).into(),
                warning_soft: hsla(32.0 / 360.0, 0.95, 0.44, 0.13),
                danger: rgb(0xDC2626).into(),
                danger_soft: hsla(0.0, 0.72, 0.51, 0.12),
                primary_btn_bg: rgb(0x111318).into(),
                primary_btn_fg: rgb(0xFFFFFF).into(),
            }
        }
    }
}

/// Crisp vector Lucide icon element rendered cleanly at exact pixel size & color.
pub fn lucide_icon(name: LucideIcon, size_px: f32, color: Hsla) -> Svg {
    svg()
        .path(name.path())
        .flex_shrink_0()
        .size(px(size_px))
        .text_color(color)
}

/// Convert raw RGB24 bytes into a BGRA GPUI `RenderImage` using Apple Accelerate `vImage` SIMD (~0.08 ms).
pub fn rgb_to_render_image(rgb_bytes: &[u8], w: u32, h: u32) -> Option<Arc<RenderImage>> {
    let px_count = (w as usize).saturating_mul(h as usize);
    if px_count == 0 || rgb_bytes.len() < px_count * 3 {
        return None;
    }
    let mut bgra = vec![0_u8; px_count * 4];
    crate::metal::rgb_to_bgra(rgb_bytes, &mut bgra, w, h);
    let rgba_img = image::RgbaImage::from_raw(w, h, bgra)?;
    Some(Arc::new(RenderImage::new(smallvec::smallvec![
        image::Frame::new(rgba_img)
    ])))
}

/// Decode JPEG/PNG/WebP bytes from memory into a BGRA GPUI `RenderImage`.
pub fn encoded_bytes_to_render_image(bytes: &[u8]) -> Option<Arc<RenderImage>> {
    let img = image::load_from_memory(bytes).ok()?.to_rgb8();
    let (w, h) = img.dimensions();
    rgb_to_render_image(img.as_raw(), w, h)
}

/// Decode an image file on disk into a BGRA GPUI `RenderImage` (optionally downscaled for crisp avatars).
pub fn file_to_thumb_render_image(path: &std::path::Path, size: u32) -> Option<Arc<RenderImage>> {
    let img = image::open(path).ok()?;
    let rgb = if size > 0 {
        img.resize_to_fill(size, size, image::imageops::FilterType::Triangle)
            .to_rgb8()
    } else {
        img.to_rgb8()
    };
    let (w, h) = rgb.dimensions();
    rgb_to_render_image(rgb.as_raw(), w, h)
}

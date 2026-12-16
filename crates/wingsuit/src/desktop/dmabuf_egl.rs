//! Headless EGL/GLES2 importer for PipeWire `SPA_DATA_DmaBuf` frames.
//!
//! Isolates all GPU C FFI inside this single module so the rest of `crates/wingsuit` remains
//! `#![deny(unsafe_code)]` (and `crates/wingsuit-core` stays `#![forbid(unsafe_code)]`).
//!
//! Uses `libglvnd` (`libEGL` 1.5+) + `glow` (`GLES 2.0`) with `GL_TEXTURE_EXTERNAL_OES` so
//! hardware drivers (NVIDIA block-linear, AMD DCC, Intel CCS, Mesa) detile arbitrary DRM
//! modifiers into tightly packed linear opaque RGBA pixels in RAM.

#![expect(
    unsafe_code,
    reason = "EGL/GLES2 DMA-BUF import requires C FFI into libglvnd and OpenGL ES"
)]

use std::ffi::{CString, c_void};
use std::os::fd::RawFd;
use std::ptr;

use glow::HasContext as _;
use khronos_egl as egl;
use tracing::debug;
use wingsuit_core::PortError;

use crate::desktop::frame_encode::{RawPixelFormat, scaled_capture_dimensions};

/// `DRM_FORMAT_MOD_INVALID` — signals implicit/driver-chosen tiling when no explicit modifier applies.
pub const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

/// DRM fourcc for PipeWire `BGRx` (`XRGB8888`).
pub const DRM_FORMAT_XRGB8888: u32 = u32::from_le_bytes(*b"XR24");
/// DRM fourcc for PipeWire `BGRA` (`ARGB8888`).
pub const DRM_FORMAT_ARGB8888: u32 = u32::from_le_bytes(*b"AR24");
/// DRM fourcc for PipeWire `RGBx` (`XBGR8888`).
pub const DRM_FORMAT_XBGR8888: u32 = u32::from_le_bytes(*b"XB24");
/// DRM fourcc for PipeWire `RGBA` (`ABGR8888`).
pub const DRM_FORMAT_ABGR8888: u32 = u32::from_le_bytes(*b"AB24");

const EGL_PLATFORM_DEVICE_EXT: egl::Enum = 0x313F;
const EGL_PLATFORM_SURFACELESS_MESA: egl::Enum = 0x31DD;
const EGL_LINUX_DMA_BUF_EXT: egl::Enum = 0x3270;
const EGL_LINUX_DRM_FOURCC_EXT: egl::Attrib = 0x3271;
const GL_TEXTURE_EXTERNAL_OES: u32 = 0x8D65;

struct PlaneAttribKeys {
    fd: egl::Attrib,
    offset: egl::Attrib,
    pitch: egl::Attrib,
    mod_lo: egl::Attrib,
    mod_hi: egl::Attrib,
}

const PLANE_ATTRS: [PlaneAttribKeys; 4] = [
    PlaneAttribKeys {
        fd: 0x3272,
        offset: 0x3273,
        pitch: 0x3274,
        mod_lo: 0x3443,
        mod_hi: 0x3444,
    },
    PlaneAttribKeys {
        fd: 0x3275,
        offset: 0x3276,
        pitch: 0x3277,
        mod_lo: 0x3445,
        mod_hi: 0x3446,
    },
    PlaneAttribKeys {
        fd: 0x3278,
        offset: 0x3279,
        pitch: 0x327A,
        mod_lo: 0x3447,
        mod_hi: 0x3448,
    },
    PlaneAttribKeys {
        fd: 0x3440,
        offset: 0x3441,
        pitch: 0x3442,
        mod_lo: 0x3449,
        mod_hi: 0x344A,
    },
];

const VERTEX_SHADER_SRC: &str = r"#version 100
attribute vec2 a_pos;
varying vec2 v_uv;
void main() {
    v_uv = (a_pos + 1.0) * 0.5;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
";

// Desktop screencast outputs are opaque; force alpha = 1.0 so XRGB8888/XBGR8888 padding
// never leaks uninitialized or zero alpha bytes into the returned RGBA buffer.
const FRAGMENT_SHADER_SRC: &str = r"#version 100
#extension GL_OES_EGL_image_external : require
precision mediump float;
varying vec2 v_uv;
uniform samplerExternalOES u_tex;
void main() {
    gl_FragColor = vec4(texture2D(u_tex, v_uv).rgb, 1.0);
}
";

// Fullscreen triangle covering [-1, 1] NDC; maps NDC (-1, -1) -> UV (0, 0) so GL `glReadPixels`
// row 0 matches top-of-screen row 0 without a CPU vertical flip.
const FULLSCREEN_TRIANGLE: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];

type EglQueryDevicesExtFn =
    unsafe extern "system" fn(i32, *mut *mut c_void, *mut i32) -> egl::Boolean;
type EglQueryDmaBufModifiersExtFn = unsafe extern "system" fn(
    *mut c_void,
    i32,
    i32,
    *mut u64,
    *mut egl::Boolean,
    *mut i32,
) -> egl::Boolean;
type GlEglImageTargetTexture2dOesFn = unsafe extern "system" fn(u32, *mut c_void);

/// One plane of an incoming PipeWire `SPA_DATA_DmaBuf` frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaBufPlane {
    pub fd: RawFd,
    pub offset: u32,
    pub stride: u32,
}

/// Geometry, DRM format, modifier, and plane descriptors for a DMA-BUF frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaBufImageDesc<'a> {
    pub width: u32,
    pub height: u32,
    pub fourcc: u32,
    pub modifier: u64,
    pub planes: &'a [DmaBufPlane],
}

/// Maps a Wingsuit [`RawPixelFormat`] to its Linux DRM fourcc code.
#[must_use]
pub const fn drm_fourcc_for_pixel_format(format: RawPixelFormat) -> u32 {
    match format {
        RawPixelFormat::Bgrx => DRM_FORMAT_XRGB8888,
        RawPixelFormat::Bgra => DRM_FORMAT_ARGB8888,
        RawPixelFormat::Rgbx => DRM_FORMAT_XBGR8888,
        RawPixelFormat::Rgba => DRM_FORMAT_ABGR8888,
    }
}

/// Builds the `EGL_LINUX_DMA_BUF_EXT` attribute list for EGL 1.5 `eglCreateImage`.
///
/// Note: `EGL_IMAGE_PRESERVED_KHR` is intentionally omitted because `EGL_EXT_image_dma_buf_import`
/// forbids it on `EGL_LINUX_DMA_BUF_EXT` (strict drivers such as NVIDIA reject it).
///
/// # Errors
///
/// Returns [`PortError`] if dimensions are zero, plane count is outside `1..=4`, any fd is
/// negative, or integer conversion overflows `EGLAttrib`.
pub fn build_dmabuf_image_attribs(
    desc: &DmaBufImageDesc<'_>,
) -> Result<Vec<egl::Attrib>, PortError> {
    if desc.width == 0 || desc.height == 0 {
        return Err(PortError::new("dmabuf", "zero DMA-BUF dimensions"));
    }
    if desc.planes.is_empty() || desc.planes.len() > PLANE_ATTRS.len() {
        return Err(PortError::new(
            "dmabuf",
            format!("unsupported DMA-BUF plane count: {}", desc.planes.len()),
        ));
    }

    let mut attribs = Vec::with_capacity(7 + desc.planes.len() * 10);
    attribs.extend_from_slice(&[
        egl::WIDTH as egl::Attrib,
        usize::try_from(desc.width).map_err(|_| PortError::new("dmabuf", "width overflow"))?,
        egl::HEIGHT as egl::Attrib,
        usize::try_from(desc.height).map_err(|_| PortError::new("dmabuf", "height overflow"))?,
        EGL_LINUX_DRM_FOURCC_EXT,
        usize::try_from(desc.fourcc).map_err(|_| PortError::new("dmabuf", "fourcc overflow"))?,
    ]);
    append_plane_attribs(&mut attribs, desc.planes, desc.modifier)?;
    attribs.push(egl::NONE as egl::Attrib);
    Ok(attribs)
}

fn append_plane_attribs(
    attribs: &mut Vec<egl::Attrib>,
    planes: &[DmaBufPlane],
    modifier: u64,
) -> Result<(), PortError> {
    let explicit_mod = modifier != DRM_FORMAT_MOD_INVALID;
    let mod_lo = usize::try_from(modifier & 0xffff_ffff)
        .map_err(|_| PortError::new("dmabuf", "modifier lo overflow"))?;
    let mod_hi = usize::try_from(modifier >> 32)
        .map_err(|_| PortError::new("dmabuf", "modifier hi overflow"))?;

    for (plane, keys) in planes.iter().zip(PLANE_ATTRS.iter()) {
        let fd = usize::try_from(plane.fd)
            .map_err(|_| PortError::new("dmabuf", "negative DMA-BUF fd"))?;
        let offset = usize::try_from(plane.offset)
            .map_err(|_| PortError::new("dmabuf", "plane offset overflow"))?;
        let stride = usize::try_from(plane.stride)
            .map_err(|_| PortError::new("dmabuf", "plane stride overflow"))?;
        attribs.extend_from_slice(&[keys.fd, fd, keys.offset, offset, keys.pitch, stride]);
        if explicit_mod {
            attribs.extend_from_slice(&[keys.mod_lo, mod_lo, keys.mod_hi, mod_hi]);
        }
    }
    Ok(())
}

/// RAII owner of an initialized EGL display, context, and optional fallback pbuffer surface.
///
/// Guarantees deterministic teardown (unbinding context, destroying context/surface, terminating
/// display) even if subsequent GL pipeline initialization fails midway.
struct EglSession {
    egl: egl::Instance<egl::Static>,
    display: egl::Display,
    context: Option<egl::Context>,
    surface: Option<egl::Surface>,
}

impl EglSession {
    fn open() -> Result<Self, PortError> {
        let egl = egl::Instance::new(egl::Static);
        let display = open_dmabuf_egl_display(&egl)?;
        let mut session = Self {
            egl,
            display,
            context: None,
            surface: None,
        };
        session.init_gles2_context()?;
        session.make_current()?;
        Ok(session)
    }

    fn init_gles2_context(&mut self) -> Result<(), PortError> {
        self.egl
            .bind_api(egl::OPENGL_ES_API)
            .map_err(|err| PortError::new("dmabuf", format!("eglBindAPI(GLES) failed: {err}")))?;

        let surfaceless =
            display_supports_extension(&self.egl, self.display, "EGL_KHR_surfaceless_context");
        let config_attribs = [
            egl::SURFACE_TYPE,
            if surfaceless { 0 } else { egl::PBUFFER_BIT },
            egl::RENDERABLE_TYPE,
            egl::OPENGL_ES2_BIT,
            egl::RED_SIZE,
            8,
            egl::GREEN_SIZE,
            8,
            egl::BLUE_SIZE,
            8,
            egl::NONE,
        ];
        let config = self
            .egl
            .choose_first_config(self.display, &config_attribs)
            .map_err(|err| PortError::new("dmabuf", format!("eglChooseConfig failed: {err}")))?
            .ok_or_else(|| PortError::new("dmabuf", "no matching EGL GLES2 config found"))?;

        let ctx_attribs = [egl::CONTEXT_MAJOR_VERSION, 2, egl::NONE];
        let context = self
            .egl
            .create_context(self.display, config, None, &ctx_attribs)
            .map_err(|err| PortError::new("dmabuf", format!("eglCreateContext failed: {err}")))?;
        self.context = Some(context);

        if !surfaceless {
            let pbuf_attribs = [egl::WIDTH, 1, egl::HEIGHT, 1, egl::NONE];
            let surf = self
                .egl
                .create_pbuffer_surface(self.display, config, &pbuf_attribs)
                .map_err(|err| {
                    PortError::new("dmabuf", format!("eglCreatePbufferSurface failed: {err}"))
                })?;
            self.surface = Some(surf);
        }
        Ok(())
    }

    fn make_current(&self) -> Result<(), PortError> {
        self.egl
            .make_current(self.display, self.surface, self.surface, self.context)
            .map_err(|err| PortError::new("dmabuf", format!("eglMakeCurrent failed: {err}")))
    }
}

impl Drop for EglSession {
    fn drop(&mut self) {
        let _ = self.egl.make_current(self.display, None, None, None);
        if let Some(context) = self.context.take() {
            let _ = self.egl.destroy_context(self.display, context);
        }
        if let Some(surface) = self.surface.take() {
            let _ = self.egl.destroy_surface(self.display, surface);
        }
        let _ = self.egl.terminate(self.display);
    }
}

struct GlBlitPipeline {
    gl: glow::Context,
    program: Option<glow::Program>,
    vbo: Option<glow::Buffer>,
    src_tex: Option<glow::Texture>,
    fbo: Option<glow::Framebuffer>,
    fbo_tex: Option<glow::Texture>,
    fbo_size: (u32, u32),
}

impl GlBlitPipeline {
    /// Initializes the GLES2 fullscreen blit shader and reusable FBO/texture handles.
    ///
    /// # Safety
    ///
    /// Caller must ensure an EGL GLES2 context is current on the calling thread.
    unsafe fn try_new(egl: &egl::Instance<egl::Static>) -> Result<Self, PortError> {
        // SAFETY: Caller guarantees an active GLES2 context on the current thread.
        let gl = unsafe { create_glow_context(egl) };
        let mut pipe = Self {
            gl,
            program: None,
            vbo: None,
            src_tex: None,
            fbo: None,
            fbo_tex: None,
            fbo_size: (0, 0),
        };
        // SAFETY: Active GLES2 context is current on this thread.
        if let Err(err) = unsafe { pipe.init_objects() } {
            // SAFETY: Active GLES2 context is still current; release any partially created handles.
            unsafe { pipe.destroy_with_current_context() };
            return Err(err);
        }
        Ok(pipe)
    }

    unsafe fn init_objects(&mut self) -> Result<(), PortError> {
        // SAFETY: Caller ensures an active GLES2 context on the current thread.
        unsafe {
            let program = link_blit_program(&self.gl)?;
            self.program = Some(program);

            let vbo = self
                .gl
                .create_buffer()
                .map_err(|err| PortError::new("dmabuf", format!("glCreateBuffer: {err}")))?;
            self.vbo = Some(vbo);
            self.gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            let bytes = std::slice::from_raw_parts(
                FULLSCREEN_TRIANGLE.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&FULLSCREEN_TRIANGLE),
            );
            self.gl
                .buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes, glow::STATIC_DRAW);

            self.src_tex = Some(create_filtered_texture(
                &self.gl,
                GL_TEXTURE_EXTERNAL_OES,
                glow::LINEAR,
            )?);
            self.fbo_tex = Some(create_filtered_texture(
                &self.gl,
                glow::TEXTURE_2D,
                glow::NEAREST,
            )?);
            self.fbo =
                Some(self.gl.create_framebuffer().map_err(|err| {
                    PortError::new("dmabuf", format!("glCreateFramebuffer: {err}"))
                })?);

            self.gl.use_program(Some(program));
            if let Some(loc) = self.gl.get_uniform_location(program, "u_tex") {
                self.gl.uniform_1_i32(Some(&loc), 0);
            }
            Ok(())
        }
    }

    unsafe fn destroy_with_current_context(&mut self) {
        // SAFETY: Caller guarantees the owning GLES2 context is currently bound on this thread.
        unsafe {
            if let Some(fbo) = self.fbo.take() {
                self.gl.delete_framebuffer(fbo);
            }
            if let Some(tex) = self.fbo_tex.take() {
                self.gl.delete_texture(tex);
            }
            if let Some(tex) = self.src_tex.take() {
                self.gl.delete_texture(tex);
            }
            if let Some(vbo) = self.vbo.take() {
                self.gl.delete_buffer(vbo);
            }
            if let Some(program) = self.program.take() {
                self.gl.delete_program(program);
            }
        }
    }
}

/// Thread-affine headless EGL/GLES2 context that detiles DMA-BUF frames into linear RGBA bytes.
pub struct EglDmaBufImporter {
    // Field order matters: `pipeline` is cleaned up in `Drop` before `session` drops the context.
    pipeline: GlBlitPipeline,
    session: EglSession,
    query_modifiers_fn: Option<EglQueryDmaBufModifiersExtFn>,
    image_target_tex_fn: GlEglImageTargetTexture2dOesFn,
}

impl std::fmt::Debug for EglDmaBufImporter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EglDmaBufImporter")
            .field("fbo_size", &self.pipeline.fbo_size)
            .finish_non_exhaustive()
    }
}

impl Drop for EglDmaBufImporter {
    fn drop(&mut self) {
        if self.session.make_current().is_ok() {
            // SAFETY: `self.session.make_current()` just succeeded on the current thread.
            unsafe {
                self.pipeline.destroy_with_current_context();
            }
        }
    }
}

impl EglDmaBufImporter {
    /// Initializes a headless EGL 1.5 / GLES2 importer on the current thread (PipeWire worker).
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if EGL 1.5 is unavailable, `EGL_EXT_image_dma_buf_import` is missing,
    /// or GLES2 shader/FBO setup fails. Any partially initialized EGL/GL handles are cleaned up.
    pub fn try_new() -> Result<Self, PortError> {
        let session = EglSession::open()?;
        let image_target_tex_fn = load_image_target_tex_fn(&session.egl)?;
        let query_modifiers_fn = load_query_modifiers_fn(&session.egl, session.display);
        // SAFETY: `EglSession::open` bound the new GLES2 context current on this thread.
        let pipeline = unsafe { GlBlitPipeline::try_new(&session.egl)? };

        debug!("initialized headless EGL/GLES2 DMA-BUF importer");
        Ok(Self {
            pipeline,
            session,
            query_modifiers_fn,
            image_target_tex_fn,
        })
    }

    /// Queries supported DRM format modifiers for `fourcc`, always including `DRM_FORMAT_MOD_INVALID`.
    #[must_use]
    pub fn query_modifiers(&self, fourcc: u32) -> Vec<u64> {
        let mut modifiers = self
            .query_modifiers_fn
            .map_or_default(|func| query_modifiers_via_ext(self.session.display, fourcc, func));
        if !modifiers.contains(&DRM_FORMAT_MOD_INVALID) {
            modifiers.push(DRM_FORMAT_MOD_INVALID);
        }
        modifiers
    }

    /// Imports a PipeWire DMA-BUF into EGL, detiles and optionally downscales it on the GPU via
    /// `GL_TEXTURE_EXTERNAL_OES` (`GL_LINEAR` filtering) so `max(dst_w, dst_h) <= max_long_edge`,
    /// and reads tightly packed linear opaque `RGBA` pixels into `out_rgba`.
    ///
    /// Returns the actual `(dst_w, dst_h)` dimensions written to `out_rgba`.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if context binding, EGL image import, FBO setup, or GL readback fails.
    pub fn import_and_read_rgba_scaled(
        &mut self,
        desc: &DmaBufImageDesc<'_>,
        max_long_edge: u32,
        out_rgba: &mut Vec<u8>,
    ) -> Result<(u32, u32), PortError> {
        let attribs = build_dmabuf_image_attribs(desc)?;
        let (dst_w, dst_h) = scaled_capture_dimensions(desc.width, desc.height, max_long_edge);
        self.session.make_current()?;

        // SAFETY: `attribs` is a valid `EGL_NONE`-terminated `EGL_LINUX_DMA_BUF_EXT` list whose
        // non-negative fds come from the live dequeued PipeWire DMA-BUF buffer.
        let image = unsafe {
            self.session.egl.create_image(
                self.session.display,
                egl::Context::from_ptr(egl::NO_CONTEXT),
                EGL_LINUX_DMA_BUF_EXT,
                egl::ClientBuffer::from_ptr(ptr::null_mut()),
                &attribs,
            )
        }
        .map_err(|err| PortError::new("dmabuf", format!("eglCreateImage failed: {err}")))?;

        let read_res = self.render_and_read_image(image, dst_w, dst_h, out_rgba);
        let _ = self.session.egl.destroy_image(self.session.display, image);
        read_res.map(|()| (dst_w, dst_h))
    }

    /// Imports a PipeWire DMA-BUF at native resolution into tightly packed linear opaque `RGBA`.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if context binding, EGL image import, FBO setup, or GL readback fails.
    pub fn import_and_read_rgba(
        &mut self,
        desc: &DmaBufImageDesc<'_>,
        out_rgba: &mut Vec<u8>,
    ) -> Result<(), PortError> {
        let _ = self.import_and_read_rgba_scaled(desc, u32::MAX, out_rgba)?;
        Ok(())
    }

    fn render_and_read_image(
        &mut self,
        image: egl::Image,
        width: u32,
        height: u32,
        out_rgba: &mut Vec<u8>,
    ) -> Result<(), PortError> {
        let (w, h) = dimensions_to_i32(width, height)?;
        self.ensure_fbo_size(width, height, w, h)?;

        let byte_len = usize::try_from(width)
            .ok()
            .and_then(|uw| {
                usize::try_from(height)
                    .ok()
                    .and_then(|uh| uw.checked_mul(uh))
            })
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| PortError::new("dmabuf", "RGBA output size overflow"))?;
        out_rgba.resize(byte_len, 0);

        let gl = &self.pipeline.gl;
        // SAFETY: `self.session.make_current()` succeeded in `import_and_read_rgba_scaled`, `image`
        // is a live `EGLImage`, the FBO attachment is complete for `width x height`, and `out_rgba`
        // has exact length `width * height * 4`.
        let gl_err = unsafe {
            let _ = gl.get_error();
            gl.bind_framebuffer(glow::FRAMEBUFFER, self.pipeline.fbo);
            gl.viewport(0, 0, w, h);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(GL_TEXTURE_EXTERNAL_OES, self.pipeline.src_tex);
            (self.image_target_tex_fn)(GL_TEXTURE_EXTERNAL_OES, image.as_ptr());

            gl.use_program(self.pipeline.program);
            gl.bind_buffer(glow::ARRAY_BUFFER, self.pipeline.vbo);
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 0, 0);
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
            gl.read_pixels(
                0,
                0,
                w,
                h,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(out_rgba.as_mut_slice())),
            );
            gl.bind_texture(GL_TEXTURE_EXTERNAL_OES, None);
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            gl.get_error()
        };
        if gl_err != glow::NO_ERROR {
            return Err(PortError::new(
                "dmabuf",
                format!("GLES2 DMA-BUF readback error: 0x{gl_err:x}"),
            ));
        }
        Ok(())
    }

    fn ensure_fbo_size(
        &mut self,
        width: u32,
        height: u32,
        w: i32,
        h: i32,
    ) -> Result<(), PortError> {
        if self.pipeline.fbo_size == (width, height) {
            return Ok(());
        }
        let gl = &self.pipeline.gl;
        // SAFETY: `self.session.make_current()` succeeded and FBO/texture handles are live.
        let status = unsafe {
            gl.bind_texture(glow::TEXTURE_2D, self.pipeline.fbo_tex);
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                i32::try_from(glow::RGBA).unwrap_or(0x1908),
                w,
                h,
                0,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(None),
            );
            gl.bind_framebuffer(glow::FRAMEBUFFER, self.pipeline.fbo);
            gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                self.pipeline.fbo_tex,
                0,
            );
            let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            gl.bind_texture(glow::TEXTURE_2D, None);
            status
        };
        if status != glow::FRAMEBUFFER_COMPLETE {
            return Err(PortError::new(
                "dmabuf",
                format!("EGL FBO incomplete: 0x{status:x}"),
            ));
        }
        self.pipeline.fbo_size = (width, height);
        Ok(())
    }
}

fn dimensions_to_i32(width: u32, height: u32) -> Result<(i32, i32), PortError> {
    let w = i32::try_from(width).map_err(|_| PortError::new("dmabuf", "width exceeds i32::MAX"))?;
    let h =
        i32::try_from(height).map_err(|_| PortError::new("dmabuf", "height exceeds i32::MAX"))?;
    Ok((w, h))
}

fn open_dmabuf_egl_display(egl: &egl::Instance<egl::Static>) -> Result<egl::Display, PortError> {
    for candidate in collect_candidate_displays(egl) {
        let Ok((major, minor)) = egl.initialize(candidate) else {
            continue;
        };
        let has_egl_15 = (major, minor) >= (1, 5);
        if has_egl_15 && display_supports_extension(egl, candidate, "EGL_EXT_image_dma_buf_import")
        {
            return Ok(candidate);
        }
        let _ = egl.terminate(candidate);
    }
    Err(PortError::new(
        "dmabuf",
        "no EGL 1.5 display supporting EGL_EXT_image_dma_buf_import found",
    ))
}

fn collect_candidate_displays(egl: &egl::Instance<egl::Static>) -> Vec<egl::Display> {
    let mut displays = Vec::new();
    if client_supports_extension(egl, "EGL_MESA_platform_surfaceless") {
        // SAFETY: `EGL_DEFAULT_DISPLAY` with `EGL_PLATFORM_SURFACELESS_MESA` requires no native handle.
        if let Ok(surfaceless) = unsafe {
            egl.get_platform_display(
                EGL_PLATFORM_SURFACELESS_MESA,
                egl::DEFAULT_DISPLAY,
                &[egl::NONE as egl::Attrib],
            )
        } {
            displays.push(surfaceless);
        }
    }
    append_device_platform_displays(egl, &mut displays);
    // SAFETY: `EGL_DEFAULT_DISPLAY` is always a valid sentinel argument to `eglGetDisplay`.
    if let Some(default_dpy) = unsafe { egl.get_display(egl::DEFAULT_DISPLAY) } {
        displays.push(default_dpy);
    }
    displays
}

fn append_device_platform_displays(
    egl: &egl::Instance<egl::Static>,
    displays: &mut Vec<egl::Display>,
) {
    if !client_supports_extension(egl, "EGL_EXT_device_enumeration")
        || !client_supports_extension(egl, "EGL_EXT_platform_device")
    {
        return;
    }
    let Some(raw) = egl.get_proc_address("eglQueryDevicesEXT") else {
        return;
    };
    // SAFETY: Client extensions confirm `EGL_EXT_device_enumeration` is advertised and
    // `eglQueryDevicesEXT` matches the `extern "system"` C prototype.
    let query_devices: EglQueryDevicesExtFn =
        unsafe { std::mem::transmute::<extern "system" fn(), EglQueryDevicesExtFn>(raw) };
    let mut dev_ptrs = [ptr::null_mut::<c_void>(); 8];
    let mut count: i32 = 0;
    // SAFETY: `dev_ptrs` has capacity 8 and `count` is a valid out-pointer.
    let ok = unsafe { query_devices(8, dev_ptrs.as_mut_ptr(), &raw mut count) };
    if ok != egl::TRUE || count <= 0 {
        return;
    }
    let len = usize::try_from(count).unwrap_or(0).min(dev_ptrs.len());
    for &dev in dev_ptrs.get(..len).unwrap_or(&[]) {
        if dev.is_null() {
            continue;
        }
        // SAFETY: `dev` is a valid `EGLDeviceEXT` returned by `eglQueryDevicesEXT`.
        if let Ok(dpy) = unsafe {
            egl.get_platform_display(EGL_PLATFORM_DEVICE_EXT, dev, &[egl::NONE as egl::Attrib])
        } {
            displays.push(dpy);
        }
    }
}

fn client_supports_extension(egl: &egl::Instance<egl::Static>, ext: &str) -> bool {
    egl.query_string(None, egl::EXTENSIONS)
        .ok()
        .and_then(|cstr| cstr.to_str().ok())
        .is_some_and(|list| list.split_whitespace().any(|name| name == ext))
}

fn display_supports_extension(
    egl: &egl::Instance<egl::Static>,
    display: egl::Display,
    ext: &str,
) -> bool {
    egl.query_string(Some(display), egl::EXTENSIONS)
        .ok()
        .and_then(|cstr| cstr.to_str().ok())
        .is_some_and(|list| list.split_whitespace().any(|name| name == ext))
}

fn load_image_target_tex_fn(
    egl: &egl::Instance<egl::Static>,
) -> Result<GlEglImageTargetTexture2dOesFn, PortError> {
    let raw = egl
        .get_proc_address("glEGLImageTargetTexture2DOES")
        .ok_or_else(|| PortError::new("dmabuf", "glEGLImageTargetTexture2DOES unavailable"))?;
    // SAFETY: `glEGLImageTargetTexture2DOES` matches `extern "system" fn(GLenum, GLeglImageOES)`.
    Ok(unsafe { std::mem::transmute::<extern "system" fn(), GlEglImageTargetTexture2dOesFn>(raw) })
}

fn load_query_modifiers_fn(
    egl: &egl::Instance<egl::Static>,
    display: egl::Display,
) -> Option<EglQueryDmaBufModifiersExtFn> {
    if !display_supports_extension(egl, display, "EGL_EXT_image_dma_buf_import_modifiers") {
        return None;
    }
    let raw = egl.get_proc_address("eglQueryDmaBufModifiersEXT")?;
    // SAFETY: Display advertises `EGL_EXT_image_dma_buf_import_modifiers` and the symbol matches
    // the Khronos `extern "system"` extension signature.
    Some(unsafe { std::mem::transmute::<extern "system" fn(), EglQueryDmaBufModifiersExtFn>(raw) })
}

fn query_modifiers_via_ext(
    display: egl::Display,
    fourcc: u32,
    func: EglQueryDmaBufModifiersExtFn,
) -> Vec<u64> {
    let Ok(fmt) = i32::try_from(fourcc) else {
        return Vec::new();
    };
    let mut count: i32 = 0;
    // SAFETY: Passing null modifier buffers queries the count per `EGL_EXT_image_dma_buf_import_modifiers`.
    let ok = unsafe {
        func(
            display.as_ptr(),
            fmt,
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            &raw mut count,
        )
    };
    if ok != egl::TRUE || count <= 0 {
        return Vec::new();
    }
    let len = usize::try_from(count).unwrap_or(0);
    let mut modifiers = vec![0u64; len];
    let mut written: i32 = 0;
    // SAFETY: `modifiers` has capacity `count` and `written` is a valid out-pointer.
    let ok = unsafe {
        func(
            display.as_ptr(),
            fmt,
            count,
            modifiers.as_mut_ptr(),
            ptr::null_mut(),
            &raw mut written,
        )
    };
    if ok != egl::TRUE {
        return Vec::new();
    }
    modifiers.truncate(usize::try_from(written).unwrap_or(0));
    modifiers
}

unsafe fn create_glow_context(egl: &egl::Instance<egl::Static>) -> glow::Context {
    // SAFETY: Caller guarantees an EGL 1.5 GLES2 context is current on this thread;
    // `eglGetProcAddress` returns valid core/extension GLES2 entrypoints or null pointers.
    unsafe {
        glow::Context::from_loader_function(|symbol| {
            CString::new(symbol)
                .ok()
                .and_then(|c| egl.get_proc_address(c.to_str().unwrap_or("")))
                .map_or(ptr::null(), |f| f as *const c_void)
        })
    }
}

unsafe fn create_filtered_texture(
    gl: &glow::Context,
    target: u32,
    filter: u32,
) -> Result<glow::Texture, PortError> {
    // SAFETY: Caller ensures an active GLES2 context on the current thread.
    unsafe {
        let tex = gl
            .create_texture()
            .map_err(|err| PortError::new("dmabuf", format!("glCreateTexture: {err}")))?;
        let filter_i32 = i32::try_from(filter).unwrap_or(0x2600);
        gl.bind_texture(target, Some(tex));
        gl.tex_parameter_i32(target, glow::TEXTURE_MIN_FILTER, filter_i32);
        gl.tex_parameter_i32(target, glow::TEXTURE_MAG_FILTER, filter_i32);
        gl.tex_parameter_i32(
            target,
            glow::TEXTURE_WRAP_S,
            i32::try_from(glow::CLAMP_TO_EDGE).unwrap_or(0x812F),
        );
        gl.tex_parameter_i32(
            target,
            glow::TEXTURE_WRAP_T,
            i32::try_from(glow::CLAMP_TO_EDGE).unwrap_or(0x812F),
        );
        gl.bind_texture(target, None);
        Ok(tex)
    }
}

unsafe fn link_blit_program(gl: &glow::Context) -> Result<glow::Program, PortError> {
    // SAFETY: Caller guarantees an active GLES2 context on the current thread.
    unsafe {
        let vs = compile_shader(gl, glow::VERTEX_SHADER, VERTEX_SHADER_SRC)?;
        let fs = match compile_shader(gl, glow::FRAGMENT_SHADER, FRAGMENT_SHADER_SRC) {
            Ok(shader) => shader,
            Err(err) => {
                gl.delete_shader(vs);
                return Err(err);
            }
        };
        let Ok(program) = gl.create_program() else {
            gl.delete_shader(vs);
            gl.delete_shader(fs);
            return Err(PortError::new("dmabuf", "glCreateProgram failed"));
        };
        gl.attach_shader(program, vs);
        gl.attach_shader(program, fs);
        gl.bind_attrib_location(program, 0, "a_pos");
        gl.link_program(program);
        gl.delete_shader(vs);
        gl.delete_shader(fs);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            return Err(PortError::new(
                "dmabuf",
                format!("GLES program link: {log}"),
            ));
        }
        Ok(program)
    }
}

unsafe fn compile_shader(
    gl: &glow::Context,
    kind: u32,
    src: &str,
) -> Result<glow::Shader, PortError> {
    // SAFETY: Caller guarantees an active GLES2 context on the current thread.
    unsafe {
        let shader = gl
            .create_shader(kind)
            .map_err(|err| PortError::new("dmabuf", format!("glCreateShader: {err}")))?;
        gl.shader_source(shader, src);
        gl.compile_shader(shader);
        if !gl.get_shader_compile_status(shader) {
            let log = gl.get_shader_info_log(shader);
            gl.delete_shader(shader);
            return Err(PortError::new(
                "dmabuf",
                format!("GLES shader compile: {log}"),
            ));
        }
        Ok(shader)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_dmabuf_attribs_with_explicit_64bit_modifier_and_no_preserved_flag() {
        let modifier = 0x0300_0000_0060_6010_u64;
        let planes = [DmaBufPlane {
            fd: 7,
            offset: 0,
            stride: 7680,
        }];
        let desc = DmaBufImageDesc {
            width: 1920,
            height: 1080,
            fourcc: DRM_FORMAT_XRGB8888,
            modifier,
            planes: &planes,
        };
        let attribs = build_dmabuf_image_attribs(&desc).expect("valid attribs");

        assert_eq!(attribs.last().copied(), Some(egl::NONE as egl::Attrib));
        // `EGL_IMAGE_PRESERVED_KHR` (0x30D2) is forbidden on `EGL_LINUX_DMA_BUF_EXT`.
        assert!(!attribs.contains(&0x30D2));
        assert!(attribs.contains(&PLANE_ATTRS[0].mod_lo));
        assert!(attribs.contains(&PLANE_ATTRS[0].mod_hi));
        assert!(attribs.contains(&0x0060_6010_usize));
        assert!(attribs.contains(&0x0300_0000_usize));
    }

    #[test]
    fn omits_modifier_attribs_when_modifier_is_invalid() {
        let planes = [DmaBufPlane {
            fd: 9,
            offset: 64,
            stride: 3840,
        }];
        let desc = DmaBufImageDesc {
            width: 960,
            height: 540,
            fourcc: DRM_FORMAT_ARGB8888,
            modifier: DRM_FORMAT_MOD_INVALID,
            planes: &planes,
        };
        let attribs = build_dmabuf_image_attribs(&desc).expect("valid attribs");

        assert!(!attribs.contains(&PLANE_ATTRS[0].mod_lo));
        assert!(!attribs.contains(&PLANE_ATTRS[0].mod_hi));
    }

    #[test]
    fn rejects_empty_planes_or_negative_fd() {
        let empty = DmaBufImageDesc {
            width: 100,
            height: 100,
            fourcc: DRM_FORMAT_XRGB8888,
            modifier: DRM_FORMAT_MOD_INVALID,
            planes: &[],
        };
        assert!(build_dmabuf_image_attribs(&empty).is_err());

        let bad_fd = [DmaBufPlane {
            fd: -1,
            offset: 0,
            stride: 400,
        }];
        let neg = DmaBufImageDesc {
            width: 100,
            height: 100,
            fourcc: DRM_FORMAT_XRGB8888,
            modifier: DRM_FORMAT_MOD_INVALID,
            planes: &bad_fd,
        };
        assert!(build_dmabuf_image_attribs(&neg).is_err());
    }
}

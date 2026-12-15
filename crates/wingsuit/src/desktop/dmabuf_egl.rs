//! Headless EGL/GLES2 importer for PipeWire `SPA_DATA_DmaBuf` frames.
//!
//! Isolates all GPU C FFI inside this single module so the rest of the workspace remains
//! `#![deny(unsafe_code)]` (and `wingsuit-core` stays `#![forbid(unsafe_code)]`).
//!
//! Uses `libglvnd` (`libEGL`) + `glow` (`GLES 2.0`) with `GL_TEXTURE_EXTERNAL_OES` so hardware
//! drivers (NVIDIA block-linear, AMD DCC, Intel CCS, Mesa) detile arbitrary DRM modifiers into
//! tightly packed linear RGBA pixels in RAM.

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

use crate::desktop::frame_encode::RawPixelFormat;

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
const EGL_IMAGE_PRESERVED_KHR: egl::Attrib = 0x30D2;
const GL_TEXTURE_EXTERNAL_OES: u32 = 0x8D65;

const PLANE_ATTRS: [(
    egl::Attrib,
    egl::Attrib,
    egl::Attrib,
    egl::Attrib,
    egl::Attrib,
); 4] = [
    (0x3272, 0x3273, 0x3274, 0x3443, 0x3444),
    (0x3275, 0x3276, 0x3277, 0x3445, 0x3446),
    (0x3278, 0x3279, 0x327A, 0x3447, 0x3448),
    (0x3440, 0x3441, 0x3442, 0x3449, 0x344A),
];

const VERTEX_SHADER_SRC: &str = r"#version 100
attribute vec2 a_pos;
varying vec2 v_uv;
void main() {
    v_uv = (a_pos + 1.0) * 0.5;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
";

const FRAGMENT_SHADER_SRC: &str = r"#version 100
#extension GL_OES_EGL_image_external : require
precision mediump float;
varying vec2 v_uv;
uniform samplerExternalOES u_tex;
void main() {
    gl_FragColor = texture2D(u_tex, v_uv);
}
";

// Fullscreen triangle covering [-1, 1] NDC; maps NDC (-1, -1) -> UV (0, 0) so GL `glReadPixels`
// row 0 matches top-of-screen row 0 without a CPU vertical flip.
const FULLSCREEN_TRIANGLE: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];

type EglQueryDevicesExtFn = unsafe extern "C" fn(i32, *mut *mut c_void, *mut i32) -> egl::Boolean;
type EglQueryDmaBufModifiersExtFn = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    *mut u64,
    *mut egl::Boolean,
    *mut i32,
) -> egl::Boolean;
type GlEglImageTargetTexture2dOesFn = unsafe extern "C" fn(u32, *mut c_void);

/// One plane of an incoming PipeWire `SPA_DATA_DmaBuf` frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaBufPlane {
    pub fd: RawFd,
    pub offset: u32,
    pub stride: u32,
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

/// Builds the `EGL_LINUX_DMA_BUF_EXT` attribute list for `eglCreateImage`.
///
/// # Errors
///
/// Returns [`PortError`] if dimensions are zero, plane count is outside `1..=4`, or any integer
/// conversion overflows `EGLAttrib`.
pub fn build_dmabuf_image_attribs(
    width: u32,
    height: u32,
    fourcc: u32,
    modifier: u64,
    planes: &[DmaBufPlane],
) -> Result<Vec<egl::Attrib>, PortError> {
    if width == 0 || height == 0 {
        return Err(PortError::new("dmabuf", "zero DMA-BUF dimensions"));
    }
    if planes.is_empty() || planes.len() > PLANE_ATTRS.len() {
        return Err(PortError::new(
            "dmabuf",
            format!("unsupported DMA-BUF plane count: {}", planes.len()),
        ));
    }

    let mut attribs = vec![
        egl::WIDTH as egl::Attrib,
        usize::try_from(width).map_err(|_| PortError::new("dmabuf", "width overflow"))?,
        egl::HEIGHT as egl::Attrib,
        usize::try_from(height).map_err(|_| PortError::new("dmabuf", "height overflow"))?,
        EGL_LINUX_DRM_FOURCC_EXT,
        usize::try_from(fourcc).map_err(|_| PortError::new("dmabuf", "fourcc overflow"))?,
        EGL_IMAGE_PRESERVED_KHR,
        egl::TRUE as egl::Attrib,
    ];
    append_plane_attribs(&mut attribs, planes, modifier)?;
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

    for (plane, &(fd_key, off_key, pitch_key, lo_key, hi_key)) in
        planes.iter().zip(PLANE_ATTRS.iter())
    {
        let fd = usize::try_from(plane.fd)
            .map_err(|_| PortError::new("dmabuf", "negative DMA-BUF fd"))?;
        let offset = usize::try_from(plane.offset)
            .map_err(|_| PortError::new("dmabuf", "plane offset overflow"))?;
        let stride = usize::try_from(plane.stride)
            .map_err(|_| PortError::new("dmabuf", "plane stride overflow"))?;
        attribs.extend_from_slice(&[fd_key, fd, off_key, offset, pitch_key, stride]);
        if explicit_mod {
            attribs.extend_from_slice(&[lo_key, mod_lo, hi_key, mod_hi]);
        }
    }
    Ok(())
}

/// Thread-affine headless EGL/GLES2 context that detiles DMA-BUF frames into linear RGBA bytes.
pub struct EglDmaBufImporter {
    egl: egl::Instance<egl::Static>,
    display: egl::Display,
    context: egl::Context,
    surface: Option<egl::Surface>,
    gl: glow::Context,
    program: glow::Program,
    vbo: glow::Buffer,
    src_tex: glow::Texture,
    fbo: glow::Framebuffer,
    fbo_tex: glow::Texture,
    fbo_size: (u32, u32),
    query_modifiers_fn: Option<EglQueryDmaBufModifiersExtFn>,
    image_target_tex_fn: GlEglImageTargetTexture2dOesFn,
}

impl std::fmt::Debug for EglDmaBufImporter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EglDmaBufImporter")
            .field("fbo_size", &self.fbo_size)
            .finish_non_exhaustive()
    }
}

impl Drop for EglDmaBufImporter {
    fn drop(&mut self) {
        let _ = self
            .egl
            .make_current(self.display, self.surface, self.surface, Some(self.context));
        // SAFETY: `self.context` is current on the owning PipeWire thread and all handles belong to it.
        unsafe {
            self.gl.delete_framebuffer(self.fbo);
            self.gl.delete_texture(self.fbo_tex);
            self.gl.delete_texture(self.src_tex);
            self.gl.delete_buffer(self.vbo);
            self.gl.delete_program(self.program);
        }
        let _ = self.egl.make_current(self.display, None, None, None);
        let _ = self.egl.destroy_context(self.display, self.context);
        if let Some(surface) = self.surface {
            let _ = self.egl.destroy_surface(self.display, surface);
        }
        let _ = self.egl.terminate(self.display);
    }
}

impl EglDmaBufImporter {
    /// Initializes a headless EGL/GLES2 context on the current thread (the PipeWire worker thread).
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if EGL is unavailable, `EGL_EXT_image_dma_buf_import` is missing,
    /// or GLES2 shader/FBO setup fails.
    pub fn try_new() -> Result<Self, PortError> {
        let egl = egl::Instance::new(egl::Static);
        let display = open_dmabuf_egl_display(&egl)?;
        let (context, surface) = create_gles2_context(&egl, display)?;
        egl.make_current(display, surface, surface, Some(context))
            .map_err(|err| PortError::new("dmabuf", format!("eglMakeCurrent failed: {err}")))?;

        let image_target_tex_fn = load_image_target_tex_fn(&egl)?;
        let query_modifiers_fn = load_query_modifiers_fn(&egl, display);
        let gl = create_glow_context(&egl);
        let (program, vbo, src_tex, fbo, fbo_tex) = init_gl_pipeline(&gl)?;

        debug!("initialized headless EGL/GLES2 DMA-BUF importer");
        Ok(Self {
            egl,
            display,
            context,
            surface,
            gl,
            program,
            vbo,
            src_tex,
            fbo,
            fbo_tex,
            fbo_size: (0, 0),
            query_modifiers_fn,
            image_target_tex_fn,
        })
    }

    /// Queries supported DRM format modifiers for `fourcc`, always including `DRM_FORMAT_MOD_INVALID`.
    #[must_use]
    pub fn query_modifiers(&self, fourcc: u32) -> Vec<u64> {
        let mut modifiers = self
            .query_modifiers_fn
            .map_or_default(|func| query_modifiers_via_ext(self.display, fourcc, func));
        if !modifiers.contains(&DRM_FORMAT_MOD_INVALID) {
            modifiers.push(DRM_FORMAT_MOD_INVALID);
        }
        modifiers
    }

    /// Imports a PipeWire DMA-BUF into EGL, detiles it on the GPU via `GL_TEXTURE_EXTERNAL_OES`,
    /// and reads tightly packed linear `RGBA` pixels into `out_rgba`.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if EGL image import, FBO setup, or GL readback fails.
    pub fn import_and_read_rgba(
        &mut self,
        width: u32,
        height: u32,
        fourcc: u32,
        modifier: u64,
        planes: &[DmaBufPlane],
        out_rgba: &mut Vec<u8>,
    ) -> Result<(), PortError> {
        let attribs = build_dmabuf_image_attribs(width, height, fourcc, modifier, planes)?;
        // SAFETY: `attribs` is a valid `EGL_NONE`-terminated `EGL_LINUX_DMA_BUF_EXT` list and
        // `planes` contain open DMA-BUF fds valid for the duration of `create_image`.
        let image = unsafe {
            self.egl.create_image(
                self.display,
                egl::Context::from_ptr(egl::NO_CONTEXT),
                EGL_LINUX_DMA_BUF_EXT,
                egl::ClientBuffer::from_ptr(ptr::null_mut()),
                &attribs,
            )
        }
        .map_err(|err| PortError::new("dmabuf", format!("eglCreateImage failed: {err}")))?;

        let read_res = self.render_and_read_image(image, width, height, out_rgba);
        let _ = self.egl.destroy_image(self.display, image);
        read_res
    }

    fn render_and_read_image(
        &mut self,
        image: egl::Image,
        width: u32,
        height: u32,
        out_rgba: &mut Vec<u8>,
    ) -> Result<(), PortError> {
        self.ensure_fbo_size(width, height)?;
        let byte_len = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| PortError::new("dmabuf", "RGBA output size overflow"))?;
        out_rgba.resize(byte_len, 0);

        let w =
            i32::try_from(width).map_err(|_| PortError::new("dmabuf", "width exceeds i32::MAX"))?;
        let h = i32::try_from(height)
            .map_err(|_| PortError::new("dmabuf", "height exceeds i32::MAX"))?;

        // SAFETY: `self.context` is current, `image` is a valid `EGLImage`, `self.fbo` has a
        // complete `width x height` RGBA8 attachment, and `out_rgba` has length `width * height * 4`.
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
            self.gl.viewport(0, 0, w, h);
            self.gl.active_texture(glow::TEXTURE0);
            self.gl
                .bind_texture(GL_TEXTURE_EXTERNAL_OES, Some(self.src_tex));
            (self.image_target_tex_fn)(GL_TEXTURE_EXTERNAL_OES, image.as_ptr());

            self.gl.use_program(Some(self.program));
            self.gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
            self.gl.enable_vertex_attrib_array(0);
            self.gl
                .vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 0, 0);
            self.gl.draw_arrays(glow::TRIANGLES, 0, 3);

            self.gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
            self.gl.read_pixels(
                0,
                0,
                w,
                h,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(out_rgba.as_mut_slice())),
            );
            self.gl.bind_texture(GL_TEXTURE_EXTERNAL_OES, None);
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        Ok(())
    }

    fn ensure_fbo_size(&mut self, width: u32, height: u32) -> Result<(), PortError> {
        if self.fbo_size == (width, height) {
            return Ok(());
        }
        let w =
            i32::try_from(width).map_err(|_| PortError::new("dmabuf", "width exceeds i32::MAX"))?;
        let h = i32::try_from(height)
            .map_err(|_| PortError::new("dmabuf", "height exceeds i32::MAX"))?;

        // SAFETY: `self.context` is current and `self.fbo` / `self.fbo_tex` are valid GL handles.
        let status = unsafe {
            self.gl.bind_texture(glow::TEXTURE_2D, Some(self.fbo_tex));
            self.gl.tex_image_2d(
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
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
            self.gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(self.fbo_tex),
                0,
            );
            let status = self.gl.check_framebuffer_status(glow::FRAMEBUFFER);
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            self.gl.bind_texture(glow::TEXTURE_2D, None);
            status
        };
        if status != glow::FRAMEBUFFER_COMPLETE {
            return Err(PortError::new(
                "dmabuf",
                format!("EGL FBO incomplete: 0x{status:x}"),
            ));
        }
        self.fbo_size = (width, height);
        Ok(())
    }
}

fn open_dmabuf_egl_display(egl: &egl::Instance<egl::Static>) -> Result<egl::Display, PortError> {
    for candidate in collect_candidate_displays(egl) {
        if egl.initialize(candidate).is_err() {
            continue;
        }
        if display_supports_extension(egl, candidate, "EGL_EXT_image_dma_buf_import") {
            return Ok(candidate);
        }
        let _ = egl.terminate(candidate);
    }
    Err(PortError::new(
        "dmabuf",
        "no EGL display supporting EGL_EXT_image_dma_buf_import found",
    ))
}

fn collect_candidate_displays(egl: &egl::Instance<egl::Static>) -> Vec<egl::Display> {
    let mut displays = Vec::new();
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
    let Some(raw) = egl.get_proc_address("eglQueryDevicesEXT") else {
        return;
    };
    // SAFETY: `eglQueryDevicesEXT` matches the `EGL_EXT_device_enumeration` C prototype.
    let query_devices: EglQueryDevicesExtFn = unsafe { std::mem::transmute(raw) };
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

fn create_gles2_context(
    egl: &egl::Instance<egl::Static>,
    display: egl::Display,
) -> Result<(egl::Context, Option<egl::Surface>), PortError> {
    egl.bind_api(egl::OPENGL_ES_API)
        .map_err(|err| PortError::new("dmabuf", format!("eglBindAPI(GLES) failed: {err}")))?;

    let surfaceless = display_supports_extension(egl, display, "EGL_KHR_surfaceless_context");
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
    let config = egl
        .choose_first_config(display, &config_attribs)
        .map_err(|err| PortError::new("dmabuf", format!("eglChooseConfig failed: {err}")))?
        .ok_or_else(|| PortError::new("dmabuf", "no matching EGL GLES2 config found"))?;

    let ctx_attribs = [egl::CONTEXT_MAJOR_VERSION, 2, egl::NONE];
    let context = egl
        .create_context(display, config, None, &ctx_attribs)
        .map_err(|err| PortError::new("dmabuf", format!("eglCreateContext failed: {err}")))?;

    let surface = if surfaceless {
        None
    } else {
        let pbuf_attribs = [egl::WIDTH, 1, egl::HEIGHT, 1, egl::NONE];
        let surf = egl
            .create_pbuffer_surface(display, config, &pbuf_attribs)
            .map_err(|err| {
                PortError::new("dmabuf", format!("eglCreatePbufferSurface failed: {err}"))
            })?;
        Some(surf)
    };
    Ok((context, surface))
}

fn load_image_target_tex_fn(
    egl: &egl::Instance<egl::Static>,
) -> Result<GlEglImageTargetTexture2dOesFn, PortError> {
    let raw = egl
        .get_proc_address("glEGLImageTargetTexture2DOES")
        .ok_or_else(|| PortError::new("dmabuf", "glEGLImageTargetTexture2DOES unavailable"))?;
    // SAFETY: `glEGLImageTargetTexture2DOES` matches `void (*)(GLenum, GLeglImageOES)`.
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
    // SAFETY: `eglQueryDmaBufModifiersEXT` matches the Khronos extension C signature.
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

fn create_glow_context(egl: &egl::Instance<egl::Static>) -> glow::Context {
    // SAFETY: An EGL GLES2 context is current on this thread; `eglGetProcAddress` returns valid
    // GLES2 entrypoints or null pointers as expected by `glow::Context::from_loader_function`.
    unsafe {
        glow::Context::from_loader_function(|symbol| {
            CString::new(symbol)
                .ok()
                .and_then(|c| egl.get_proc_address(c.to_str().unwrap_or("")))
                .map_or(ptr::null(), |f| f as *const c_void)
        })
    }
}

fn init_gl_pipeline(
    gl: &glow::Context,
) -> Result<
    (
        glow::Program,
        glow::Buffer,
        glow::Texture,
        glow::Framebuffer,
        glow::Texture,
    ),
    PortError,
> {
    let program = link_blit_program(gl)?;
    // SAFETY: A valid GLES2 context is current; all handles are checked before return.
    unsafe {
        let vbo = gl
            .create_buffer()
            .map_err(|err| PortError::new("dmabuf", format!("glCreateBuffer: {err}")))?;
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        let bytes = std::slice::from_raw_parts(
            FULLSCREEN_TRIANGLE.as_ptr().cast::<u8>(),
            std::mem::size_of_val(&FULLSCREEN_TRIANGLE),
        );
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes, glow::STATIC_DRAW);

        let src_tex = create_linear_texture(gl, GL_TEXTURE_EXTERNAL_OES)?;
        let fbo_tex = create_linear_texture(gl, glow::TEXTURE_2D)?;
        let fbo = gl
            .create_framebuffer()
            .map_err(|err| PortError::new("dmabuf", format!("glCreateFramebuffer: {err}")))?;

        gl.use_program(Some(program));
        if let Some(loc) = gl.get_uniform_location(program, "u_tex") {
            gl.uniform_1_i32(Some(&loc), 0);
        }
        Ok((program, vbo, src_tex, fbo, fbo_tex))
    }
}

unsafe fn create_linear_texture(
    gl: &glow::Context,
    target: u32,
) -> Result<glow::Texture, PortError> {
    // SAFETY: Caller ensures an active GLES2 context on the current thread.
    unsafe {
        let tex = gl
            .create_texture()
            .map_err(|err| PortError::new("dmabuf", format!("glCreateTexture: {err}")))?;
        gl.bind_texture(target, Some(tex));
        gl.tex_parameter_i32(
            target,
            glow::TEXTURE_MIN_FILTER,
            i32::try_from(glow::NEAREST).unwrap_or(0x2600),
        );
        gl.tex_parameter_i32(
            target,
            glow::TEXTURE_MAG_FILTER,
            i32::try_from(glow::NEAREST).unwrap_or(0x2600),
        );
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

fn link_blit_program(gl: &glow::Context) -> Result<glow::Program, PortError> {
    let vs = compile_shader(gl, glow::VERTEX_SHADER, VERTEX_SHADER_SRC)?;
    let fs = compile_shader(gl, glow::FRAGMENT_SHADER, FRAGMENT_SHADER_SRC)?;
    // SAFETY: `vs` and `fs` are valid compiled shaders in the active GLES2 context.
    unsafe {
        let program = gl
            .create_program()
            .map_err(|err| PortError::new("dmabuf", format!("glCreateProgram: {err}")))?;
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

fn compile_shader(gl: &glow::Context, kind: u32, src: &str) -> Result<glow::Shader, PortError> {
    // SAFETY: An active GLES2 context is current on this thread.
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
    fn builds_dmabuf_attribs_with_explicit_64bit_modifier() {
        let modifier = 0x0300_0000_0060_6010_u64;
        let planes = [DmaBufPlane {
            fd: 7,
            offset: 0,
            stride: 7680,
        }];
        let attribs =
            build_dmabuf_image_attribs(1920, 1080, DRM_FORMAT_XRGB8888, modifier, &planes)
                .expect("valid attribs");

        assert_eq!(attribs.last().copied(), Some(egl::NONE as egl::Attrib));
        assert!(attribs.contains(&0x3443));
        assert!(attribs.contains(&0x3444));
        assert!(attribs.contains(&(0x0060_6010_usize)));
        assert!(attribs.contains(&(0x0300_0000_usize)));
    }

    #[test]
    fn omits_modifier_attribs_when_modifier_is_invalid() {
        let planes = [DmaBufPlane {
            fd: 9,
            offset: 64,
            stride: 3840,
        }];
        let attribs = build_dmabuf_image_attribs(
            960,
            540,
            DRM_FORMAT_ARGB8888,
            DRM_FORMAT_MOD_INVALID,
            &planes,
        )
        .expect("valid attribs");

        assert!(!attribs.contains(&0x3443));
        assert!(!attribs.contains(&0x3444));
    }

    #[test]
    fn rejects_empty_or_excessive_planes() {
        assert!(
            build_dmabuf_image_attribs(100, 100, DRM_FORMAT_XRGB8888, DRM_FORMAT_MOD_INVALID, &[])
                .is_err()
        );
    }
}

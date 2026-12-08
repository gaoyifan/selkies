//! Convert compositor DMA buffers to BT.709 NV12 in a buffer exported by Venus.

use std::ffi::{CStr, c_char};
use std::os::fd::OwnedFd;
use std::sync::Arc;

use smithay::backend::allocator::{
    Fourcc, Modifier,
    dmabuf::{Dmabuf, DmabufFlags},
};
use smithay::backend::egl::{
    EGLContext, EGLDisplay,
    context::{GlAttributes, PixelFormatRequirements},
    ffi::egl,
};
use smithay::backend::renderer::gles::ffi;

const VERTEX: &CStr = c"#version 300 es
out vec2 uv;
void main() {
    uv = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}";

const FRAGMENT: &CStr = c"#version 300 es
#extension GL_EXT_YUV_target : require
precision highp float;
in vec2 uv;
uniform sampler2D rgb_frame;
uniform bool flip_y;
layout(yuv) out vec4 color;
void main() {
    vec3 rgb = texture(rgb_frame, vec2(uv.x, flip_y ? 1.0 - uv.y : uv.y)).rgb;
    float y = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
    float u = (rgb.b - y) / 1.8556;
    float v = (rgb.r - y) / 1.5748;
    color = vec4((16.0 + 219.0 * y) / 255.0,
                 (128.0 + 224.0 * u) / 255.0,
                 (128.0 + 224.0 * v) / 255.0, 1.0);
}";

/// A private GLES context and NV12 framebuffer for a Venus output queue slot.
/// The context is unbound after each use so the encoder can be retired on another thread.
pub(super) struct VenusGpuInput {
    context: EGLContext,
    gl: ffi::Gles2,
    framebuffer: u32,
    source_texture: u32,
    program: u32,
    flip_y: i32,
    size: (i32, i32),
}

impl VenusGpuInput {
    /// Import the encoder's two NV12 planes, which share one fd and have padded luma rows.
    pub(super) fn new(
        display: &EGLDisplay,
        fd: OwnedFd,
        size: (i32, i32),
        stride: u32,
        plane_height: u32,
    ) -> Result<Self, String> {
        let fd = Arc::new(fd);
        let mut buffer = Dmabuf::builder(
            (size.0, plane_height as i32),
            Fourcc::Nv12,
            Modifier::Linear,
            DmabufFlags::empty(),
        );
        buffer.add_plane(Arc::clone(&fd), 0, stride);
        buffer.add_plane(fd, stride * plane_height, stride);
        let buffer = buffer.build().ok_or("invalid Venus NV12 buffer")?;
        let context = EGLContext::new_with_config(
            display,
            GlAttributes {
                version: (3, 0),
                profile: None,
                debug: false,
                vsync: false,
            },
            PixelFormatRequirements::_8_bit(),
        )
        .map_err(|e| format!("creating a Venus EGL context: {e}"))?;
        let (gl, framebuffer, source_texture, program, flip_y) = in_context(&context, || {
            // SAFETY: The newly created context is current on this thread. All its GL resources
            // are private to this encoder and are reclaimed with the context.
            unsafe {
                let gl =
                    ffi::Gles2::load_with(|name| smithay::backend::egl::get_proc_address(name));
                let program = compile_program(&gl)?;
                let mut framebuffer = 0;
                let mut textures = [0; 2];
                gl.GenTextures(2, textures.as_mut_ptr());
                gl.GenFramebuffers(1, &mut framebuffer);
                gl.BindFramebuffer(ffi::FRAMEBUFFER, framebuffer);
                bind_image(
                    &gl,
                    display,
                    ffi::TEXTURE_EXTERNAL_OES,
                    textures[0],
                    &buffer,
                )?;
                gl.FramebufferTexture2D(
                    ffi::FRAMEBUFFER,
                    ffi::COLOR_ATTACHMENT0,
                    ffi::TEXTURE_EXTERNAL_OES,
                    textures[0],
                    0,
                );
                if gl.CheckFramebufferStatus(ffi::FRAMEBUFFER) != ffi::FRAMEBUFFER_COMPLETE {
                    return Err("Adreno cannot render to the Venus NV12 buffer".into());
                }
                gl.BindTexture(ffi::TEXTURE_2D, textures[1]);
                for parameter in [ffi::TEXTURE_MIN_FILTER, ffi::TEXTURE_MAG_FILTER] {
                    gl.TexParameteri(ffi::TEXTURE_2D, parameter, ffi::NEAREST as i32);
                }
                for parameter in [ffi::TEXTURE_WRAP_S, ffi::TEXTURE_WRAP_T] {
                    gl.TexParameteri(ffi::TEXTURE_2D, parameter, ffi::CLAMP_TO_EDGE as i32);
                }
                let flip_y = gl.GetUniformLocation(program, c"flip_y".as_ptr());
                Ok((gl, framebuffer, textures[1], program, flip_y))
            }
        })?;
        Ok(Self {
            context,
            gl,
            framebuffer,
            source_texture,
            program,
            flip_y,
            size,
        })
    }

    /// Convert one RGB buffer and wait for its GPU writes before queuing the buffer to Venus.
    pub(super) fn convert(&mut self, source: &Dmabuf) -> Result<(), String> {
        let gl = &self.gl;
        in_context(&self.context, || {
            // SAFETY: Our context is current and the caller holds the compositor buffer until
            // the GPU fence and the encode both complete.
            unsafe {
                bind_image(
                    gl,
                    self.context.display(),
                    ffi::TEXTURE_2D,
                    self.source_texture,
                    source,
                )?;
                gl.BindFramebuffer(ffi::FRAMEBUFFER, self.framebuffer);
                gl.Viewport(0, 0, self.size.0, self.size.1);
                gl.UseProgram(self.program);
                gl.Uniform1i(self.flip_y, i32::from(source.y_inverted()));
                gl.DrawArrays(ffi::TRIANGLES, 0, 3);
                let error = gl.GetError();
                if error != ffi::NO_ERROR {
                    return Err(format!(
                        "Venus GPU conversion failed with GL error {error:#x}"
                    ));
                }
                let fence = gl.FenceSync(ffi::SYNC_GPU_COMMANDS_COMPLETE, 0);
                if fence.is_null() {
                    return Err("creating the Venus GPU fence failed".into());
                }
                let ready = gl.ClientWaitSync(fence, ffi::SYNC_FLUSH_COMMANDS_BIT, 500_000_000);
                gl.DeleteSync(fence);
                if !matches!(ready, ffi::ALREADY_SIGNALED | ffi::CONDITION_SATISFIED) {
                    return Err("the Venus GPU conversion fence did not signal".into());
                }
                Ok(())
            }
        })
    }
}

/// Use a context exclusively on this thread and release it even when a GL operation fails.
fn in_context<T>(
    context: &EGLContext,
    run: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    // SAFETY: The caller owns this context and every prior use unbound it before returning.
    unsafe { context.make_current() }.map_err(|e| format!("binding the Venus EGL context: {e}"))?;
    let result = run();
    context
        .unbind()
        .map_err(|e| format!("unbinding the Venus EGL context: {e}"))?;
    result
}

/// Import one DMA buffer into the specified texture, which retains the image's storage.
///
/// # Safety
/// The current context must belong to `display` and own `texture`.
unsafe fn bind_image(
    gl: &ffi::Gles2,
    display: &EGLDisplay,
    target: u32,
    texture: u32,
    buffer: &Dmabuf,
) -> Result<(), String> {
    let image = display
        .create_image_from_dmabuf(buffer)
        .map_err(|e| format!("importing a Venus DMA buffer: {e}"))?;
    unsafe {
        gl.BindTexture(target, texture);
        gl.EGLImageTargetTexture2DOES(target, image);
        egl::DestroyImageKHR(**display.get_display_handle(), image);
        let error = gl.GetError();
        if error != ffi::NO_ERROR {
            return Err(format!("binding a Venus DMA buffer: GL error {error:#x}"));
        }
    }
    Ok(())
}

/// Build the RGB-to-NV12 program. A driver without GL_EXT_YUV_target rejects the shader.
///
/// # Safety
/// A GLES context whose entry points are in `gl` must be current.
unsafe fn compile_program(gl: &ffi::Gles2) -> Result<u32, String> {
    unsafe {
        let program = gl.CreateProgram();
        let mut ok = 0;
        for (kind, source) in [
            (ffi::VERTEX_SHADER, VERTEX),
            (ffi::FRAGMENT_SHADER, FRAGMENT),
        ] {
            let shader = gl.CreateShader(kind);
            gl.ShaderSource(shader, 1, &source.as_ptr(), std::ptr::null());
            gl.CompileShader(shader);
            gl.GetShaderiv(shader, ffi::COMPILE_STATUS, &mut ok);
            if ok == 0 {
                let mut log = [0 as c_char; 512];
                gl.GetShaderInfoLog(
                    shader,
                    log.len() as i32,
                    std::ptr::null_mut(),
                    log.as_mut_ptr(),
                );
                return Err(format!(
                    "compiling the Venus shader: {}",
                    CStr::from_ptr(log.as_ptr()).to_string_lossy()
                ));
            }
            gl.AttachShader(program, shader);
            gl.DeleteShader(shader);
        }
        gl.LinkProgram(program);
        gl.GetProgramiv(program, ffi::LINK_STATUS, &mut ok);
        if ok == 0 {
            return Err("linking the Venus shader failed".into());
        }
        Ok(program)
    }
}

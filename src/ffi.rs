#![allow(unsafe_code)]

use std::ffi::CStr;
use std::os::raw::c_char;
use std::ptr::NonNull;
use std::slice;

use crate::{ComputeBackend, HardwareCaps, NeuralError};

pub const NN_OK: i32 = 0;
pub const NN_ERR_NULL_PTR: i32 = -1;
pub const NN_ERR_INVALID_DIM: i32 = -2;
pub const NN_ERR_BACKEND_UNAVAILABLE: i32 = -3;

#[repr(C)]
pub struct NnLayerDesc {
    pub weights: *const f32,
    pub bias: *const f32,
    pub in_dim: usize,
    pub out_dim: usize,
    pub activation: i32,
}

#[repr(C)]
pub struct NnHardwareCaps {
    pub has_accelerate: u8,
    pub has_apple_gpu: u8,
    pub hardware_threads: u32,
    pub page_size: usize,
    pub gpu_name: [c_char; 128],
}

unsafe extern "C" {
    fn nn_hardware_caps(out_caps: *mut NnHardwareCaps) -> i32;
    fn nn_alloc_aligned(byte_len: usize) -> *mut std::ffi::c_void;
    fn nn_free_aligned(ptr: *mut std::ffi::c_void);

    fn nn_linear_forward_f32(
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        y: *mut f32,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        activation: i32,
        backend: i32,
    ) -> i32;

    fn nn_activation_inplace_f32(data: *mut f32, len: usize, activation: i32) -> i32;

    fn nn_softmax_rows_f32(input: *const f32, output: *mut f32, rows: usize, cols: usize) -> i32;

    fn nn_mlp_forward_f32(
        input: *const f32,
        output: *mut f32,
        batch: usize,
        layers: *const NnLayerDesc,
        num_layers: usize,
        backend: i32,
    ) -> i32;

    fn nn_linear_backward_f32(
        x: *const f32,
        w: *const f32,
        dy: *const f32,
        dx: *mut f32,
        dw: *mut f32,
        db: *mut f32,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> i32;
    fn nn_activation_backward_f32(
        pre_act: *const f32,
        dy: *const f32,
        dz: *mut f32,
        len: usize,
        activation: i32,
    ) -> i32;

    fn nn_sgd_update_f32(param: *mut f32, grad: *const f32, len: usize, lr: f32) -> i32;
}

pub fn map_status(code: i32) -> Result<(), NeuralError> {
    match code {
        NN_OK => Ok(()),
        NN_ERR_NULL_PTR => Err(NeuralError::NullPointer),
        NN_ERR_INVALID_DIM => Err(NeuralError::InvalidDimension(
            "C++ engine rejected invalid dimensions".to_string(),
        )),
        NN_ERR_BACKEND_UNAVAILABLE => Err(NeuralError::BackendUnavailable),
        _ => Err(NeuralError::InternalError(code)),
    }
}

pub fn query_hardware_caps() -> Result<HardwareCaps, NeuralError> {
    let mut raw = NnHardwareCaps {
        has_accelerate: 0,
        has_apple_gpu: 0,
        hardware_threads: 1,
        page_size: 4096,
        gpu_name: [0; 128],
    };
    let rc = unsafe { nn_hardware_caps(&mut raw) };
    map_status(rc)?;
    let gpu_name = unsafe { CStr::from_ptr(raw.gpu_name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Ok(HardwareCaps {
        has_accelerate: raw.has_accelerate != 0,
        has_apple_gpu: raw.has_apple_gpu != 0,
        hardware_threads: raw.hardware_threads,
        page_size: raw.page_size,
        gpu_name,
    })
}

/// Page-aligned memory owned by Rust and directly shareable zero-copy with C++ AMX and Metal GPU.
pub struct AlignedFloatStorage {
    ptr: NonNull<f32>,
    len: usize,
}

impl AlignedFloatStorage {
    pub fn zeroed(len: usize) -> Result<Self, NeuralError> {
        if len == 0 {
            return Err(NeuralError::InvalidDimension(
                "UnifiedBuffer length must be > 0".to_string(),
            ));
        }
        let byte_len = len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| NeuralError::InvalidDimension("buffer byte size overflow".to_string()))?;
        let raw = unsafe { nn_alloc_aligned(byte_len) };
        let ptr = NonNull::new(raw.cast::<f32>()).ok_or(NeuralError::AllocationFailed)?;
        Ok(Self { ptr, len })
    }

    pub fn as_slice(&self) -> &[f32] {
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedFloatStorage {
    fn drop(&mut self) {
        unsafe { nn_free_aligned(self.ptr.as_ptr().cast()) };
    }
}

// Safe because `AlignedFloatStorage` uniquely owns its heap allocation and all access goes through `&self`/`&mut self`.
unsafe impl Send for AlignedFloatStorage {}
unsafe impl Sync for AlignedFloatStorage {}

#[allow(clippy::too_many_arguments)]
pub fn linear_forward(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    y: &mut [f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    activation: i32,
    backend: ComputeBackend,
) -> Result<(), NeuralError> {
    let bias_ptr = bias.map_or(std::ptr::null(), <[f32]>::as_ptr);
    let rc = unsafe {
        nn_linear_forward_f32(
            x.as_ptr(),
            w.as_ptr(),
            bias_ptr,
            y.as_mut_ptr(),
            batch,
            in_dim,
            out_dim,
            activation,
            backend.as_ffi(),
        )
    };
    map_status(rc)
}

pub fn activation_inplace(data: &mut [f32], activation: i32) -> Result<(), NeuralError> {
    let rc = unsafe { nn_activation_inplace_f32(data.as_mut_ptr(), data.len(), activation) };
    map_status(rc)
}

pub fn softmax_rows(
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<(), NeuralError> {
    let rc = unsafe { nn_softmax_rows_f32(input.as_ptr(), output.as_mut_ptr(), rows, cols) };
    map_status(rc)
}

pub fn mlp_forward(
    input: &[f32],
    output: &mut [f32],
    batch: usize,
    layers: &[NnLayerDesc],
    backend: ComputeBackend,
) -> Result<(), NeuralError> {
    let rc = unsafe {
        nn_mlp_forward_f32(
            input.as_ptr(),
            output.as_mut_ptr(),
            batch,
            layers.as_ptr(),
            layers.len(),
            backend.as_ffi(),
        )
    };
    map_status(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn linear_backward(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    dx: Option<&mut [f32]>,
    dw: Option<&mut [f32]>,
    db: Option<&mut [f32]>,
    batch: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<(), NeuralError> {
    let dx_ptr = dx.map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr);
    let dw_ptr = dw.map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr);
    let db_ptr = db.map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr);
    let rc = unsafe {
        nn_linear_backward_f32(
            x.as_ptr(),
            w.as_ptr(),
            dy.as_ptr(),
            dx_ptr,
            dw_ptr,
            db_ptr,
            batch,
            in_dim,
            out_dim,
        )
    };
    map_status(rc)
}

pub fn sgd_update(param: &mut [f32], grad: &[f32], lr: f32) -> Result<(), NeuralError> {
    let rc = unsafe { nn_sgd_update_f32(param.as_mut_ptr(), grad.as_ptr(), param.len(), lr) };
    map_status(rc)
}
pub fn activation_backward(
    pre_act: &[f32],
    dy: &[f32],
    dz: &mut [f32],
    activation: i32,
) -> Result<(), NeuralError> {
    let rc = unsafe {
        nn_activation_backward_f32(
            pre_act.as_ptr(),
            dy.as_ptr(),
            dz.as_mut_ptr(),
            pre_act.len(),
            activation,
        )
    };
    map_status(rc)
}
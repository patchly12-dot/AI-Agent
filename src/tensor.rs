use std::ops::{Deref, DerefMut};

use crate::NeuralError;
use crate::ffi::AlignedFloatStorage;

fn checked_len(rows: usize, cols: usize) -> Result<usize, NeuralError> {
    if rows == 0 || cols == 0 {
        return Err(NeuralError::InvalidDimension(format!(
            "tensor dimensions must be > 0, got [{rows}, {cols}]"
        )));
    }
    rows.checked_mul(cols)
        .ok_or_else(|| NeuralError::InvalidDimension(format!("shape [{rows}, {cols}] overflows")))
}

/// Borrowed zero-copy 2D row-major view over a contiguous 1D slice.
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    data: &'a [f32],
    rows: usize,
    cols: usize,
}

impl<'a> TensorView<'a> {
    pub fn from_slice(data: &'a [f32], rows: usize, cols: usize) -> Result<Self, NeuralError> {
        let expected = checked_len(rows, cols)?;
        if data.len() != expected {
            return Err(NeuralError::InvalidDimension(format!(
                "slice length {} does not match shape [{rows}, {cols}]",
                data.len()
            )));
        }
        Ok(Self { data, rows, cols })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn as_slice(&self) -> &'a [f32] {
        self.data
    }
}

/// Borrowed mutable zero-copy 2D row-major view over a contiguous 1D slice.
#[derive(Debug)]
pub struct TensorViewMut<'a> {
    data: &'a mut [f32],
    rows: usize,
    cols: usize,
}

impl<'a> TensorViewMut<'a> {
    pub fn from_slice(data: &'a mut [f32], rows: usize, cols: usize) -> Result<Self, NeuralError> {
        let expected = checked_len(rows, cols)?;
        if data.len() != expected {
            return Err(NeuralError::InvalidDimension(format!(
                "mutable slice length {} does not match shape [{rows}, {cols}]",
                data.len()
            )));
        }
        Ok(Self { data, rows, cols })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn as_slice(&self) -> &[f32] {
        self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        self.data
    }
}

/// Owned contiguous 2D row-major tensor backed by a flat `Vec<f32>`.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor2D {
    data: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Tensor2D {
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, NeuralError> {
        let len = checked_len(rows, cols)?;
        Ok(Self {
            data: vec![0.0; len],
            rows,
            cols,
        })
    }

    pub fn from_vec(data: Vec<f32>, rows: usize, cols: usize) -> Result<Self, NeuralError> {
        let expected = checked_len(rows, cols)?;
        if data.len() != expected {
            return Err(NeuralError::InvalidDimension(format!(
                "vec length {} does not match shape [{rows}, {cols}]",
                data.len()
            )));
        }
        Ok(Self { data, rows, cols })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn view(&self) -> TensorView<'_> {
        TensorView {
            data: &self.data,
            rows: self.rows,
            cols: self.cols,
        }
    }

    pub fn view_mut(&mut self) -> TensorViewMut<'_> {
        TensorViewMut {
            data: &mut self.data,
            rows: self.rows,
            cols: self.cols,
        }
    }
}

/// Page-aligned 2D tensor for true hardware zero-copy across Rust, C++ AMX, and Apple Metal GPU.
pub struct UnifiedTensor2D {
    storage: AlignedFloatStorage,
    rows: usize,
    cols: usize,
}

impl UnifiedTensor2D {
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, NeuralError> {
        let len = checked_len(rows, cols)?;
        let storage = AlignedFloatStorage::zeroed(len)?;
        Ok(Self {
            storage,
            rows,
            cols,
        })
    }

    pub fn from_slice(src: &[f32], rows: usize, cols: usize) -> Result<Self, NeuralError> {
        let mut tensor = Self::zeros(rows, cols)?;
        if src.len() != tensor.len() {
            return Err(NeuralError::InvalidDimension(format!(
                "source slice length {} does not match shape [{rows}, {cols}]",
                src.len()
            )));
        }
        tensor.as_mut_slice().copy_from_slice(src);
        Ok(tensor)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn as_slice(&self) -> &[f32] {
        self.storage.as_slice()
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        self.storage.as_mut_slice()
    }

    pub fn view(&self) -> TensorView<'_> {
        TensorView {
            data: self.storage.as_slice(),
            rows: self.rows,
            cols: self.cols,
        }
    }

    pub fn view_mut(&mut self) -> TensorViewMut<'_> {
        TensorViewMut {
            data: self.storage.as_mut_slice(),
            rows: self.rows,
            cols: self.cols,
        }
    }
}

impl Deref for UnifiedTensor2D {
    type Target = [f32];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for UnifiedTensor2D {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

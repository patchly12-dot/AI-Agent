#![deny(unsafe_code)]

mod ffi;
pub mod rag;
mod safetensors;
pub mod tensor;
pub mod transformer;
pub mod verifier;

use std::fmt;

pub use rag::{RagIndex, RetrievedChunk};
pub use tensor::{Tensor2D, TensorView, TensorViewMut, UnifiedTensor2D};
pub use transformer::{ByteTokenizer, TransformerConfig, TransformerModel};
pub use verifier::{
    BusinessRules, CampaignMetrics, CampaignStatus, CriticLoopError, CriticSuccess, JsonField,
    JsonKind, JsonSchema, ValidationIssue, ValidationReport, VerificationError, calculate_roas,
    generate_with_critic,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Activation {
    None = 0,
    Relu = 1,
    Sigmoid = 2,
    Tanh = 3,
    Gelu = 4,
    Silu = 5,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ComputeBackend {
    /// Automatically choose Apple Metal GPU for large batches and Accelerate AMX/CPU for low latency.
    Auto = 0,
    /// Force CPU / Apple Accelerate AMX path.
    CpuAccelerate = 1,
    /// Force Apple Metal GPU compute shader path.
    AppleGpu = 2,
}

impl ComputeBackend {
    pub(crate) fn as_ffi(self) -> i32 {
        self as i32
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HardwareCaps {
    pub has_accelerate: bool,
    pub has_apple_gpu: bool,
    pub hardware_threads: u32,
    pub page_size: usize,
    pub gpu_name: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NeuralError {
    InvalidDimension(String),
    BackendUnavailable,
    NullPointer,
    AllocationFailed,
    InternalError(i32),
    Io(String),
    NumericalError,
    InvalidModelFile(String),
}

impl fmt::Display for NeuralError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension(msg) => write!(f, "invalid neural dimension: {msg}"),
            Self::BackendUnavailable => write!(f, "requested hardware backend is unavailable"),
            Self::NullPointer => write!(f, "unexpected null pointer across FFI boundary"),
            Self::AllocationFailed => write!(f, "aligned unified memory allocation failed"),
            Self::InternalError(code) => write!(f, "C++ neural engine internal error ({code})"),
            Self::Io(msg) => write!(f, "neural model I/O error: {msg}"),
            Self::NumericalError => write!(f, "neural model encountered non-finite numeric values"),
            Self::InvalidModelFile(msg) => write!(f, "invalid neural model file: {msg}"),
        }
    }
}

impl std::error::Error for NeuralError {}

/// Inspect Apple CPU/AMX & Metal GPU capabilities detected by the C++ core.
pub fn hardware_caps() -> Result<HardwareCaps, NeuralError> {
    ffi::query_hardware_caps()
}

/// Apply activation in place directly on a contiguous Rust slice (zero-copy).
pub fn activate_in_place(data: &mut [f32], activation: Activation) -> Result<(), NeuralError> {
    if data.is_empty() {
        return Err(NeuralError::InvalidDimension(
            "activation buffer must not be empty".to_string(),
        ));
    }
    ffi::activation_inplace(data, activation as i32)
}

/// Compute numerically stable row-wise softmax from `input` into `output` (zero-copy).
pub fn softmax_rows(
    input: TensorView<'_>,
    mut output: TensorViewMut<'_>,
) -> Result<(), NeuralError> {
    if input.rows() != output.rows() || input.cols() != output.cols() {
        return Err(NeuralError::InvalidDimension(format!(
            "softmax shape mismatch: input [{}, {}] vs output [{}, {}]",
            input.rows(),
            input.cols(),
            output.rows(),
            output.cols()
        )));
    }
    ffi::softmax_rows(
        input.as_slice(),
        output.as_mut_slice(),
        input.rows(),
        input.cols(),
    )
}

/// Safe Rust wrapper around a dense neural layer whose heavy math executes in C++.
pub struct LinearLayer {
    weights: UnifiedTensor2D, // [out_dim, in_dim] page-aligned for Metal GPU zero-copy
    bias: Option<UnifiedTensor2D>, // [1, out_dim] page-aligned
    activation: Activation,
}

impl LinearLayer {
    pub fn new(
        weights: UnifiedTensor2D,
        bias: Option<&[f32]>,
        activation: Activation,
    ) -> Result<Self, NeuralError> {
        let out_dim = weights.rows();
        let unified_bias = match bias {
            Some(b) => {
                if b.len() != out_dim {
                    return Err(NeuralError::InvalidDimension(format!(
                        "bias length {} must equal out_dim {}",
                        b.len(),
                        out_dim
                    )));
                }
                Some(UnifiedTensor2D::from_slice(b, 1, out_dim)?)
            }
            None => None,
        };
        Ok(Self {
            weights,
            bias: unified_bias,
            activation,
        })
    }
    pub fn from_slices(
        weights: &[f32],
        out_dim: usize,
        in_dim: usize,
        bias: Option<&[f32]>,
        activation: Activation,
    ) -> Result<Self, NeuralError> {
        let w = UnifiedTensor2D::from_slice(weights, out_dim, in_dim)?;
        Self::new(w, bias, activation)
    }

    pub fn in_dim(&self) -> usize {
        self.weights.cols()
    }

    pub fn out_dim(&self) -> usize {
        self.weights.rows()
    }

    pub fn activation(&self) -> Activation {
        self.activation
    }

    pub fn weights(&self) -> &UnifiedTensor2D {
        &self.weights
    }

    pub fn bias(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    /// Zero-copy forward pass: `output = act(input * W^T + bias)`.
    pub fn forward(
        &self,
        input: TensorView<'_>,
        mut output: TensorViewMut<'_>,
        backend: ComputeBackend,
    ) -> Result<(), NeuralError> {
        if input.cols() != self.in_dim() {
            return Err(NeuralError::InvalidDimension(format!(
                "input cols {} != layer in_dim {}",
                input.cols(),
                self.in_dim()
            )));
        }
        if output.rows() != input.rows() || output.cols() != self.out_dim() {
            return Err(NeuralError::InvalidDimension(format!(
                "output shape [{}, {}] != expected [{}, {}]",
                output.rows(),
                output.cols(),
                input.rows(),
                self.out_dim()
            )));
        }
        ffi::linear_forward(
            input.as_slice(),
            self.weights.as_slice(),
            self.bias.as_deref(),
            output.as_mut_slice(),
            input.rows(),
            self.in_dim(),
            self.out_dim(),
            self.activation as i32,
            backend,
        )
    }

    /// Zero-copy backward pass computing `dx`, `dw`, and `db` from upstream `dy`.
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        input: TensorView<'_>,
        pre_act: Option<TensorView<'_>>,
        dy: TensorView<'_>,
        mut dx: Option<TensorViewMut<'_>>,
        mut dw: Option<TensorViewMut<'_>>,
        db: Option<&mut [f32]>,
    ) -> Result<(), NeuralError> {
        let batch = input.rows();
        if input.cols() != self.in_dim() {
            return Err(NeuralError::InvalidDimension(format!(
                "input cols {} != in_dim {}",
                input.cols(),
                self.in_dim()
            )));
        }
        if dy.rows() != batch || dy.cols() != self.out_dim() {
            return Err(NeuralError::InvalidDimension(format!(
                "dy shape [{}, {}] != expected [{}, {}]",
                dy.rows(),
                dy.cols(),
                batch,
                self.out_dim()
            )));
        }
        if let Some(ref dx_view) = dx {
            if dx_view.rows() != batch || dx_view.cols() != self.in_dim() {
                return Err(NeuralError::InvalidDimension(format!(
                    "dx shape [{}, {}] != expected [{}, {}]",
                    dx_view.rows(),
                    dx_view.cols(),
                    batch,
                    self.in_dim()
                )));
            }
        }
        if let Some(ref dw_view) = dw {
            if dw_view.rows() != self.out_dim() || dw_view.cols() != self.in_dim() {
                return Err(NeuralError::InvalidDimension(format!(
                    "dw shape [{}, {}] != expected [{}, {}]",
                    dw_view.rows(),
                    dw_view.cols(),
                    self.out_dim(),
                    self.in_dim()
                )));
            }
        }
        if let Some(ref db_slice) = db {
            if db_slice.len() != self.out_dim() {
                return Err(NeuralError::InvalidDimension(format!(
                    "db length {} != out_dim {}",
                    db_slice.len(),
                    self.out_dim()
                )));
            }
        }
        let mut dz_buf = UnifiedTensor2D::zeros(batch, self.out_dim())?;
        let grad_linear = if self.activation != Activation::None {
            let z = pre_act.ok_or_else(|| {
                NeuralError::InvalidDimension(
                    "pre_act is required when activation is enabled".to_string(),
                )
            })?;
            if z.rows() != batch || z.cols() != self.out_dim() {
                return Err(NeuralError::InvalidDimension(format!(
                    "pre_act shape [{}, {}] != expected [{}, {}]",
                    z.rows(),
                    z.cols(),
                    batch,
                    self.out_dim()
                )));
            }
            ffi::activation_backward(
                z.as_slice(),
                dy.as_slice(),
                dz_buf.as_mut_slice(),
                self.activation as i32,
            )?;
            dz_buf.as_slice()
        } else {
            dy.as_slice()
        };

        ffi::linear_backward(
            input.as_slice(),
            self.weights.as_slice(),
            grad_linear,
            dx.as_mut().map(TensorViewMut::as_mut_slice),
            dw.as_mut().map(TensorViewMut::as_mut_slice),
            db,
            batch,
            self.in_dim(),
            self.out_dim(),
        )
    }

    /// Update weights and bias in place via C++ accelerated SGD.
    pub fn apply_sgd(
        &mut self,
        dw: TensorView<'_>,
        db: Option<&[f32]>,
        lr: f32,
    ) -> Result<(), NeuralError> {
        if dw.rows() != self.out_dim() || dw.cols() != self.in_dim() {
            return Err(NeuralError::InvalidDimension(format!(
                "dw shape [{}, {}] != weights [{}, {}]",
                dw.rows(),
                dw.cols(),
                self.out_dim(),
                self.in_dim()
            )));
        }
        if let (Some(bias), Some(db_slice)) = (&self.bias, db) {
            if bias.len() != db_slice.len() {
                return Err(NeuralError::InvalidDimension(format!(
                    "db length {} != bias length {}",
                    db_slice.len(),
                    bias.len()
                )));
            }
        }

        ffi::sgd_update(self.weights.as_mut_slice(), dw.as_slice(), lr)?;
        if let (Some(bias), Some(db_slice)) = (&mut self.bias, db) {
            ffi::sgd_update(bias.as_mut_slice(), db_slice, lr)?;
        }
        Ok(())
    }
}

/// Multi-layer perceptron that dispatches a full batch across all layers in a single FFI call.
pub struct MlpNetwork {
    layers: Vec<LinearLayer>,
}

impl MlpNetwork {
    pub fn new(layers: Vec<LinearLayer>) -> Result<Self, NeuralError> {
        if layers.is_empty() {
            return Err(NeuralError::InvalidDimension(
                "MlpNetwork requires at least one layer".to_string(),
            ));
        }
        for pair in layers.windows(2) {
            if pair[0].out_dim() != pair[1].in_dim() {
                return Err(NeuralError::InvalidDimension(format!(
                    "layer chain mismatch: out_dim {} != next in_dim {}",
                    pair[0].out_dim(),
                    pair[1].in_dim()
                )));
            }
        }
        Ok(Self { layers })
    }

    pub fn in_dim(&self) -> usize {
        self.layers[0].in_dim()
    }

    pub fn out_dim(&self) -> usize {
        self.layers[self.layers.len() - 1].out_dim()
    }

    pub fn layers(&self) -> &[LinearLayer] {
        &self.layers
    }

    /// Train the same batch for multiple iterations and return each pre-update MSE loss.
    pub fn train_iterations(
        &mut self,
        input: TensorView<'_>,
        target: TensorView<'_>,
        iterations: usize,
        lr: f32,
        backend: ComputeBackend,
    ) -> Result<Vec<f32>, NeuralError> {
        if iterations == 0 {
            return Err(NeuralError::InvalidDimension(
                "training iterations must be greater than zero".to_string(),
            ));
        }

        let mut losses = Vec::new();
        losses
            .try_reserve_exact(iterations)
            .map_err(|_| NeuralError::AllocationFailed)?;
        for _ in 0..iterations {
            losses.push(self.train_step(input, target, lr, backend)?);
        }
        Ok(losses)
    }

    /// Run an entire batch through all layers in one FFI boundary crossing.
    pub fn forward_batch(
        &self,
        input: TensorView<'_>,
        mut output: TensorViewMut<'_>,
        backend: ComputeBackend,
    ) -> Result<(), NeuralError> {
        if input.cols() != self.in_dim() {
            return Err(NeuralError::InvalidDimension(format!(
                "input cols {} != network in_dim {}",
                input.cols(),
                self.in_dim()
            )));
        }
        if output.rows() != input.rows() || output.cols() != self.out_dim() {
            return Err(NeuralError::InvalidDimension(format!(
                "output shape [{}, {}] != expected [{}, {}]",
                output.rows(),
                output.cols(),
                input.rows(),
                self.out_dim()
            )));
        }

        let descs: Vec<ffi::NnLayerDesc> = self
            .layers
            .iter()
            .map(|layer| ffi::NnLayerDesc {
                weights: layer.weights.as_slice().as_ptr(),
                bias: layer
                    .bias
                    .as_deref()
                    .map_or(std::ptr::null(), <[f32]>::as_ptr),
                in_dim: layer.in_dim(),
                out_dim: layer.out_dim(),
                activation: layer.activation as i32,
            })
            .collect();

        ffi::mlp_forward(
            input.as_slice(),
            output.as_mut_slice(),
            input.rows(),
            &descs,
            backend,
        )
    }
    /// Train all layers for one step using MSE loss and SGD.
    pub fn train_step(
        &mut self,
        input: TensorView<'_>,
        target: TensorView<'_>,
        lr: f32,
        backend: ComputeBackend,
    ) -> Result<f32, NeuralError> {
        let batch = input.rows();
        if input.cols() != self.in_dim()
            || target.rows() != batch
            || target.cols() != self.out_dim()
        {
            return Err(NeuralError::InvalidDimension(
                "train_step shape mismatch".to_string(),
            ));
        }
        if !lr.is_finite() || lr <= 0.0 {
            return Err(NeuralError::InvalidDimension(
                "learning rate must be finite and greater than zero".to_string(),
            ));
        }
        let num_layers = self.layers.len();
        let mut layers_inputs = Vec::with_capacity(num_layers);
        let mut pre_acts = Vec::with_capacity(num_layers);
        let mut cur_in = UnifiedTensor2D::from_slice(input.as_slice(), batch, self.in_dim())?;

        for layer in &self.layers {
            let out_dim = layer.out_dim();
            let mut pre_act = UnifiedTensor2D::zeros(batch, out_dim)?;
            ffi::linear_forward(
                cur_in.as_slice(),
                layer.weights.as_slice(),
                layer.bias.as_deref(),
                pre_act.as_mut_slice(),
                batch,
                layer.in_dim(),
                out_dim,
                Activation::None as i32,
                backend,
            )?;
            let mut activation_output =
                UnifiedTensor2D::from_slice(pre_act.as_slice(), batch, out_dim)?;
            if layer.activation != Activation::None {
                activate_in_place(activation_output.as_mut_slice(), layer.activation)?;
            }
            layers_inputs.push(cur_in);
            pre_acts.push(pre_act);
            cur_in = activation_output;
        }
        let element_count = cur_in.len();
        let mut loss = 0.0f32;
        let mut grad = UnifiedTensor2D::zeros(batch, self.out_dim())?;
        for ((gradient, prediction), expected) in grad
            .as_mut_slice()
            .iter_mut()
            .zip(cur_in.as_slice())
            .zip(target.as_slice())
        {
            let diff = *prediction - *expected;
            loss += diff * diff;
            *gradient = 2.0 * diff / element_count as f32;
        }
        loss /= element_count as f32;

        let mut weight_grads = Vec::with_capacity(num_layers);
        let mut bias_grads = Vec::with_capacity(num_layers);
        for i in (0..num_layers).rev() {
            let in_dim = self.layers[i].in_dim();
            let out_dim = self.layers[i].out_dim();
            let mut dx = if i > 0 {
                Some(UnifiedTensor2D::zeros(batch, in_dim)?)
            } else {
                None
            };
            let mut dw = UnifiedTensor2D::zeros(out_dim, in_dim)?;
            let mut db = vec![0.0f32; out_dim];
            let dx_view = dx.as_mut().map(UnifiedTensor2D::view_mut);
            self.layers[i].backward(
                layers_inputs[i].view(),
                Some(pre_acts[i].view()),
                grad.view(),
                dx_view,
                Some(dw.view_mut()),
                Some(&mut db),
            )?;
            weight_grads.push(dw);
            bias_grads.push(db);
            if let Some(prev_grad) = dx {
                grad = prev_grad;
            }
        }

        for (i, (dw, db)) in weight_grads.iter().zip(&bias_grads).enumerate() {
            self.layers[num_layers - 1 - i].apply_sgd(dw.view(), Some(db), lr)?;
        }
        Ok(loss)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn approx_eq(a: &[f32], b: &[f32], eps: f32) {
        assert_eq!(a.len(), b.len());
        for (idx, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= eps,
                "mismatch at index {idx}: {x} vs {y} (diff {})",
                (x - y).abs()
            );
        }
    }

    #[test]
    fn reports_hardware_capabilities() {
        let caps = hardware_caps().expect("querying hardware capabilities should succeed");
        assert!(caps.hardware_threads >= 1);
        assert!(caps.page_size >= 4096);
        #[cfg(target_os = "macos")]
        assert!(caps.has_accelerate);
    }

    #[test]
    fn zero_copy_linear_forward_matches_reference() {
        // W: [2, 3], X: [2, 3], bias: [2]
        let layer = LinearLayer::from_slices(
            &[1.0, -2.0, 0.5, 0.0, 1.0, 3.0],
            2,
            3,
            Some(&[0.5, -1.0]),
            Activation::Relu,
        )
        .expect("valid linear layer");

        let x = [2.0f32, 1.0, -4.0, -1.0, 2.0, 1.0];
        let mut y = [0.0f32; 4];

        let x_view = TensorView::from_slice(&x, 2, 3).expect("valid input view");
        let y_view = TensorViewMut::from_slice(&mut y, 2, 2).expect("valid output view");
        layer
            .forward(x_view, y_view, ComputeBackend::CpuAccelerate)
            .expect("forward pass succeeds");

        // Row 0: [2*1 + 1*(-2) + (-4)*0.5 + 0.5 = -1.5 -> relu 0.0, 2*0 + 1*1 + (-4)*3 - 1 = -12 -> 0.0]
        // Row 1: [-1*1 + 2*(-2) + 1*0.5 + 0.5 = -4.0 -> 0.0, -1*0 + 2*1 + 1*3 - 1 = 4.0]
        approx_eq(&y, &[0.0, 0.0, 0.0, 4.0], 1e-5);
    }

    #[test]
    fn unified_buffer_zero_copy_and_gpu_if_available() {
        let caps = hardware_caps().expect("caps");
        let layer = LinearLayer::from_slices(
            &[1.0, 2.0, -1.0, 0.5, 0.5, 1.5],
            2,
            3,
            Some(&[0.25, -0.5]),
            Activation::Silu,
        )
        .expect("layer");

        let x_unified = UnifiedTensor2D::from_slice(&[1.0, 2.0, 3.0, -1.0, 0.0, 2.0], 2, 3)
            .expect("unified input");
        let mut y_cpu = UnifiedTensor2D::zeros(2, 2).expect("unified output cpu");
        layer
            .forward(
                x_unified.view(),
                y_cpu.view_mut(),
                ComputeBackend::CpuAccelerate,
            )
            .expect("cpu forward");

        if caps.has_apple_gpu {
            let mut y_gpu = UnifiedTensor2D::zeros(2, 2).expect("unified output gpu");
            layer
                .forward(x_unified.view(), y_gpu.view_mut(), ComputeBackend::AppleGpu)
                .expect("gpu forward");
            approx_eq(y_cpu.as_slice(), y_gpu.as_slice(), 1e-4);
        }
    }

    #[test]
    fn single_ffi_mlp_batch_forward_works() {
        let l1 = LinearLayer::new(
            UnifiedTensor2D::from_slice(&[1.0, 0.0, 0.0, 2.0, -1.0, 1.0], 3, 2).expect("w1"),
            Some(&[0.0, 1.0, 0.5]),
            Activation::Relu,
        )
        .expect("l1");
        let l2 = LinearLayer::new(
            UnifiedTensor2D::from_slice(&[1.0, -0.5, 2.0], 1, 3).expect("w2"),
            Some(&[0.25]),
            Activation::None,
        )
        .expect("l2");

        let net = MlpNetwork::new(vec![l1, l2]).expect("mlp");
        let batch_in = Tensor2D::from_vec(vec![2.0, 3.0, -1.0, 4.0], 2, 2).expect("in");
        let mut batch_out = Tensor2D::zeros(2, 1).expect("out");

        net.forward_batch(batch_in.view(), batch_out.view_mut(), ComputeBackend::Auto)
            .expect("batch forward");

        // Sample 0 ([2, 3]): h = relu([2, 7, 1.5]) = [2, 7, 1.5] -> out = 2 - 3.5 + 3 + 0.25 = 1.75
        // Sample 1 ([-1, 4]): h = relu([-1, 9, 5.5]) = [0, 9, 5.5] -> out = 0 - 4.5 + 11 + 0.25 = 6.75
        approx_eq(batch_out.as_slice(), &[1.75, 6.75], 1e-5);
    }

    #[test]
    fn mlp_train_step_backpropagates_through_activations() {
        let layers = [Activation::Relu, Activation::Gelu, Activation::Silu]
            .into_iter()
            .map(|activation| {
                LinearLayer::from_slices(&[1.0], 1, 1, Some(&[0.0]), activation)
                    .expect("valid layer")
            })
            .collect();
        let mut network = MlpNetwork::new(layers).expect("valid network");
        let input = Tensor2D::from_vec(vec![1.0, 2.0], 2, 1).expect("input");
        let target = Tensor2D::from_vec(vec![0.5, 0.5], 2, 1).expect("target");

        let empty_run = network.train_iterations(
            input.view(),
            target.view(),
            0,
            0.02,
            ComputeBackend::CpuAccelerate,
        );
        assert!(matches!(empty_run, Err(NeuralError::InvalidDimension(_))));

        let losses = network
            .train_iterations(
                input.view(),
                target.view(),
                40,
                0.02,
                ComputeBackend::CpuAccelerate,
            )
            .expect("training iterations");
        assert_eq!(losses.len(), 40);
        assert!(
            losses.last().expect("at least one loss") < &losses[0],
            "losses did not decrease: {losses:?}"
        );

        let mut prediction = Tensor2D::zeros(2, 1).expect("prediction");
        network
            .forward_batch(
                input.view(),
                prediction.view_mut(),
                ComputeBackend::CpuAccelerate,
            )
            .expect("forward pass");
        let final_loss = prediction
            .as_slice()
            .iter()
            .zip(target.as_slice())
            .map(|(prediction, target)| (prediction - target).powi(2))
            .sum::<f32>()
            / prediction.as_slice().len() as f32;
        assert!(final_loss < 0.25, "final loss was {final_loss}");
    }

    #[test]
    fn activation_backprop_gradients_match_finite_differences() {
        let input = Tensor2D::from_vec(vec![0.6, -0.3, -1.0, 0.8], 2, 2).expect("input");
        let target = [0.1f32, 0.6];
        let initial_weights = [0.7f32, -0.4];
        let bias = [0.2f32];
        let epsilon = 1e-3f32;

        for activation in [Activation::Relu, Activation::Gelu, Activation::Silu] {
            let layer = LinearLayer::from_slices(&initial_weights, 1, 2, Some(&bias), activation)
                .expect("valid layer");
            let mut prediction = Tensor2D::zeros(2, 1).expect("prediction");
            layer
                .forward(
                    input.view(),
                    prediction.view_mut(),
                    ComputeBackend::CpuAccelerate,
                )
                .expect("forward pass");

            let pre_act_values: Vec<f32> = (0..2)
                .map(|row| {
                    let x = &input.as_slice()[row * 2..row * 2 + 2];
                    x[0] * initial_weights[0] + x[1] * initial_weights[1] + bias[0]
                })
                .collect();
            let pre_act = Tensor2D::from_vec(pre_act_values, 2, 1).expect("pre-activation");
            let mut upstream = Tensor2D::zeros(2, 1).expect("upstream gradient");
            for ((gradient, prediction), target) in upstream
                .as_mut_slice()
                .iter_mut()
                .zip(prediction.as_slice())
                .zip(target)
            {
                *gradient = prediction - target;
            }
            let mut weight_gradient = Tensor2D::zeros(1, 2).expect("weight gradient");
            let mut bias_gradient = [0.0f32; 1];
            layer
                .backward(
                    input.view(),
                    Some(pre_act.view()),
                    upstream.view(),
                    None,
                    Some(weight_gradient.view_mut()),
                    Some(&mut bias_gradient),
                )
                .expect("backward pass");

            let loss_for_parameters = |weights: &[f32], candidate_bias: &[f32]| {
                let candidate =
                    LinearLayer::from_slices(weights, 1, 2, Some(candidate_bias), activation)
                        .expect("valid candidate layer");
                let mut output = Tensor2D::zeros(2, 1).expect("output");
                candidate
                    .forward(
                        input.view(),
                        output.view_mut(),
                        ComputeBackend::CpuAccelerate,
                    )
                    .expect("candidate forward");
                output
                    .as_slice()
                    .iter()
                    .zip(target)
                    .map(|(prediction, target)| (prediction - target).powi(2))
                    .sum::<f32>()
                    / target.len() as f32
            };

            for (index, analytic_gradient) in weight_gradient.as_slice().iter().enumerate() {
                let mut plus = initial_weights;
                let mut minus = initial_weights;
                plus[index] += epsilon;
                minus[index] -= epsilon;
                let numeric_gradient = (loss_for_parameters(&plus, &bias)
                    - loss_for_parameters(&minus, &bias))
                    / (2.0 * epsilon);
                assert!(
                    (analytic_gradient - numeric_gradient).abs() < 2e-3,
                    "{activation:?} weight {index}: backprop {analytic_gradient}, finite difference {numeric_gradient}"
                );
            }

            let mut bias_plus = bias;
            let mut bias_minus = bias;
            bias_plus[0] += epsilon;
            bias_minus[0] -= epsilon;
            let numeric_bias_gradient = (loss_for_parameters(&initial_weights, &bias_plus)
                - loss_for_parameters(&initial_weights, &bias_minus))
                / (2.0 * epsilon);
            assert!(
                (bias_gradient[0] - numeric_bias_gradient).abs() < 2e-3,
                "{activation:?} bias: backprop {}, finite difference {numeric_bias_gradient}",
                bias_gradient[0]
            );
        }
    }

    #[test]
    fn softmax_rows_sums_to_one() {
        let input =
            Tensor2D::from_vec(vec![1000.0, 1001.0, 999.0, 1.0, 2.0, 3.0], 2, 3).expect("input");
        let mut out = Tensor2D::zeros(2, 3).expect("out");
        softmax_rows(input.view(), out.view_mut()).expect("softmax");

        let row0: f32 = out.as_slice()[0..3].iter().sum();
        let row1: f32 = out.as_slice()[3..6].iter().sum();
        assert!((row0 - 1.0).abs() < 1e-5);
        assert!((row1 - 1.0).abs() < 1e-5);
        assert!(out.as_slice()[1] > out.as_slice()[0]);
        assert!(out.as_slice()[0] > out.as_slice()[2]);
    }

    #[test]
    fn backward_and_sgd_reduces_loss() {
        // Learn y = 2*x0 - 3*x1 + 1
        let mut layer = LinearLayer::new(
            UnifiedTensor2D::zeros(1, 2).expect("w"),
            Some(&[0.0]),
            Activation::None,
        )
        .expect("layer");

        let x = Tensor2D::from_vec(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0], 4, 2).expect("x");
        let target = [3.0f32, -2.0, 0.0, 8.0];
        let mut pred = Tensor2D::zeros(4, 1).expect("pred");
        let mut dy = Tensor2D::zeros(4, 1).expect("dy");
        let mut dw = Tensor2D::zeros(1, 2).expect("dw");
        let mut db = [0.0f32; 1];

        for _ in 0..250 {
            layer
                .forward(x.view(), pred.view_mut(), ComputeBackend::CpuAccelerate)
                .expect("forward");
            for (g, (p, t)) in dy
                .as_mut_slice()
                .iter_mut()
                .zip(pred.as_slice().iter().zip(target.iter()))
            {
                *g = 2.0 * (*p - *t) / 4.0;
            }
            layer
                .backward(
                    x.view(),
                    None,
                    dy.view(),
                    None,
                    Some(dw.view_mut()),
                    Some(&mut db),
                )
                .expect("backward");
            layer.apply_sgd(dw.view(), Some(&db), 0.15).expect("sgd");
        }

        layer
            .forward(x.view(), pred.view_mut(), ComputeBackend::CpuAccelerate)
            .expect("final forward");
        approx_eq(pred.as_slice(), &target, 1e-2);
    }

    #[test]
    fn rust_lattice_rejects_mismatched_dimensions_safely() {
        let w = UnifiedTensor2D::zeros(2, 3).expect("w");
        let layer = LinearLayer::new(w, None, Activation::Relu).expect("layer");
        let bad_x = Tensor2D::zeros(2, 4).expect("bad x");
        let mut y = Tensor2D::zeros(2, 2).expect("y");
        let err = layer
            .forward(bad_x.view(), y.view_mut(), ComputeBackend::Auto)
            .expect_err("must fail shape check");
        assert!(matches!(err, NeuralError::InvalidDimension(_)));
    }
}

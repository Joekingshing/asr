//! Pure-Rust, AVX-512/AVX2-accelerated ONNX graph executor for Streaming Zipformer
//! built on `rten-onnx`, `rten-gemm`, and `rten-tensor` with ZERO `onnxruntime.dll` dependency.

use rayon::ThreadPool;
use rten_gemm::{
    BiasVector, GemmExecutor, GemmInputA, GemmInputB, GemmOptions, PackedBMatrix, QuantParams,
};
use rten_onnx::onnx::{AttributeProto, DataType, GraphProto, ModelProto, NodeProto, TensorProto};
use rten_tensor::NdTensorView;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum OnnxError {
    #[error("failed to read ONNX file {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse ONNX model: {0}")]
    Parse(String),
    #[error("ONNX runtime error: {0}")]
    Runtime(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum TensorData {
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    U8(Vec<u8>),
    I8(Vec<i8>),
    Bool(Vec<bool>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct OnnxTensor {
    pub shape: Vec<usize>,
    pub data: TensorData,
}

impl OnnxTensor {
    pub fn from_f32(shape: Vec<usize>, data: Vec<f32>) -> Self {
        Self {
            shape,
            data: TensorData::F32(data),
        }
    }

    pub fn from_i64(shape: Vec<usize>, data: Vec<i64>) -> Self {
        Self {
            shape,
            data: TensorData::I64(data),
        }
    }

    pub fn from_i32(shape: Vec<usize>, data: Vec<i32>) -> Self {
        Self {
            shape,
            data: TensorData::I32(data),
        }
    }

    pub fn from_u8(shape: Vec<usize>, data: Vec<u8>) -> Self {
        Self {
            shape,
            data: TensorData::U8(data),
        }
    }

    pub fn from_i8(shape: Vec<usize>, data: Vec<i8>) -> Self {
        Self {
            shape,
            data: TensorData::I8(data),
        }
    }

    pub fn from_bool(shape: Vec<usize>, data: Vec<bool>) -> Self {
        Self {
            shape,
            data: TensorData::Bool(data),
        }
    }

    pub fn zeros_f32(shape: Vec<usize>) -> Self {
        let len: usize = shape.iter().product();
        Self::from_f32(shape, vec![0.0; len])
    }

    pub fn zeros_i64(shape: Vec<usize>) -> Self {
        let len: usize = shape.iter().product();
        Self::from_i64(shape, vec![0; len])
    }

    pub fn as_f32(&self) -> Result<&[f32], OnnxError> {
        match &self.data {
            TensorData::F32(v) => Ok(v),
            _ => Err(OnnxError::Runtime("expected F32 tensor".to_string())),
        }
    }

    pub fn as_i64(&self) -> Result<&[i64], OnnxError> {
        match &self.data {
            TensorData::I64(v) => Ok(v),
            _ => Err(OnnxError::Runtime("expected I64 tensor".to_string())),
        }
    }

    pub fn as_i32(&self) -> Result<&[i32], OnnxError> {
        match &self.data {
            TensorData::I32(v) => Ok(v),
            _ => Err(OnnxError::Runtime("expected I32 tensor".to_string())),
        }
    }

    pub fn as_u8(&self) -> Result<&[u8], OnnxError> {
        match &self.data {
            TensorData::U8(v) => Ok(v),
            _ => Err(OnnxError::Runtime("expected U8 tensor".to_string())),
        }
    }

    pub fn as_i8(&self) -> Result<&[i8], OnnxError> {
        match &self.data {
            TensorData::I8(v) => Ok(v),
            _ => Err(OnnxError::Runtime("expected I8 tensor".to_string())),
        }
    }

    pub fn as_bool(&self) -> Result<&[bool], OnnxError> {
        match &self.data {
            TensorData::Bool(v) => Ok(v),
            _ => Err(OnnxError::Runtime("expected Bool tensor".to_string())),
        }
    }

    pub fn to_i64_vec(&self) -> Result<Vec<i64>, OnnxError> {
        match &self.data {
            TensorData::I64(v) => Ok(v.clone()),
            TensorData::I32(v) => Ok(v.iter().map(|&x| i64::from(x)).collect()),
            TensorData::F32(v) => Ok(v.iter().map(|&x| x as i64).collect()),
            TensorData::U8(v) => Ok(v.iter().map(|&x| i64::from(x)).collect()),
            TensorData::I8(v) => Ok(v.iter().map(|&x| i64::from(x)).collect()),
            TensorData::Bool(v) => Ok(v.iter().map(|&x| i64::from(x)).collect()),
        }
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

struct PrepackedInt8B {
    packed: PackedBMatrix<i8>,
    b_zero_point: Vec<i8>,
    cols: usize,
    raw_bytes: usize,
}

enum CompiledOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Neg,
    Equal,
    Where,
    Cast {
        to: DataType,
    },
    Constant {
        tensor: OnnxTensor,
    },
    Identity,
    Sigmoid,
    Tanh,
    Relu,
    Shape,
    Reshape,
    Unsqueeze,
    Squeeze,
    Transpose {
        perm: Vec<usize>,
    },
    Expand,
    Tile,
    Concat {
        axis: i64,
    },
    Split {
        axis: i64,
        split_sizes: Option<Vec<usize>>,
    },
    Slice,
    Gather {
        axis: i64,
    },
    GatherElements {
        axis: i64,
    },
    Range,
    ReduceMean {
        axes: Vec<i64>,
        keepdims: bool,
    },
    ReduceSum {
        keepdims: bool,
        noop_with_empty_axes: bool,
    },
    CumSum {
        exclusive: bool,
        reverse: bool,
    },
    Softmax {
        axis: i64,
    },
    DynamicQuantizeLinear,
    MatMul,
    Gemm {
        alpha: f32,
        beta: f32,
        trans_a: bool,
        trans_b: bool,
    },
    MatMulInteger {
        prepacked_b: Option<PrepackedInt8B>,
    },
    Conv {
        group: usize,
        pads: Vec<usize>,
        strides: Vec<usize>,
        dilations: Vec<usize>,
    },
    If {
        then_branch: Box<CompiledGraph>,
        else_branch: Box<CompiledGraph>,
    },
}

struct CompiledNode {
    op: CompiledOp,
    inputs: Vec<Option<usize>>,
    outputs: Vec<Option<usize>>,
}

struct CompiledGraph {
    num_slots: usize,
    input_names: Vec<String>,
    input_slots: Vec<usize>,
    output_names: Vec<String>,
    output_slots: Vec<usize>,
    slot_names: Vec<String>,
    constants: Vec<Option<OnnxTensor>>,
    nodes: Vec<CompiledNode>,
    last_use: Vec<usize>,
    /// External slots inherited from an enclosing parent graph (used by `If` subgraphs).
    captured_inputs: Vec<(String, usize)>,
}

/// Thread-safe, warm-resident pure-Rust ONNX inference session.
pub struct OnnxSession {
    graph: CompiledGraph,
    metadata: HashMap<String, String>,
    f32_kernel_name: String,
    u8_i8_kernel_name: String,
    pool: Option<ThreadPool>,
}

thread_local! {
    static GEMM_F32: GemmExecutor<f32> = GemmExecutor::<f32>::new();
    static GEMM_U8_I8: GemmExecutor<u8, i8, i32> = GemmExecutor::<u8, i8, i32>::new();
}

impl OnnxSession {
    /// Parses an ONNX model file, prepacks int8 weights for AVX-512/AVX2 GEMM, and frees raw buffers.
    pub fn load_file(path: &Path, num_threads: usize) -> Result<Self, OnnxError> {
        let file = File::open(path).map_err(|source| OnnxError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let model = ModelProto::parse_file(file)
            .map_err(|e| OnnxError::Parse(format!("{}: {e}", path.display())))?;

        let mut metadata = HashMap::with_capacity(model.metadata_props.len());
        for entry in model.metadata_props {
            if let (Some(k), Some(v)) = (entry.key, entry.value) {
                metadata.insert(k, v);
            }
        }

        let graph_proto = model
            .graph
            .ok_or_else(|| OnnxError::Parse("ONNX model contains no graph".to_string()))?;

        let f32_kernel_name = GEMM_F32.with(|g| g.kernel_name().to_string());
        let (u8_i8_kernel_name, graph) = GEMM_U8_I8.with(|gemm_u8_i8| {
            let name = gemm_u8_i8.kernel_name().to_string();
            let compiled = compile_graph(graph_proto, gemm_u8_i8, false)?;
            Ok::<_, OnnxError>((name, compiled))
        })?;

        let pool = if num_threads > 1 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .thread_name(|idx| format!("flowasr-onnx-{idx}"))
                .build()
                .ok()
        } else {
            None
        };

        Ok(Self {
            graph,
            metadata,
            f32_kernel_name,
            u8_i8_kernel_name,
            pool,
        })
    }

    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    pub fn input_names(&self) -> &[String] {
        &self.graph.input_names
    }

    pub fn output_names(&self) -> &[String] {
        &self.graph.output_names
    }

    pub fn gemm_kernel_info(&self) -> (&str, &str) {
        (&self.f32_kernel_name, &self.u8_i8_kernel_name)
    }

    /// Estimates resident weight memory (prepacked INT8 matrices + retained constants) in bytes.
    pub fn estimated_weight_bytes(&self) -> usize {
        estimate_graph_weight_bytes(&self.graph)
    }

    /// Executes the ONNX graph with the provided named input tensors and returns all graph outputs.
    pub fn run(&self, inputs: Vec<(&str, OnnxTensor)>) -> Result<Vec<OnnxTensor>, OnnxError> {
        let exec = || self.run_graph(&self.graph, inputs, None);
        if let Some(pool) = self.pool.as_ref() {
            pool.install(exec)
        } else {
            exec()
        }
    }

    fn run_graph(
        &self,
        graph: &CompiledGraph,
        inputs: Vec<(&str, OnnxTensor)>,
        parent_scope: Option<(&CompiledGraph, &[Option<OnnxTensor>])>,
    ) -> Result<Vec<OnnxTensor>, OnnxError> {
        let mut slots: Vec<Option<OnnxTensor>> = vec![None; graph.num_slots];

        // Bind explicit inputs.
        for (name, tensor) in inputs {
            if let Some(pos) = graph.input_names.iter().position(|n| n == name) {
                slots[graph.input_slots[pos]] = Some(tensor);
            } else {
                return Err(OnnxError::Runtime(format!("unknown ONNX input '{name}'")));
            }
        }

        // Bind captured outer-scope values (for `If` subgraphs).
        if let Some((parent_graph, parent_slots)) = parent_scope {
            for (name, local_slot) in &graph.captured_inputs {
                if let Some(parent_idx) = parent_graph.slot_names.iter().position(|n| n == name) {
                    if let Some(t) = parent_slots[parent_idx]
                        .as_ref()
                        .or(parent_graph.constants[parent_idx].as_ref())
                    {
                        slots[*local_slot] = Some(t.clone());
                    }
                }
            }
        }

        for (node_idx, node) in graph.nodes.iter().enumerate() {
            let outputs = self.eval_node(graph, node, &slots)?;

            for (out_slot_opt, out_val) in node.outputs.iter().zip(outputs.into_iter()) {
                if let Some(slot) = *out_slot_opt {
                    slots[slot] = Some(out_val);
                }
            }

            // Reclaim dead intermediate activations immediately to keep memory minimal.
            for in_slot in node.inputs.iter().flatten() {
                if graph.last_use[*in_slot] == node_idx {
                    slots[*in_slot] = None;
                }
            }
        }

        let mut results = Vec::with_capacity(graph.output_slots.len());
        for &out_slot in &graph.output_slots {
            let val = slots[out_slot]
                .take()
                .or_else(|| graph.constants[out_slot].clone())
                .ok_or_else(|| {
                    OnnxError::Runtime(format!(
                        "missing output value for '{}'",
                        graph.slot_names[out_slot]
                    ))
                })?;
            results.push(val);
        }
        Ok(results)
    }

    fn get_input<'a>(
        graph: &'a CompiledGraph,
        slots: &'a [Option<OnnxTensor>],
        node: &CompiledNode,
        idx: usize,
    ) -> Result<&'a OnnxTensor, OnnxError> {
        let slot = node
            .inputs
            .get(idx)
            .and_then(|&s| s)
            .ok_or_else(|| OnnxError::Runtime(format!("missing node input #{idx}")))?;
        slots[slot]
            .as_ref()
            .or(graph.constants[slot].as_ref())
            .ok_or_else(|| {
                OnnxError::Runtime(format!(
                    "uninitialized input slot '{}' (#{idx})",
                    graph.slot_names[slot]
                ))
            })
    }

    fn get_opt_input<'a>(
        graph: &'a CompiledGraph,
        slots: &'a [Option<OnnxTensor>],
        node: &CompiledNode,
        idx: usize,
    ) -> Option<&'a OnnxTensor> {
        let slot = node.inputs.get(idx).and_then(|&s| s)?;
        slots[slot].as_ref().or(graph.constants[slot].as_ref())
    }

    fn eval_node(
        &self,
        graph: &CompiledGraph,
        node: &CompiledNode,
        slots: &[Option<OnnxTensor>],
    ) -> Result<Vec<OnnxTensor>, OnnxError> {
        match &node.op {
            CompiledOp::Add => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let b = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![eval_binary_arith(a, b, ArithOp::Add)?])
            }
            CompiledOp::Sub => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let b = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![eval_binary_arith(a, b, ArithOp::Sub)?])
            }
            CompiledOp::Mul => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let b = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![eval_binary_arith(a, b, ArithOp::Mul)?])
            }
            CompiledOp::Div => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let b = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![eval_binary_arith(a, b, ArithOp::Div)?])
            }
            CompiledOp::Pow => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let b = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![eval_pow(a, b)?])
            }
            CompiledOp::Neg => {
                let a = Self::get_input(graph, slots, node, 0)?;
                Ok(vec![eval_neg(a)?])
            }
            CompiledOp::Equal => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let b = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![eval_equal(a, b)?])
            }
            CompiledOp::Where => {
                let cond = Self::get_input(graph, slots, node, 0)?;
                let x = Self::get_input(graph, slots, node, 1)?;
                let y = Self::get_input(graph, slots, node, 2)?;
                Ok(vec![eval_where(cond, x, y)?])
            }
            CompiledOp::Cast { to } => {
                let a = Self::get_input(graph, slots, node, 0)?;
                Ok(vec![eval_cast(a, *to)?])
            }
            CompiledOp::Constant { tensor } => Ok(vec![tensor.clone()]),
            CompiledOp::Identity => {
                let a = Self::get_input(graph, slots, node, 0)?;
                Ok(vec![a.clone()])
            }
            CompiledOp::Sigmoid => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let data: Vec<f32> = a.as_f32()?.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                Ok(vec![OnnxTensor::from_f32(a.shape.clone(), data)])
            }
            CompiledOp::Tanh => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let data: Vec<f32> = a.as_f32()?.iter().map(|&v| v.tanh()).collect();
                Ok(vec![OnnxTensor::from_f32(a.shape.clone(), data)])
            }
            CompiledOp::Relu => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let data: Vec<f32> = a.as_f32()?.iter().map(|&v| v.max(0.0)).collect();
                Ok(vec![OnnxTensor::from_f32(a.shape.clone(), data)])
            }
            CompiledOp::Shape => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let dims: Vec<i64> = a.shape.iter().map(|&d| d as i64).collect();
                Ok(vec![OnnxTensor::from_i64(vec![dims.len()], dims)])
            }
            CompiledOp::Reshape => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let shape_t = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![eval_reshape(a, &shape_t.to_i64_vec()?)?])
            }
            CompiledOp::Unsqueeze => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let axes_t = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![eval_unsqueeze(a, &axes_t.to_i64_vec()?)?])
            }
            CompiledOp::Squeeze => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let axes = match Self::get_opt_input(graph, slots, node, 1) {
                    Some(t) => Some(t.to_i64_vec()?),
                    None => None,
                };
                Ok(vec![eval_squeeze(a, axes.as_deref())?])
            }
            CompiledOp::Transpose { perm } => {
                let a = Self::get_input(graph, slots, node, 0)?;
                Ok(vec![eval_transpose(a, perm)?])
            }
            CompiledOp::Expand => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let shape_t = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![eval_expand(a, &shape_t.to_i64_vec()?)?])
            }
            CompiledOp::Tile => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let repeats_t = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![eval_tile(a, &repeats_t.to_i64_vec()?)?])
            }
            CompiledOp::Concat { axis } => {
                let mut ins = Vec::with_capacity(node.inputs.len());
                for i in 0..node.inputs.len() {
                    ins.push(Self::get_input(graph, slots, node, i)?);
                }
                Ok(vec![eval_concat(&ins, *axis)?])
            }
            CompiledOp::Split { axis, split_sizes } => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let runtime_splits = match Self::get_opt_input(graph, slots, node, 1) {
                    Some(t) => Some(
                        t.to_i64_vec()?
                            .into_iter()
                            .map(|v| v as usize)
                            .collect::<Vec<_>>(),
                    ),
                    None => split_sizes.clone(),
                };
                eval_split(a, *axis, node.outputs.len(), runtime_splits.as_deref())
            }
            CompiledOp::Slice => {
                let data = Self::get_input(graph, slots, node, 0)?;
                let starts = Self::get_input(graph, slots, node, 1)?.to_i64_vec()?;
                let ends = Self::get_input(graph, slots, node, 2)?.to_i64_vec()?;
                let axes = match Self::get_opt_input(graph, slots, node, 3) {
                    Some(t) => Some(t.to_i64_vec()?),
                    None => None,
                };
                let steps = match Self::get_opt_input(graph, slots, node, 4) {
                    Some(t) => Some(t.to_i64_vec()?),
                    None => None,
                };
                Ok(vec![eval_slice(
                    data,
                    &starts,
                    &ends,
                    axes.as_deref(),
                    steps.as_deref(),
                )?])
            }
            CompiledOp::Gather { axis } => {
                let data = Self::get_input(graph, slots, node, 0)?;
                let indices = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![eval_gather(data, indices, *axis)?])
            }
            CompiledOp::GatherElements { axis } => {
                let data = Self::get_input(graph, slots, node, 0)?;
                let indices = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![eval_gather_elements(data, indices, *axis)?])
            }
            CompiledOp::Range => {
                let start = Self::get_input(graph, slots, node, 0)?;
                let limit = Self::get_input(graph, slots, node, 1)?;
                let delta = Self::get_input(graph, slots, node, 2)?;
                Ok(vec![eval_range(start, limit, delta)?])
            }
            CompiledOp::ReduceMean { axes, keepdims } => {
                let a = Self::get_input(graph, slots, node, 0)?;
                Ok(vec![eval_reduce_mean(a, axes, *keepdims)?])
            }
            CompiledOp::ReduceSum {
                keepdims,
                noop_with_empty_axes,
            } => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let axes = match Self::get_opt_input(graph, slots, node, 1) {
                    Some(t) => t.to_i64_vec()?,
                    None => Vec::new(),
                };
                Ok(vec![eval_reduce_sum(
                    a,
                    &axes,
                    *keepdims,
                    *noop_with_empty_axes,
                )?])
            }
            CompiledOp::CumSum { exclusive, reverse } => {
                let x = Self::get_input(graph, slots, node, 0)?;
                let axis = Self::get_input(graph, slots, node, 1)?.to_i64_vec()?[0];
                Ok(vec![eval_cumsum(x, axis, *exclusive, *reverse)?])
            }
            CompiledOp::Softmax { axis } => {
                let a = Self::get_input(graph, slots, node, 0)?;
                Ok(vec![eval_softmax(a, *axis)?])
            }
            CompiledOp::DynamicQuantizeLinear => {
                let x = Self::get_input(graph, slots, node, 0)?;
                let (y, scale, zp) = dynamic_quantize_linear(x)?;
                Ok(vec![y, scale, zp])
            }
            CompiledOp::MatMul => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let b = Self::get_input(graph, slots, node, 1)?;
                Ok(vec![GEMM_F32.with(|g| eval_matmul_f32(g, a, b))?])
            }
            CompiledOp::Gemm {
                alpha,
                beta,
                trans_a,
                trans_b,
            } => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let b = Self::get_input(graph, slots, node, 1)?;
                let c = Self::get_opt_input(graph, slots, node, 2);
                Ok(vec![GEMM_F32.with(|g| {
                    eval_gemm_f32(g, a, b, c, *alpha, *beta, *trans_a, *trans_b)
                })?])
            }
            CompiledOp::MatMulInteger { prepacked_b } => {
                let a = Self::get_input(graph, slots, node, 0)?;
                let a_zp = Self::get_opt_input(graph, slots, node, 2);
                if let Some(pb) = prepacked_b {
                    Ok(vec![GEMM_U8_I8
                        .with(|g| eval_matmul_integer_prepacked(g, a, pb, a_zp))?])
                } else {
                    let b = Self::get_input(graph, slots, node, 1)?;
                    let b_zp = Self::get_opt_input(graph, slots, node, 3);
                    Ok(vec![GEMM_U8_I8
                        .with(|g| eval_matmul_integer_unpacked(g, a, b, a_zp, b_zp))?])
                }
            }
            CompiledOp::Conv {
                group,
                pads,
                strides,
                dilations,
            } => {
                let x = Self::get_input(graph, slots, node, 0)?;
                let w = Self::get_input(graph, slots, node, 1)?;
                let bias = Self::get_opt_input(graph, slots, node, 2);
                Ok(vec![GEMM_F32.with(|g| {
                    eval_conv_f32(g, x, w, bias, *group, pads, strides, dilations)
                })?])
            }
            CompiledOp::If {
                then_branch,
                else_branch,
            } => {
                let cond = Self::get_input(graph, slots, node, 0)?;
                let take_then = match &cond.data {
                    TensorData::Bool(v) => v.first().copied().unwrap_or(false),
                    TensorData::I64(v) => v.first().copied().unwrap_or(0) != 0,
                    TensorData::I32(v) => v.first().copied().unwrap_or(0) != 0,
                    _ => return Err(OnnxError::Runtime("If condition must be bool".to_string())),
                };
                let branch = if take_then { then_branch } else { else_branch };
                self.run_graph(branch, Vec::new(), Some((graph, slots)))
            }
        }
    }
}

fn compile_graph(
    graph: GraphProto,
    gemm_u8_i8: &GemmExecutor<u8, i8, i32>,
    is_subgraph: bool,
) -> Result<CompiledGraph, OnnxError> {
    let mut name_to_slot: HashMap<String, usize> = HashMap::new();
    let mut slot_names: Vec<String> = Vec::new();
    let mut constants: Vec<Option<OnnxTensor>> = Vec::new();

    let alloc_slot = |name: &str,
                      map: &mut HashMap<String, usize>,
                      names: &mut Vec<String>,
                      consts: &mut Vec<Option<OnnxTensor>>|
     -> usize {
        if let Some(&id) = map.get(name) {
            return id;
        }
        let id = names.len();
        map.insert(name.to_string(), id);
        names.push(name.to_string());
        consts.push(None);
        id
    };

    // Track initializer names so we only register non-initializer graph inputs as dynamic inputs.
    let mut init_names = std::collections::HashSet::with_capacity(graph.initializer.len());
    for init in graph.initializer {
        let name = init.name.clone().unwrap_or_default();
        if name.is_empty() {
            continue;
        }
        let tensor = parse_tensor_proto(init)?;
        let slot = alloc_slot(&name, &mut name_to_slot, &mut slot_names, &mut constants);
        constants[slot] = Some(tensor);
        init_names.insert(name);
    }

    let mut input_names = Vec::new();
    let mut input_slots = Vec::new();
    for vi in graph.input {
        let name = vi.name.unwrap_or_default();
        if name.is_empty() || init_names.contains(&name) {
            continue;
        }
        let slot = alloc_slot(&name, &mut name_to_slot, &mut slot_names, &mut constants);
        input_names.push(name);
        input_slots.push(slot);
    }

    // Count how many nodes reference each tensor name (used to safely consume & drop raw i8 weights
    // after prepacking them for MatMulInteger).
    let mut ref_counts: HashMap<String, usize> = HashMap::new();
    for node in &graph.node {
        for inp in &node.input {
            if !inp.is_empty() {
                *ref_counts.entry(inp.clone()).or_insert(0) += 1;
            }
        }
    }

    let mut defined_in_graph: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for (s, c) in constants.iter().enumerate() {
        if c.is_some() {
            defined_in_graph.insert(s);
        }
    }
    for &s in &input_slots {
        defined_in_graph.insert(s);
    }

    let mut captured_inputs: Vec<(String, usize)> = Vec::new();
    let mut nodes: Vec<CompiledNode> = Vec::with_capacity(graph.node.len());

    for node in graph.node {
        let op_type = node.op_type.as_deref().unwrap_or("");
        let mut in_slots = Vec::with_capacity(node.input.len());
        for inp in &node.input {
            if inp.is_empty() {
                in_slots.push(None);
            } else {
                let s = alloc_slot(inp, &mut name_to_slot, &mut slot_names, &mut constants);
                if is_subgraph
                    && !defined_in_graph.contains(&s)
                    && !captured_inputs.iter().any(|(_, id)| *id == s)
                {
                    captured_inputs.push((inp.clone(), s));
                }
                in_slots.push(Some(s));
            }
        }

        let mut out_slots = Vec::with_capacity(node.output.len());
        for out in &node.output {
            if out.is_empty() {
                out_slots.push(None);
            } else {
                let s = alloc_slot(out, &mut name_to_slot, &mut slot_names, &mut constants);
                defined_in_graph.insert(s);
                out_slots.push(Some(s));
            }
        }

        let compiled_op = compile_op(
            op_type,
            &node,
            &in_slots,
            &mut constants,
            &ref_counts,
            gemm_u8_i8,
        )?;
        nodes.push(CompiledNode {
            op: compiled_op,
            inputs: in_slots,
            outputs: out_slots,
        });
    }

    let mut output_names = Vec::with_capacity(graph.output.len());
    let mut output_slots = Vec::with_capacity(graph.output.len());
    for vo in graph.output {
        let name = vo.name.unwrap_or_default();
        let slot = alloc_slot(&name, &mut name_to_slot, &mut slot_names, &mut constants);
        output_names.push(name);
        output_slots.push(slot);
    }

    let num_slots = slot_names.len();
    let mut last_use = vec![0usize; num_slots];
    for (node_idx, node) in nodes.iter().enumerate() {
        for &in_slot in node.inputs.iter().flatten() {
            last_use[in_slot] = node_idx;
        }
        if let CompiledOp::If {
            then_branch,
            else_branch,
        } = &node.op
        {
            for (cap_name, _) in then_branch
                .captured_inputs
                .iter()
                .chain(else_branch.captured_inputs.iter())
            {
                if let Some(&parent_slot) = name_to_slot.get(cap_name) {
                    last_use[parent_slot] = last_use[parent_slot].max(node_idx);
                }
            }
        }
    }
    // Never reclaim graph outputs or constants.
    for &out_slot in &output_slots {
        last_use[out_slot] = usize::MAX;
    }
    for (slot, c) in constants.iter().enumerate() {
        if c.is_some() {
            last_use[slot] = usize::MAX;
        }
    }

    Ok(CompiledGraph {
        num_slots,
        input_names,
        input_slots,
        output_names,
        output_slots,
        slot_names,
        constants,
        nodes,
        last_use,
        captured_inputs,
    })
}

fn estimate_tensor_bytes(t: &OnnxTensor) -> usize {
    match &t.data {
        TensorData::F32(v) => v.len() * 4,
        TensorData::I64(v) => v.len() * 8,
        TensorData::I32(v) => v.len() * 4,
        TensorData::U8(v) => v.len(),
        TensorData::I8(v) => v.len(),
        TensorData::Bool(v) => v.len(),
    }
}

fn estimate_graph_weight_bytes(graph: &CompiledGraph) -> usize {
    let mut total = 0usize;
    for c in graph.constants.iter().flatten() {
        total += estimate_tensor_bytes(c);
    }
    for node in &graph.nodes {
        match &node.op {
            CompiledOp::MatMulInteger {
                prepacked_b: Some(pb),
            } => {
                total += pb.raw_bytes + pb.b_zero_point.len();
            }
            CompiledOp::Constant { tensor } => {
                total += estimate_tensor_bytes(tensor);
            }
            CompiledOp::If {
                then_branch,
                else_branch,
            } => {
                total += estimate_graph_weight_bytes(then_branch);
                total += estimate_graph_weight_bytes(else_branch);
            }
            _ => {}
        }
    }
    total
}

fn find_attr<'a>(node: &'a NodeProto, name: &str) -> Option<&'a AttributeProto> {
    node.attribute
        .iter()
        .find(|a| a.name.as_deref() == Some(name))
}

fn compile_op(
    op_type: &str,
    node: &NodeProto,
    in_slots: &[Option<usize>],
    constants: &mut [Option<OnnxTensor>],
    ref_counts: &HashMap<String, usize>,
    gemm_u8_i8: &GemmExecutor<u8, i8, i32>,
) -> Result<CompiledOp, OnnxError> {
    match op_type {
        "Add" => Ok(CompiledOp::Add),
        "Sub" => Ok(CompiledOp::Sub),
        "Mul" => Ok(CompiledOp::Mul),
        "Div" => Ok(CompiledOp::Div),
        "Pow" => Ok(CompiledOp::Pow),
        "Neg" => Ok(CompiledOp::Neg),
        "Equal" => Ok(CompiledOp::Equal),
        "Where" => Ok(CompiledOp::Where),
        "Identity" => Ok(CompiledOp::Identity),
        "Sigmoid" => Ok(CompiledOp::Sigmoid),
        "Tanh" => Ok(CompiledOp::Tanh),
        "Relu" => Ok(CompiledOp::Relu),
        "Shape" => Ok(CompiledOp::Shape),
        "Reshape" => Ok(CompiledOp::Reshape),
        "Unsqueeze" => Ok(CompiledOp::Unsqueeze),
        "Squeeze" => Ok(CompiledOp::Squeeze),
        "Expand" => Ok(CompiledOp::Expand),
        "Tile" => Ok(CompiledOp::Tile),
        "Slice" => Ok(CompiledOp::Slice),
        "Range" => Ok(CompiledOp::Range),
        "DynamicQuantizeLinear" => Ok(CompiledOp::DynamicQuantizeLinear),
        "MatMul" => Ok(CompiledOp::MatMul),
        "Cast" => {
            let to = find_attr(node, "to")
                .and_then(|a| a.i)
                .ok_or_else(|| OnnxError::Parse("Cast missing 'to' attribute".to_string()))?;
            Ok(CompiledOp::Cast {
                to: DataType(to as i32),
            })
        }
        "Constant" => {
            let attr = find_attr(node, "value")
                .ok_or_else(|| OnnxError::Parse("Constant missing 'value' attribute".to_string()))?;
            let tp = attr
                .t
                .clone()
                .ok_or_else(|| OnnxError::Parse("Constant 'value' is not a tensor".to_string()))?;
            Ok(CompiledOp::Constant {
                tensor: parse_tensor_proto(tp)?,
            })
        }
        "Transpose" => {
            let perm = find_attr(node, "perm")
                .map(|a| a.ints.iter().map(|&v| v as usize).collect())
                .unwrap_or_default();
            Ok(CompiledOp::Transpose { perm })
        }
        "Concat" => {
            let axis = find_attr(node, "axis").and_then(|a| a.i).unwrap_or(0);
            Ok(CompiledOp::Concat { axis })
        }
        "Split" => {
            let axis = find_attr(node, "axis").and_then(|a| a.i).unwrap_or(0);
            let split_sizes = find_attr(node, "split")
                .filter(|a| !a.ints.is_empty())
                .map(|a| a.ints.iter().map(|&v| v as usize).collect());
            Ok(CompiledOp::Split { axis, split_sizes })
        }
        "Gather" => {
            let axis = find_attr(node, "axis").and_then(|a| a.i).unwrap_or(0);
            Ok(CompiledOp::Gather { axis })
        }
        "GatherElements" => {
            let axis = find_attr(node, "axis").and_then(|a| a.i).unwrap_or(0);
            Ok(CompiledOp::GatherElements { axis })
        }
        "ReduceMean" => {
            let axes = find_attr(node, "axes")
                .map(|a| a.ints.clone())
                .unwrap_or_default();
            let keepdims = find_attr(node, "keepdims").and_then(|a| a.i).unwrap_or(1) != 0;
            Ok(CompiledOp::ReduceMean { axes, keepdims })
        }
        "ReduceSum" => {
            let keepdims = find_attr(node, "keepdims").and_then(|a| a.i).unwrap_or(1) != 0;
            let noop_with_empty_axes = find_attr(node, "noop_with_empty_axes")
                .and_then(|a| a.i)
                .unwrap_or(0)
                != 0;
            Ok(CompiledOp::ReduceSum {
                keepdims,
                noop_with_empty_axes,
            })
        }
        "CumSum" => {
            let exclusive = find_attr(node, "exclusive").and_then(|a| a.i).unwrap_or(0) != 0;
            let reverse = find_attr(node, "reverse").and_then(|a| a.i).unwrap_or(0) != 0;
            Ok(CompiledOp::CumSum { exclusive, reverse })
        }
        "Softmax" => {
            let axis = find_attr(node, "axis").and_then(|a| a.i).unwrap_or(-1);
            Ok(CompiledOp::Softmax { axis })
        }
        "Gemm" => {
            let alpha = find_attr(node, "alpha").and_then(|a| a.f).unwrap_or(1.0);
            let beta = find_attr(node, "beta").and_then(|a| a.f).unwrap_or(1.0);
            let trans_a = find_attr(node, "transA").and_then(|a| a.i).unwrap_or(0) != 0;
            let trans_b = find_attr(node, "transB").and_then(|a| a.i).unwrap_or(0) != 0;
            Ok(CompiledOp::Gemm {
                alpha,
                beta,
                trans_a,
                trans_b,
            })
        }
        "MatMulInteger" => {
            // Prepack constant 2D i8 RHS weights once at load time and drop raw bytes to keep RAM minimal.
            let mut prepacked_b = None;
            if let Some(Some(b_slot)) = in_slots.get(1) {
                let can_prepack = constants[*b_slot].as_ref().is_some_and(|t| {
                    t.shape.len() == 2 && matches!(t.data, TensorData::I8(_))
                });
                let b_zp_const = match in_slots.get(3).and_then(|&s| s) {
                    Some(zp_slot) => constants[zp_slot].as_ref(),
                    None => None,
                };
                let zp_ready = in_slots.get(3).and_then(|&s| s).is_none() || b_zp_const.is_some();

                if can_prepack && zp_ready {
                    let b_ref = constants[*b_slot].as_ref().unwrap();
                    let k = b_ref.shape[0];
                    let n = b_ref.shape[1];
                    let b_slice = b_ref.as_i8()?;
                    let mat = NdTensorView::from_data([k, n], b_slice);
                    let packed = gemm_u8_i8.prepack_b(mat);

                    let b_zero_point = match b_zp_const {
                        Some(zp_t) => {
                            let z = zp_t.as_i8()?;
                            if z.len() == 1 {
                                vec![z[0]; n]
                            } else if z.len() == n {
                                z.to_vec()
                            } else {
                                return Err(OnnxError::Parse(format!(
                                    "unexpected MatMulInteger b_zero_point len {} for N={n}",
                                    z.len()
                                )));
                            }
                        }
                        None => vec![0i8; n],
                    };

                    prepacked_b = Some(PrepackedInt8B {
                        packed,
                        b_zero_point,
                        cols: n,
                        raw_bytes: k * n,
                    });

                    // Free the raw i8 weight buffer if no other node references it.
                    if let Some(b_name) = node.input.get(1) {
                        if ref_counts.get(b_name).copied().unwrap_or(0) <= 1 {
                            constants[*b_slot] = None;
                        }
                    }
                }
            }
            Ok(CompiledOp::MatMulInteger { prepacked_b })
        }
        "Conv" => {
            let group = find_attr(node, "group").and_then(|a| a.i).unwrap_or(1) as usize;
            let pads = find_attr(node, "pads")
                .map(|a| a.ints.iter().map(|&v| v as usize).collect())
                .unwrap_or_default();
            let strides = find_attr(node, "strides")
                .map(|a| a.ints.iter().map(|&v| v as usize).collect())
                .unwrap_or_default();
            let dilations = find_attr(node, "dilations")
                .map(|a| a.ints.iter().map(|&v| v as usize).collect())
                .unwrap_or_default();
            Ok(CompiledOp::Conv {
                group,
                pads,
                strides,
                dilations,
            })
        }
        "If" => {
            let then_g = find_attr(node, "then_branch")
                .and_then(|a| a.g.clone())
                .ok_or_else(|| OnnxError::Parse("If missing 'then_branch'".to_string()))?;
            let else_g = find_attr(node, "else_branch")
                .and_then(|a| a.g.clone())
                .ok_or_else(|| OnnxError::Parse("If missing 'else_branch'".to_string()))?;
            Ok(CompiledOp::If {
                then_branch: Box::new(compile_graph(then_g, gemm_u8_i8, true)?),
                else_branch: Box::new(compile_graph(else_g, gemm_u8_i8, true)?),
            })
        }
        other => Err(OnnxError::Parse(format!("unsupported ONNX op '{other}'"))),
    }
}

fn parse_tensor_proto(tp: TensorProto) -> Result<OnnxTensor, OnnxError> {
    let shape: Vec<usize> = tp.dims.iter().map(|&d| d as usize).collect();
    let expected_len: usize = shape.iter().product();
    let dt = tp.data_type.unwrap_or(DataType::FLOAT);

    let raw = tp.raw_data.map(|cell| cell.into_inner());

    let data = match dt {
        DataType::FLOAT => {
            if let Some(bytes) = raw {
                let mut out = Vec::with_capacity(bytes.len() / 4);
                for chunk in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                TensorData::F32(out)
            } else {
                TensorData::F32(tp.float_data)
            }
        }
        DataType::INT64 => {
            if let Some(bytes) = raw {
                let mut out = Vec::with_capacity(bytes.len() / 8);
                for chunk in bytes.chunks_exact(8) {
                    out.push(i64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]));
                }
                TensorData::I64(out)
            } else {
                TensorData::I64(tp.int64_data)
            }
        }
        DataType::INT32 => {
            if let Some(bytes) = raw {
                let mut out = Vec::with_capacity(bytes.len() / 4);
                for chunk in bytes.chunks_exact(4) {
                    out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                TensorData::I32(out)
            } else {
                TensorData::I32(tp.int32_data)
            }
        }
        DataType::UINT8 => {
            if let Some(bytes) = raw {
                TensorData::U8(bytes)
            } else {
                TensorData::U8(tp.int32_data.into_iter().map(|v| v as u8).collect())
            }
        }
        DataType::INT8 => {
            if let Some(bytes) = raw {
                TensorData::I8(bytes.into_iter().map(|b| b as i8).collect())
            } else {
                TensorData::I8(tp.int32_data.into_iter().map(|v| v as i8).collect())
            }
        }
        DataType::BOOL => {
            if let Some(bytes) = raw {
                TensorData::Bool(bytes.into_iter().map(|b| b != 0).collect())
            } else {
                TensorData::Bool(tp.int32_data.into_iter().map(|v| v != 0).collect())
            }
        }
        other => {
            return Err(OnnxError::Parse(format!(
                "unsupported ONNX tensor data type {:?}",
                other
            )));
        }
    };

    let actual_len = match &data {
        TensorData::F32(v) => v.len(),
        TensorData::I64(v) => v.len(),
        TensorData::I32(v) => v.len(),
        TensorData::U8(v) => v.len(),
        TensorData::I8(v) => v.len(),
        TensorData::Bool(v) => v.len(),
    };
    if actual_len != expected_len {
        return Err(OnnxError::Parse(format!(
            "tensor length mismatch for {:?}: shape {:?} expects {expected_len}, got {actual_len}",
            tp.name, shape
        )));
    }

    Ok(OnnxTensor { shape, data })
}

/// ONNX Opset 13 `DynamicQuantizeLinear`: quantizes an `f32` tensor into `(u8, scale_f32, zp_u8)`.
pub fn dynamic_quantize_linear(
    x: &OnnxTensor,
) -> Result<(OnnxTensor, OnnxTensor, OnnxTensor), OnnxError> {
    let data = x.as_f32()?;
    let mut min_val = 0.0f32;
    let mut max_val = 0.0f32;
    for &v in data {
        if v < min_val {
            min_val = v;
        }
        if v > max_val {
            max_val = v;
        }
    }

    let range = max_val - min_val;
    if range <= 0.0 || !range.is_finite() {
        return Ok((
            OnnxTensor::from_u8(x.shape.clone(), vec![0u8; data.len()]),
            OnnxTensor::from_f32(Vec::new(), vec![1.0]),
            OnnxTensor::from_u8(Vec::new(), vec![0]),
        ));
    }

    let scale = range / 255.0;
    let inv_scale = 1.0 / scale;
    let zp_f = (-min_val * inv_scale).clamp(0.0, 255.0).round_ties_even();
    let zp = zp_f as u8;

    let mut out = Vec::with_capacity(data.len());
    for &v in data {
        let q = (v * inv_scale).round_ties_even() + zp_f;
        out.push(q.clamp(0.0, 255.0) as u8);
    }

    Ok((
        OnnxTensor::from_u8(x.shape.clone(), out),
        OnnxTensor::from_f32(Vec::new(), vec![scale]),
        OnnxTensor::from_u8(Vec::new(), vec![zp]),
    ))
}

#[derive(Clone, Copy)]
enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, OnnxError> {
    let rank = a.len().max(b.len());
    let mut out = vec![0usize; rank];
    for i in 0..rank {
        let da = if i + a.len() >= rank {
            a[i + a.len() - rank]
        } else {
            1
        };
        let db = if i + b.len() >= rank {
            b[i + b.len() - rank]
        } else {
            1
        };
        if da == db {
            out[i] = da;
        } else if da == 1 {
            out[i] = db;
        } else if db == 1 {
            out[i] = da;
        } else {
            return Err(OnnxError::Runtime(format!(
                "incompatible broadcast shapes {a:?} and {b:?}"
            )));
        }
    }
    Ok(out)
}

fn broadcast_strides(shape: &[usize], out_rank: usize) -> Vec<usize> {
    let mut strides = vec![0usize; out_rank];
    let mut stride = 1usize;
    let pad = out_rank - shape.len();
    for i in (0..shape.len()).rev() {
        let dim = shape[i];
        strides[pad + i] = if dim == 1 { 0 } else { stride };
        stride *= dim;
    }
    strides
}

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

fn broadcast_binary_slice<T: Copy, R>(
    a: &[T],
    a_shape: &[usize],
    b: &[T],
    b_shape: &[usize],
    f: impl Fn(T, T) -> R,
) -> Result<(Vec<usize>, Vec<R>), OnnxError> {
    if a_shape == b_shape {
        let out = a.iter().zip(b.iter()).map(|(&x, &y)| f(x, y)).collect();
        return Ok((a_shape.to_vec(), out));
    }
    if b.len() == 1 && !a.is_empty() {
        let bv = b[0];
        let out = a.iter().map(|&x| f(x, bv)).collect();
        return Ok((a_shape.to_vec(), out));
    }
    if a.len() == 1 && !b.is_empty() {
        let av = a[0];
        let out = b.iter().map(|&y| f(av, y)).collect();
        return Ok((b_shape.to_vec(), out));
    }

    let out_shape = broadcast_shape(a_shape, b_shape)?;
    let out_len: usize = out_shape.iter().product();
    if out_len == 0 {
        return Ok((out_shape, Vec::new()));
    }

    // Fast path: 1D trailing-axis bias broadcast (e.g. [..., D] + [D]).
    if b_shape.len() == 1 && out_shape.last() == Some(&b_shape[0]) && a_shape == out_shape.as_slice() {
        let d = b_shape[0];
        let mut out = Vec::with_capacity(out_len);
        for chunk in a.chunks_exact(d) {
            for (&x, &y) in chunk.iter().zip(b.iter()) {
                out.push(f(x, y));
            }
        }
        return Ok((out_shape, out));
    }

    let rank = out_shape.len();
    let sa = broadcast_strides(a_shape, rank);
    let sb = broadcast_strides(b_shape, rank);
    let mut out = Vec::with_capacity(out_len);
    let mut coord = vec![0usize; rank];
    let mut idx_a = 0usize;
    let mut idx_b = 0usize;

    for _ in 0..out_len {
        out.push(f(a[idx_a], b[idx_b]));
        for d in (0..rank).rev() {
            coord[d] += 1;
            idx_a += sa[d];
            idx_b += sb[d];
            if coord[d] < out_shape[d] {
                break;
            }
            coord[d] = 0;
            idx_a -= sa[d] * out_shape[d];
            idx_b -= sb[d] * out_shape[d];
        }
    }

    Ok((out_shape, out))
}

fn eval_binary_arith(a: &OnnxTensor, b: &OnnxTensor, op: ArithOp) -> Result<OnnxTensor, OnnxError> {
    match (&a.data, &b.data) {
        (TensorData::F32(av), TensorData::F32(bv)) => {
            let (shape, out) = match op {
                ArithOp::Add => broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x + y)?,
                ArithOp::Sub => broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x - y)?,
                ArithOp::Mul => broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x * y)?,
                ArithOp::Div => broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x / y)?,
            };
            Ok(OnnxTensor::from_f32(shape, out))
        }
        (TensorData::I64(av), TensorData::I64(bv)) => {
            let (shape, out) = match op {
                ArithOp::Add => broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x + y)?,
                ArithOp::Sub => broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x - y)?,
                ArithOp::Mul => broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x * y)?,
                ArithOp::Div => broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x / y)?,
            };
            Ok(OnnxTensor::from_i64(shape, out))
        }
        (TensorData::I32(av), TensorData::I32(bv)) => {
            let (shape, out) = match op {
                ArithOp::Add => broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x + y)?,
                ArithOp::Sub => broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x - y)?,
                ArithOp::Mul => broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x * y)?,
                ArithOp::Div => broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x / y)?,
            };
            Ok(OnnxTensor::from_i32(shape, out))
        }
        _ => Err(OnnxError::Runtime(
            "mismatched or unsupported tensor dtypes in binary arithmetic".to_string(),
        )),
    }
}

fn eval_pow(a: &OnnxTensor, b: &OnnxTensor) -> Result<OnnxTensor, OnnxError> {
    let av = a.as_f32()?;
    let bv = match &b.data {
        TensorData::F32(v) => v.clone(),
        TensorData::I64(v) => v.iter().map(|&x| x as f32).collect(),
        TensorData::I32(v) => v.iter().map(|&x| x as f32).collect(),
        _ => return Err(OnnxError::Runtime("unsupported Pow exponent dtype".to_string())),
    };
    let (shape, out) = broadcast_binary_slice(av, &a.shape, &bv, &b.shape, |x, y| x.powf(y))?;
    Ok(OnnxTensor::from_f32(shape, out))
}

fn eval_neg(a: &OnnxTensor) -> Result<OnnxTensor, OnnxError> {
    match &a.data {
        TensorData::F32(v) => Ok(OnnxTensor::from_f32(
            a.shape.clone(),
            v.iter().map(|&x| -x).collect(),
        )),
        TensorData::I64(v) => Ok(OnnxTensor::from_i64(
            a.shape.clone(),
            v.iter().map(|&x| -x).collect(),
        )),
        TensorData::I32(v) => Ok(OnnxTensor::from_i32(
            a.shape.clone(),
            v.iter().map(|&x| -x).collect(),
        )),
        _ => Err(OnnxError::Runtime("unsupported Neg dtype".to_string())),
    }
}

fn eval_equal(a: &OnnxTensor, b: &OnnxTensor) -> Result<OnnxTensor, OnnxError> {
    let (shape, out) = match (&a.data, &b.data) {
        (TensorData::I64(av), TensorData::I64(bv)) => {
            broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x == y)?
        }
        (TensorData::I32(av), TensorData::I32(bv)) => {
            broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x == y)?
        }
        (TensorData::F32(av), TensorData::F32(bv)) => {
            broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x == y)?
        }
        (TensorData::Bool(av), TensorData::Bool(bv)) => {
            broadcast_binary_slice(av, &a.shape, bv, &b.shape, |x, y| x == y)?
        }
        _ => return Err(OnnxError::Runtime("mismatched Equal dtypes".to_string())),
    };
    Ok(OnnxTensor::from_bool(shape, out))
}

fn eval_where(cond: &OnnxTensor, x: &OnnxTensor, y: &OnnxTensor) -> Result<OnnxTensor, OnnxError> {
    let cv = cond.as_bool()?;
    let tmp_shape = broadcast_shape(&cond.shape, &x.shape)?;
    let out_shape = broadcast_shape(&tmp_shape, &y.shape)?;
    let out_len: usize = out_shape.iter().product();
    let rank = out_shape.len();
    let sc = broadcast_strides(&cond.shape, rank);
    let sx = broadcast_strides(&x.shape, rank);
    let sy = broadcast_strides(&y.shape, rank);

    macro_rules! where_loop {
        ($xv:expr, $yv:expr, $ctor:expr) => {{
            let mut out = Vec::with_capacity(out_len);
            let mut coord = vec![0usize; rank];
            let (mut ic, mut ix, mut iy) = (0usize, 0usize, 0usize);
            for _ in 0..out_len {
                out.push(if cv[ic] { $xv[ix] } else { $yv[iy] });
                for d in (0..rank).rev() {
                    coord[d] += 1;
                    ic += sc[d];
                    ix += sx[d];
                    iy += sy[d];
                    if coord[d] < out_shape[d] {
                        break;
                    }
                    coord[d] = 0;
                    ic -= sc[d] * out_shape[d];
                    ix -= sx[d] * out_shape[d];
                    iy -= sy[d] * out_shape[d];
                }
            }
            Ok($ctor(out_shape, out))
        }};
    }

    match (&x.data, &y.data) {
        (TensorData::F32(xv), TensorData::F32(yv)) => where_loop!(xv, yv, OnnxTensor::from_f32),
        (TensorData::I64(xv), TensorData::I64(yv)) => where_loop!(xv, yv, OnnxTensor::from_i64),
        (TensorData::I32(xv), TensorData::I32(yv)) => where_loop!(xv, yv, OnnxTensor::from_i32),
        (TensorData::Bool(xv), TensorData::Bool(yv)) => where_loop!(xv, yv, OnnxTensor::from_bool),
        _ => Err(OnnxError::Runtime("mismatched Where dtypes".to_string())),
    }
}

fn eval_cast(a: &OnnxTensor, to: DataType) -> Result<OnnxTensor, OnnxError> {
    let shape = a.shape.clone();
    match to {
        DataType::FLOAT => {
            let v: Vec<f32> = match &a.data {
                TensorData::F32(x) => x.clone(),
                TensorData::I32(x) => x.iter().map(|&v| v as f32).collect(),
                TensorData::I64(x) => x.iter().map(|&v| v as f32).collect(),
                TensorData::U8(x) => x.iter().map(|&v| f32::from(v)).collect(),
                TensorData::I8(x) => x.iter().map(|&v| f32::from(v)).collect(),
                TensorData::Bool(x) => x.iter().map(|&v| if v { 1.0 } else { 0.0 }).collect(),
            };
            Ok(OnnxTensor::from_f32(shape, v))
        }
        DataType::INT64 => Ok(OnnxTensor::from_i64(shape, a.to_i64_vec()?)),
        DataType::INT32 => {
            let v: Vec<i32> = match &a.data {
                TensorData::I32(x) => x.clone(),
                TensorData::I64(x) => x.iter().map(|&v| v as i32).collect(),
                TensorData::F32(x) => x.iter().map(|&v| v as i32).collect(),
                TensorData::U8(x) => x.iter().map(|&v| i32::from(v)).collect(),
                TensorData::I8(x) => x.iter().map(|&v| i32::from(v)).collect(),
                TensorData::Bool(x) => x.iter().map(|&v| i32::from(v)).collect(),
            };
            Ok(OnnxTensor::from_i32(shape, v))
        }
        DataType::BOOL => {
            let v: Vec<bool> = match &a.data {
                TensorData::Bool(x) => x.clone(),
                TensorData::I64(x) => x.iter().map(|&v| v != 0).collect(),
                TensorData::I32(x) => x.iter().map(|&v| v != 0).collect(),
                TensorData::F32(x) => x.iter().map(|&v| v != 0.0).collect(),
                TensorData::U8(x) => x.iter().map(|&v| v != 0).collect(),
                TensorData::I8(x) => x.iter().map(|&v| v != 0).collect(),
            };
            Ok(OnnxTensor::from_bool(shape, v))
        }
        other => Err(OnnxError::Runtime(format!("unsupported Cast target {other:?}"))),
    }
}

fn eval_reshape(a: &OnnxTensor, target: &[i64]) -> Result<OnnxTensor, OnnxError> {
    let total = a.len();
    let mut new_shape = Vec::with_capacity(target.len());
    let mut infer_idx = None;
    let mut known_prod = 1usize;

    for (i, &dim) in target.iter().enumerate() {
        if dim == -1 {
            infer_idx = Some(i);
            new_shape.push(1);
        } else if dim == 0 {
            let d = *a
                .shape
                .get(i)
                .ok_or_else(|| OnnxError::Runtime("Reshape dim 0 out of range".to_string()))?;
            new_shape.push(d);
            known_prod *= d;
        } else {
            let d = dim as usize;
            new_shape.push(d);
            known_prod *= d;
        }
    }

    if let Some(idx) = infer_idx {
        if known_prod == 0 || !total.is_multiple_of(known_prod) {
            return Err(OnnxError::Runtime(format!(
                "cannot infer Reshape dim for len={total} and target={target:?}"
            )));
        }
        new_shape[idx] = total / known_prod;
    }

    Ok(OnnxTensor {
        shape: new_shape,
        data: a.data.clone(),
    })
}

fn normalize_axis(axis: i64, rank: usize) -> Result<usize, OnnxError> {
    let r = rank as i64;
    let norm = if axis < 0 { axis + r } else { axis };
    if norm < 0 || norm >= r {
        return Err(OnnxError::Runtime(format!(
            "axis {axis} out of range for rank {rank}"
        )));
    }
    Ok(norm as usize)
}

fn eval_unsqueeze(a: &OnnxTensor, axes: &[i64]) -> Result<OnnxTensor, OnnxError> {
    let out_rank = a.shape.len() + axes.len();
    let mut norm_axes: Vec<usize> = axes
        .iter()
        .map(|&ax| normalize_axis(ax, out_rank))
        .collect::<Result<_, _>>()?;
    norm_axes.sort_unstable();

    let mut new_shape = a.shape.clone();
    for ax in norm_axes {
        new_shape.insert(ax, 1);
    }
    Ok(OnnxTensor {
        shape: new_shape,
        data: a.data.clone(),
    })
}

fn eval_squeeze(a: &OnnxTensor, axes: Option<&[i64]>) -> Result<OnnxTensor, OnnxError> {
    let new_shape: Vec<usize> = match axes {
        Some(ax_list) => {
            let norm: Vec<usize> = ax_list
                .iter()
                .map(|&ax| normalize_axis(ax, a.shape.len()))
                .collect::<Result<_, _>>()?;
            a.shape
                .iter()
                .enumerate()
                .filter(|(i, _)| !norm.contains(i))
                .map(|(_, &d)| d)
                .collect()
        }
        None => a.shape.iter().copied().filter(|&d| d != 1).collect(),
    };
    Ok(OnnxTensor {
        shape: new_shape,
        data: a.data.clone(),
    })
}

fn eval_transpose(a: &OnnxTensor, perm: &[usize]) -> Result<OnnxTensor, OnnxError> {
    let rank = a.shape.len();
    let perm_vec: Vec<usize> = if perm.is_empty() {
        (0..rank).rev().collect()
    } else {
        perm.to_vec()
    };
    let out_shape: Vec<usize> = perm_vec.iter().map(|&p| a.shape[p]).collect();
    let in_strides = compute_strides(&a.shape);
    let perm_strides: Vec<usize> = perm_vec.iter().map(|&p| in_strides[p]).collect();
    let out_len: usize = out_shape.iter().product();

    macro_rules! transpose_typed {
        ($src:expr, $ctor:expr) => {{
            let mut out = Vec::with_capacity(out_len);
            if out_len > 0 {
                let mut coord = vec![0usize; rank];
                let mut src_idx = 0usize;
                for _ in 0..out_len {
                    out.push($src[src_idx]);
                    for d in (0..rank).rev() {
                        coord[d] += 1;
                        src_idx += perm_strides[d];
                        if coord[d] < out_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                        src_idx -= perm_strides[d] * out_shape[d];
                    }
                }
            }
            Ok($ctor(out_shape, out))
        }};
    }

    match &a.data {
        TensorData::F32(v) => transpose_typed!(v, OnnxTensor::from_f32),
        TensorData::I64(v) => transpose_typed!(v, OnnxTensor::from_i64),
        TensorData::I32(v) => transpose_typed!(v, OnnxTensor::from_i32),
        TensorData::U8(v) => transpose_typed!(v, OnnxTensor::from_u8),
        TensorData::I8(v) => transpose_typed!(v, OnnxTensor::from_i8),
        TensorData::Bool(v) => transpose_typed!(v, OnnxTensor::from_bool),
    }
}

fn eval_expand(a: &OnnxTensor, target: &[i64]) -> Result<OnnxTensor, OnnxError> {
    let target_usize: Vec<usize> = target.iter().map(|&d| d as usize).collect();
    let out_shape = broadcast_shape(&a.shape, &target_usize)?;
    let out_len: usize = out_shape.iter().product();
    let rank = out_shape.len();
    let sa = broadcast_strides(&a.shape, rank);

    macro_rules! expand_typed {
        ($src:expr, $ctor:expr) => {{
            let mut out = Vec::with_capacity(out_len);
            if out_len > 0 {
                let mut coord = vec![0usize; rank];
                let mut src_idx = 0usize;
                for _ in 0..out_len {
                    out.push($src[src_idx]);
                    for d in (0..rank).rev() {
                        coord[d] += 1;
                        src_idx += sa[d];
                        if coord[d] < out_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                        src_idx -= sa[d] * out_shape[d];
                    }
                }
            }
            Ok($ctor(out_shape, out))
        }};
    }

    match &a.data {
        TensorData::F32(v) => expand_typed!(v, OnnxTensor::from_f32),
        TensorData::I64(v) => expand_typed!(v, OnnxTensor::from_i64),
        TensorData::I32(v) => expand_typed!(v, OnnxTensor::from_i32),
        TensorData::U8(v) => expand_typed!(v, OnnxTensor::from_u8),
        TensorData::I8(v) => expand_typed!(v, OnnxTensor::from_i8),
        TensorData::Bool(v) => expand_typed!(v, OnnxTensor::from_bool),
    }
}

fn eval_tile(a: &OnnxTensor, repeats: &[i64]) -> Result<OnnxTensor, OnnxError> {
    let rank = a.shape.len();
    let out_shape: Vec<usize> = a
        .shape
        .iter()
        .zip(repeats.iter())
        .map(|(&d, &r)| d * (r as usize))
        .collect();
    let out_len: usize = out_shape.iter().product();
    let in_strides = compute_strides(&a.shape);

    macro_rules! tile_typed {
        ($src:expr, $ctor:expr) => {{
            let mut out = Vec::with_capacity(out_len);
            if out_len > 0 {
                let mut coord = vec![0usize; rank];
                for _ in 0..out_len {
                    let mut src_idx = 0usize;
                    for d in 0..rank {
                        src_idx += (coord[d] % a.shape[d]) * in_strides[d];
                    }
                    out.push($src[src_idx]);
                    for d in (0..rank).rev() {
                        coord[d] += 1;
                        if coord[d] < out_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
            }
            Ok($ctor(out_shape, out))
        }};
    }

    match &a.data {
        TensorData::F32(v) => tile_typed!(v, OnnxTensor::from_f32),
        TensorData::I64(v) => tile_typed!(v, OnnxTensor::from_i64),
        TensorData::I32(v) => tile_typed!(v, OnnxTensor::from_i32),
        TensorData::U8(v) => tile_typed!(v, OnnxTensor::from_u8),
        TensorData::I8(v) => tile_typed!(v, OnnxTensor::from_i8),
        TensorData::Bool(v) => tile_typed!(v, OnnxTensor::from_bool),
    }
}

fn eval_concat(inputs: &[&OnnxTensor], axis: i64) -> Result<OnnxTensor, OnnxError> {
    if inputs.is_empty() {
        return Err(OnnxError::Runtime("Concat requires at least 1 input".to_string()));
    }
    if inputs.len() == 1 {
        return Ok(inputs[0].clone());
    }
    let rank = inputs[0].shape.len();
    let ax = normalize_axis(axis, rank)?;
    let mut out_shape = inputs[0].shape.clone();
    let mut total_ax = 0usize;
    for inp in inputs {
        total_ax += inp.shape[ax];
    }
    out_shape[ax] = total_ax;

    let outer: usize = out_shape[..ax].iter().product();
    let inner: usize = out_shape[ax + 1..].iter().product();
    let out_len: usize = out_shape.iter().product();

    macro_rules! concat_typed {
        ($variant:ident, $ctor:expr) => {{
            let mut out = Vec::with_capacity(out_len);
            for o in 0..outer {
                for inp in inputs {
                    let slice = match &inp.data {
                        TensorData::$variant(v) => v.as_slice(),
                        _ => return Err(OnnxError::Runtime("Concat dtype mismatch".to_string())),
                    };
                    let chunk_len = inp.shape[ax] * inner;
                    let start = o * chunk_len;
                    out.extend_from_slice(&slice[start..start + chunk_len]);
                }
            }
            Ok($ctor(out_shape, out))
        }};
    }

    match &inputs[0].data {
        TensorData::F32(_) => concat_typed!(F32, OnnxTensor::from_f32),
        TensorData::I64(_) => concat_typed!(I64, OnnxTensor::from_i64),
        TensorData::I32(_) => concat_typed!(I32, OnnxTensor::from_i32),
        TensorData::U8(_) => concat_typed!(U8, OnnxTensor::from_u8),
        TensorData::I8(_) => concat_typed!(I8, OnnxTensor::from_i8),
        TensorData::Bool(_) => concat_typed!(Bool, OnnxTensor::from_bool),
    }
}

fn eval_split(
    a: &OnnxTensor,
    axis: i64,
    num_outputs: usize,
    split_sizes: Option<&[usize]>,
) -> Result<Vec<OnnxTensor>, OnnxError> {
    let ax = normalize_axis(axis, a.shape.len())?;
    let dim = a.shape[ax];
    let sizes: Vec<usize> = match split_sizes {
        Some(s) => s.to_vec(),
        None => {
            let base = dim / num_outputs;
            let rem = dim % num_outputs;
            (0..num_outputs)
                .map(|i| base + usize::from(i < rem))
                .collect()
        }
    };

    let outer: usize = a.shape[..ax].iter().product();
    let inner: usize = a.shape[ax + 1..].iter().product();
    let src_outer_stride = dim * inner;

    let mut results = Vec::with_capacity(sizes.len());
    let mut ax_offset = 0usize;
    for sz in sizes {
        let mut out_shape = a.shape.clone();
        out_shape[ax] = sz;
        let out_len = outer * sz * inner;
        let chunk_len = sz * inner;

        let tensor = match &a.data {
            TensorData::F32(src) => {
                let mut out = Vec::with_capacity(out_len);
                for o in 0..outer {
                    let start = o * src_outer_stride + ax_offset * inner;
                    out.extend_from_slice(&src[start..start + chunk_len]);
                }
                OnnxTensor::from_f32(out_shape, out)
            }
            TensorData::I64(src) => {
                let mut out = Vec::with_capacity(out_len);
                for o in 0..outer {
                    let start = o * src_outer_stride + ax_offset * inner;
                    out.extend_from_slice(&src[start..start + chunk_len]);
                }
                OnnxTensor::from_i64(out_shape, out)
            }
            _ => return Err(OnnxError::Runtime("unsupported Split dtype".to_string())),
        };
        results.push(tensor);
        ax_offset += sz;
    }
    Ok(results)
}

fn eval_slice(
    data: &OnnxTensor,
    starts: &[i64],
    ends: &[i64],
    axes: Option<&[i64]>,
    steps: Option<&[i64]>,
) -> Result<OnnxTensor, OnnxError> {
    let rank = data.shape.len();
    let mut ax_starts = vec![0isize; rank];
    let mut ax_steps = vec![1isize; rank];
    let mut out_shape = data.shape.clone();

    for i in 0..starts.len() {
        let ax = match axes {
            Some(a) => normalize_axis(a[i], rank)?,
            None => i,
        };
        let step = steps.map(|s| s[i]).unwrap_or(1);
        let dim = data.shape[ax] as i64;
        let mut s = starts[i];
        let mut e = ends[i];
        if s < 0 {
            s += dim;
        }
        if e < 0 {
            e += dim;
        }
        let len = if step > 0 {
            s = s.clamp(0, dim);
            e = e.clamp(0, dim);
            if e <= s {
                0usize
            } else {
                ((e - s + step - 1) / step) as usize
            }
        } else {
            s = s.clamp(-1, dim - 1);
            e = e.clamp(-1, dim - 1);
            if e >= s {
                0usize
            } else {
                let abs_step = -step;
                ((s - e + abs_step - 1) / abs_step) as usize
            }
        };
        ax_starts[ax] = s as isize;
        ax_steps[ax] = step as isize;
        out_shape[ax] = len;
    }

    let out_len: usize = out_shape.iter().product();
    let in_strides = compute_strides(&data.shape);

    macro_rules! slice_typed {
        ($src:expr, $ctor:expr) => {{
            let mut out = Vec::with_capacity(out_len);
            if out_len > 0 {
                let mut coord = vec![0usize; rank];
                for _ in 0..out_len {
                    let mut src_idx = 0usize;
                    for d in 0..rank {
                        let c = (ax_starts[d] + (coord[d] as isize) * ax_steps[d]) as usize;
                        src_idx += c * in_strides[d];
                    }
                    out.push($src[src_idx]);
                    for d in (0..rank).rev() {
                        coord[d] += 1;
                        if coord[d] < out_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
            }
            Ok($ctor(out_shape, out))
        }};
    }

    match &data.data {
        TensorData::F32(v) => slice_typed!(v, OnnxTensor::from_f32),
        TensorData::I64(v) => slice_typed!(v, OnnxTensor::from_i64),
        TensorData::I32(v) => slice_typed!(v, OnnxTensor::from_i32),
        TensorData::U8(v) => slice_typed!(v, OnnxTensor::from_u8),
        TensorData::I8(v) => slice_typed!(v, OnnxTensor::from_i8),
        TensorData::Bool(v) => slice_typed!(v, OnnxTensor::from_bool),
    }
}

fn eval_gather(data: &OnnxTensor, indices: &OnnxTensor, axis: i64) -> Result<OnnxTensor, OnnxError> {
    let ax = normalize_axis(axis, data.shape.len())?;
    let ax_dim = data.shape[ax] as i64;
    let idx_raw = indices.to_i64_vec()?;
    let idx_norm: Vec<usize> = idx_raw
        .into_iter()
        .map(|v| {
            let n = if v < 0 { v + ax_dim } else { v };
            n.clamp(0, ax_dim - 1) as usize
        })
        .collect();

    let mut out_shape = Vec::with_capacity(data.shape.len() - 1 + indices.shape.len());
    out_shape.extend_from_slice(&data.shape[..ax]);
    out_shape.extend_from_slice(&indices.shape);
    out_shape.extend_from_slice(&data.shape[ax + 1..]);

    let outer: usize = data.shape[..ax].iter().product();
    let inner: usize = data.shape[ax + 1..].iter().product();
    let src_outer_stride = data.shape[ax] * inner;
    let out_len: usize = out_shape.iter().product();

    macro_rules! gather_typed {
        ($src:expr, $ctor:expr) => {{
            let mut out = Vec::with_capacity(out_len);
            for o in 0..outer {
                let base = o * src_outer_stride;
                for &idx in &idx_norm {
                    let s = base + idx * inner;
                    out.extend_from_slice(&$src[s..s + inner]);
                }
            }
            Ok($ctor(out_shape, out))
        }};
    }

    match &data.data {
        TensorData::F32(v) => gather_typed!(v, OnnxTensor::from_f32),
        TensorData::I64(v) => gather_typed!(v, OnnxTensor::from_i64),
        TensorData::I32(v) => gather_typed!(v, OnnxTensor::from_i32),
        TensorData::U8(v) => gather_typed!(v, OnnxTensor::from_u8),
        TensorData::I8(v) => gather_typed!(v, OnnxTensor::from_i8),
        TensorData::Bool(v) => gather_typed!(v, OnnxTensor::from_bool),
    }
}

fn eval_gather_elements(
    data: &OnnxTensor,
    indices: &OnnxTensor,
    axis: i64,
) -> Result<OnnxTensor, OnnxError> {
    let rank = data.shape.len();
    let ax = normalize_axis(axis, rank)?;
    let ax_dim = data.shape[ax] as i64;
    let idx_raw = indices.to_i64_vec()?;
    let out_shape = indices.shape.clone();
    let out_len = idx_raw.len();
    let data_strides = compute_strides(&data.shape);

    macro_rules! ge_typed {
        ($src:expr, $ctor:expr) => {{
            let mut out = Vec::with_capacity(out_len);
            if out_len > 0 {
                let mut coord = vec![0usize; rank];
                for &raw_i in &idx_raw {
                    let gather_c = if raw_i < 0 { raw_i + ax_dim } else { raw_i } as usize;
                    let mut src_idx = 0usize;
                    for d in 0..rank {
                        let c = if d == ax { gather_c } else { coord[d] };
                        src_idx += c * data_strides[d];
                    }
                    out.push($src[src_idx]);
                    for d in (0..rank).rev() {
                        coord[d] += 1;
                        if coord[d] < out_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
            }
            Ok($ctor(out_shape, out))
        }};
    }

    match &data.data {
        TensorData::F32(v) => ge_typed!(v, OnnxTensor::from_f32),
        TensorData::I64(v) => ge_typed!(v, OnnxTensor::from_i64),
        TensorData::I32(v) => ge_typed!(v, OnnxTensor::from_i32),
        _ => Err(OnnxError::Runtime(
            "unsupported GatherElements dtype".to_string(),
        )),
    }
}

fn eval_range(start: &OnnxTensor, limit: &OnnxTensor, delta: &OnnxTensor) -> Result<OnnxTensor, OnnxError> {
    match (&start.data, &limit.data, &delta.data) {
        (TensorData::I64(s), TensorData::I64(l), TensorData::I64(d)) => {
            let (sv, lv, dv) = (s[0], l[0], d[0]);
            let mut out = Vec::new();
            let mut cur = sv;
            if dv > 0 {
                while cur < lv {
                    out.push(cur);
                    cur += dv;
                }
            } else if dv < 0 {
                while cur > lv {
                    out.push(cur);
                    cur += dv;
                }
            }
            Ok(OnnxTensor::from_i64(vec![out.len()], out))
        }
        (TensorData::I32(s), TensorData::I32(l), TensorData::I32(d)) => {
            let (sv, lv, dv) = (s[0], l[0], d[0]);
            let mut out = Vec::new();
            let mut cur = sv;
            if dv > 0 {
                while cur < lv {
                    out.push(cur);
                    cur += dv;
                }
            } else if dv < 0 {
                while cur > lv {
                    out.push(cur);
                    cur += dv;
                }
            }
            Ok(OnnxTensor::from_i32(vec![out.len()], out))
        }
        (TensorData::F32(s), TensorData::F32(l), TensorData::F32(d)) => {
            let (sv, lv, dv) = (s[0], l[0], d[0]);
            let n = ((lv - sv) / dv).ceil().max(0.0) as usize;
            let out: Vec<f32> = (0..n).map(|i| sv + (i as f32) * dv).collect();
            Ok(OnnxTensor::from_f32(vec![out.len()], out))
        }
        _ => Err(OnnxError::Runtime("unsupported Range dtypes".to_string())),
    }
}

fn eval_reduce_mean(a: &OnnxTensor, axes: &[i64], keepdims: bool) -> Result<OnnxTensor, OnnxError> {
    let data = a.as_f32()?;
    let rank = a.shape.len();
    let norm_axes: Vec<usize> = if axes.is_empty() {
        (0..rank).collect()
    } else {
        axes.iter()
            .map(|&ax| normalize_axis(ax, rank))
            .collect::<Result<_, _>>()?
    };

    // Fast path: single last-axis mean (used by all Zipformer layers).
    if norm_axes.len() == 1 && norm_axes[0] == rank - 1 {
        let last = a.shape[rank - 1];
        let outer = data.len() / last.max(1);
        let inv = 1.0f32 / last as f32;
        let mut out = Vec::with_capacity(outer);
        for chunk in data.chunks_exact(last) {
            let sum: f32 = chunk.iter().copied().sum();
            out.push(sum * inv);
        }
        let mut out_shape = a.shape.clone();
        if keepdims {
            out_shape[rank - 1] = 1;
        } else {
            out_shape.pop();
        }
        return Ok(OnnxTensor::from_f32(out_shape, out));
    }

    reduce_general_f32(data, &a.shape, &norm_axes, keepdims, true)
}

fn eval_reduce_sum(
    a: &OnnxTensor,
    axes: &[i64],
    keepdims: bool,
    noop_with_empty_axes: bool,
) -> Result<OnnxTensor, OnnxError> {
    if axes.is_empty() && noop_with_empty_axes {
        return Ok(a.clone());
    }
    let rank = a.shape.len();
    let norm_axes: Vec<usize> = if axes.is_empty() {
        (0..rank).collect()
    } else {
        axes.iter()
            .map(|&ax| normalize_axis(ax, rank))
            .collect::<Result<_, _>>()?
    };
    let data = a.as_f32()?;
    reduce_general_f32(data, &a.shape, &norm_axes, keepdims, false)
}

fn reduce_general_f32(
    data: &[f32],
    shape: &[usize],
    norm_axes: &[usize],
    keepdims: bool,
    is_mean: bool,
) -> Result<OnnxTensor, OnnxError> {
    let rank = shape.len();
    let mut is_reduced = vec![false; rank];
    let mut reduce_count = 1usize;
    for &ax in norm_axes {
        if !is_reduced[ax] {
            is_reduced[ax] = true;
            reduce_count *= shape[ax];
        }
    }

    let mut kept_shape = Vec::new();
    let mut out_shape = Vec::new();
    for (d, &sz) in shape.iter().enumerate() {
        if is_reduced[d] {
            kept_shape.push(1);
            if keepdims {
                out_shape.push(1);
            }
        } else {
            kept_shape.push(sz);
            out_shape.push(sz);
        }
    }
    let out_len: usize = out_shape.iter().product();
    let kept_strides = compute_strides(&kept_shape);
    let mut out = vec![0.0f32; out_len];

    if !data.is_empty() {
        let mut coord = vec![0usize; rank];
        for &val in data {
            let mut out_idx = 0usize;
            for d in 0..rank {
                if !is_reduced[d] {
                    out_idx += coord[d] * kept_strides[d];
                }
            }
            out[out_idx] += val;
            for d in (0..rank).rev() {
                coord[d] += 1;
                if coord[d] < shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
    }

    if is_mean && reduce_count > 0 {
        let inv = 1.0f32 / reduce_count as f32;
        for v in &mut out {
            *v *= inv;
        }
    }
    Ok(OnnxTensor::from_f32(out_shape, out))
}

fn eval_cumsum(
    x: &OnnxTensor,
    axis: i64,
    exclusive: bool,
    reverse: bool,
) -> Result<OnnxTensor, OnnxError> {
    let ax = normalize_axis(axis, x.shape.len())?;
    let outer: usize = x.shape[..ax].iter().product();
    let ax_len = x.shape[ax];
    let inner: usize = x.shape[ax + 1..].iter().product();
    let data = x.as_f32()?;
    let mut out = vec![0.0f32; data.len()];

    for o in 0..outer {
        let base = o * ax_len * inner;
        for i in 0..inner {
            let mut acc = 0.0f32;
            if !reverse {
                for a in 0..ax_len {
                    let idx = base + a * inner + i;
                    if exclusive {
                        out[idx] = acc;
                        acc += data[idx];
                    } else {
                        acc += data[idx];
                        out[idx] = acc;
                    }
                }
            } else {
                for a in (0..ax_len).rev() {
                    let idx = base + a * inner + i;
                    if exclusive {
                        out[idx] = acc;
                        acc += data[idx];
                    } else {
                        acc += data[idx];
                        out[idx] = acc;
                    }
                }
            }
        }
    }
    Ok(OnnxTensor::from_f32(x.shape.clone(), out))
}

fn eval_softmax(a: &OnnxTensor, axis: i64) -> Result<OnnxTensor, OnnxError> {
    let ax = normalize_axis(axis, a.shape.len())?;
    let data = a.as_f32()?;
    let outer: usize = a.shape[..ax].iter().product();
    let ax_len = a.shape[ax];
    let inner: usize = a.shape[ax + 1..].iter().product();
    let mut out = vec![0.0f32; data.len()];

    if inner == 1 {
        for o in 0..outer {
            let start = o * ax_len;
            let slice = &data[start..start + ax_len];
            let dst = &mut out[start..start + ax_len];
            let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (d, &v) in dst.iter_mut().zip(slice.iter()) {
                let e = (v - max_v).exp();
                *d = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for d in dst {
                *d *= inv;
            }
        }
    } else {
        for o in 0..outer {
            let base = o * ax_len * inner;
            for i in 0..inner {
                let mut max_v = f32::NEG_INFINITY;
                for k in 0..ax_len {
                    max_v = max_v.max(data[base + k * inner + i]);
                }
                let mut sum = 0.0f32;
                for k in 0..ax_len {
                    let idx = base + k * inner + i;
                    let e = (data[idx] - max_v).exp();
                    out[idx] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for k in 0..ax_len {
                    out[base + k * inner + i] *= inv;
                }
            }
        }
    }

    Ok(OnnxTensor::from_f32(a.shape.clone(), out))
}

fn eval_matmul_f32(
    gemm: &GemmExecutor<f32>,
    a: &OnnxTensor,
    b: &OnnxTensor,
) -> Result<OnnxTensor, OnnxError> {
    let av = a.as_f32()?;
    let bv = b.as_f32()?;
    let a_rank = a.shape.len();
    let b_rank = b.shape.len();
    if a_rank < 2 || b_rank < 2 {
        return Err(OnnxError::Runtime("MatMul requires rank >= 2".to_string()));
    }

    let m = a.shape[a_rank - 2];
    let k = a.shape[a_rank - 1];
    let bk = b.shape[b_rank - 2];
    let n = b.shape[b_rank - 1];
    if k != bk {
        return Err(OnnxError::Runtime(format!(
            "MatMul K mismatch: {:?} x {:?}",
            a.shape, b.shape
        )));
    }

    let a_batch = &a.shape[..a_rank - 2];
    let b_batch = &b.shape[..b_rank - 2];
    let out_batch = broadcast_shape(a_batch, b_batch)?;
    let batch_count: usize = out_batch.iter().product();

    let mut out_shape = out_batch.clone();
    out_shape.push(m);
    out_shape.push(n);

    let out_mat_size = m * n;
    let a_mat_size = m * k;
    let b_mat_size = k * n;
    let mut out = vec![0.0f32; batch_count * out_mat_size];

    let b_rank_out = out_batch.len();
    let sa = broadcast_strides(a_batch, b_rank_out);
    let sb = broadcast_strides(b_batch, b_rank_out);
    let mut coord = vec![0usize; b_rank_out];
    let mut a_bidx = 0usize;
    let mut b_bidx = 0usize;

    for bi in 0..batch_count {
        let a_slice = &av[a_bidx * a_mat_size..(a_bidx + 1) * a_mat_size];
        let b_slice = &bv[b_bidx * b_mat_size..(b_bidx + 1) * b_mat_size];
        let out_slice = &mut out[bi * out_mat_size..(bi + 1) * out_mat_size];

        gemm.gemm(
            out_slice,
            GemmInputA::Unpacked(NdTensorView::from_data([m, k], a_slice)),
            GemmInputB::Unpacked(NdTensorView::from_data([k, n], b_slice)),
            GemmOptions {
                alpha: 1.0,
                beta: 0.0,
                bias: None,
                a_quant: None,
                b_quant: None,
            },
        )
        .map_err(|e| OnnxError::Runtime(format!("f32 GEMM failed: {e:?}")))?;

        for d in (0..b_rank_out).rev() {
            coord[d] += 1;
            a_bidx += sa[d];
            b_bidx += sb[d];
            if coord[d] < out_batch[d] {
                break;
            }
            coord[d] = 0;
            a_bidx -= sa[d] * out_batch[d];
            b_bidx -= sb[d] * out_batch[d];
        }
    }

    Ok(OnnxTensor::from_f32(out_shape, out))
}

#[allow(clippy::too_many_arguments)]
fn eval_gemm_f32(
    gemm: &GemmExecutor<f32>,
    a: &OnnxTensor,
    b: &OnnxTensor,
    c: Option<&OnnxTensor>,
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
) -> Result<OnnxTensor, OnnxError> {
    let a_t = if trans_a {
        eval_transpose(a, &[1, 0])?
    } else {
        a.clone()
    };
    let b_t = if trans_b {
        eval_transpose(b, &[1, 0])?
    } else {
        b.clone()
    };

    let m = a_t.shape[0];
    let k = a_t.shape[1];
    let n = b_t.shape[1];
    let mut out = vec![0.0f32; m * n];

    let bias_vec = if beta == 1.0 {
        if let Some(ct) = c {
            let cv = ct.as_f32()?;
            if cv.len() == n {
                Some(BiasVector::Row(cv))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    gemm.gemm(
        &mut out,
        GemmInputA::Unpacked(NdTensorView::from_data([m, k], a_t.as_f32()?)),
        GemmInputB::Unpacked(NdTensorView::from_data([k, n], b_t.as_f32()?)),
        GemmOptions {
            alpha,
            beta: 0.0,
            bias: bias_vec,
            a_quant: None,
            b_quant: None,
        },
    )
    .map_err(|e| OnnxError::Runtime(format!("Gemm failed: {e:?}")))?;

    let mut res = OnnxTensor::from_f32(vec![m, n], out);
    if bias_vec.is_none() {
        if let Some(ct) = c {
            if beta != 0.0 {
                let scaled_c = if (beta - 1.0).abs() < 1e-7 {
                    ct.clone()
                } else {
                    let v: Vec<f32> = ct.as_f32()?.iter().map(|&x| x * beta).collect();
                    OnnxTensor::from_f32(ct.shape.clone(), v)
                };
                res = eval_binary_arith(&res, &scaled_c, ArithOp::Add)?;
            }
        }
    }
    Ok(res)
}

fn eval_matmul_integer_prepacked(
    gemm: &GemmExecutor<u8, i8, i32>,
    a: &OnnxTensor,
    pb: &PrepackedInt8B,
    a_zp: Option<&OnnxTensor>,
) -> Result<OnnxTensor, OnnxError> {
    let av = a.as_u8()?;
    let rank = a.shape.len();
    let k = a.shape[rank - 1];
    let m: usize = a.shape[..rank - 1].iter().product();
    let n = pb.cols;

    let mut out_shape = a.shape[..rank - 1].to_vec();
    out_shape.push(n);

    let a_zp_val = match a_zp {
        Some(t) => t.as_u8()?[0],
        None => 0u8,
    };
    let a_zps = vec![a_zp_val; m];
    let mut out = vec![0i32; m * n];

    gemm.gemm(
        &mut out,
        GemmInputA::Unpacked(NdTensorView::from_data([m, k], av)),
        GemmInputB::Packed(&pb.packed),
        GemmOptions {
            alpha: 1.0,
            beta: 0,
            bias: None,
            a_quant: Some(QuantParams { zero_point: &a_zps }),
            b_quant: Some(QuantParams {
                zero_point: &pb.b_zero_point,
            }),
        },
    )
    .map_err(|e| OnnxError::Runtime(format!("MatMulInteger prepacked failed: {e:?}")))?;

    Ok(OnnxTensor::from_i32(out_shape, out))
}

fn eval_matmul_integer_unpacked(
    gemm: &GemmExecutor<u8, i8, i32>,
    a: &OnnxTensor,
    b: &OnnxTensor,
    a_zp: Option<&OnnxTensor>,
    b_zp: Option<&OnnxTensor>,
) -> Result<OnnxTensor, OnnxError> {
    let av = a.as_u8()?;
    let bv = b.as_i8()?;
    let rank = a.shape.len();
    let k = a.shape[rank - 1];
    let m: usize = a.shape[..rank - 1].iter().product();
    let n = b.shape[b.shape.len() - 1];

    let mut out_shape = a.shape[..rank - 1].to_vec();
    out_shape.push(n);

    let a_zp_val = match a_zp {
        Some(t) => t.as_u8()?[0],
        None => 0u8,
    };
    let a_zps = vec![a_zp_val; m];
    let b_zps = match b_zp {
        Some(t) => {
            let z = t.as_i8()?;
            if z.len() == 1 {
                vec![z[0]; n]
            } else {
                z.to_vec()
            }
        }
        None => vec![0i8; n],
    };

    let mut out = vec![0i32; m * n];
    gemm.gemm(
        &mut out,
        GemmInputA::Unpacked(NdTensorView::from_data([m, k], av)),
        GemmInputB::Unpacked(NdTensorView::from_data([k, n], bv)),
        GemmOptions {
            alpha: 1.0,
            beta: 0,
            bias: None,
            a_quant: Some(QuantParams { zero_point: &a_zps }),
            b_quant: Some(QuantParams { zero_point: &b_zps }),
        },
    )
    .map_err(|e| OnnxError::Runtime(format!("MatMulInteger unpacked failed: {e:?}")))?;

    Ok(OnnxTensor::from_i32(out_shape, out))
}

#[allow(clippy::too_many_arguments)]
fn eval_conv_f32(
    gemm: &GemmExecutor<f32>,
    x: &OnnxTensor,
    w: &OnnxTensor,
    bias: Option<&OnnxTensor>,
    group: usize,
    pads: &[usize],
    strides: &[usize],
    dilations: &[usize],
) -> Result<OnnxTensor, OnnxError> {
    let xv = x.as_f32()?;
    let wv = w.as_f32()?;
    let bv = match bias {
        Some(b) => Some(b.as_f32()?),
        None => None,
    };

    match x.shape.len() {
        3 => {
            // 1D Convolution: X [N, C_in, L_in], W [C_out, C_in/G, K]
            let (n, c_in, l_in) = (x.shape[0], x.shape[1], x.shape[2]);
            let (c_out, c_in_g, k) = (w.shape[0], w.shape[1], w.shape[2]);
            let pad_l = pads.first().copied().unwrap_or(0);
            let pad_r = pads.get(1).copied().unwrap_or(pad_l);
            let stride = strides.first().copied().unwrap_or(1);
            let dilation = dilations.first().copied().unwrap_or(1);
            let eff_k = dilation * (k - 1) + 1;
            let l_out = (l_in + pad_l + pad_r - eff_k) / stride + 1;
            let mut out = vec![0.0f32; n * c_out * l_out];

            // Fast path 1: pointwise 1D conv (K=1, group=1, stride=1, pad=0).
            if k == 1 && group == 1 && stride == 1 && pad_l == 0 && pad_r == 0 {
                for b in 0..n {
                    let x_mat = &xv[b * c_in * l_in..(b + 1) * c_in * l_in];
                    let o_mat = &mut out[b * c_out * l_out..(b + 1) * c_out * l_out];
                    gemm.gemm(
                        o_mat,
                        GemmInputA::Unpacked(NdTensorView::from_data([c_out, c_in], wv)),
                        GemmInputB::Unpacked(NdTensorView::from_data([c_in, l_in], x_mat)),
                        GemmOptions {
                            alpha: 1.0,
                            beta: 0.0,
                            bias: bv.map(BiasVector::Column),
                            a_quant: None,
                            b_quant: None,
                        },
                    )
                    .map_err(|e| OnnxError::Runtime(format!("Conv1D pointwise GEMM failed: {e:?}")))?;
                }
                return Ok(OnnxTensor::from_f32(vec![n, c_out, l_out], out));
            }

            // Fast path 2: depthwise 1D conv (group == c_in == c_out, stride=1, dilation=1, pad=0).
            if group == c_in && c_in == c_out && stride == 1 && dilation == 1 && pad_l == 0 && pad_r == 0 {
                for b in 0..n {
                    for c in 0..c_out {
                        let x_ch = &xv[(b * c_in + c) * l_in..(b * c_in + c + 1) * l_in];
                        let w_ch = &wv[c * k..(c + 1) * k];
                        let o_ch = &mut out[(b * c_out + c) * l_out..(b * c_out + c + 1) * l_out];
                        let bias_c = bv.map(|b_slice| b_slice[c]).unwrap_or(0.0);
                        for t in 0..l_out {
                            let mut sum = bias_c;
                            let x_win = &x_ch[t..t + k];
                            for (&xv_i, &wv_i) in x_win.iter().zip(w_ch.iter()) {
                                sum += xv_i * wv_i;
                            }
                            o_ch[t] = sum;
                        }
                    }
                }
                return Ok(OnnxTensor::from_f32(vec![n, c_out, l_out], out));
            }

            // General grouped 1D conv (handles decoder group=128, c_in_g=4, k=2, etc.).
            let c_out_g = c_out / group;
            for b in 0..n {
                for g in 0..group {
                    for oc_l in 0..c_out_g {
                        let oc = g * c_out_g + oc_l;
                        let bias_c = bv.map(|b_slice| b_slice[oc]).unwrap_or(0.0);
                        for t in 0..l_out {
                            let mut sum = bias_c;
                            for ic_l in 0..c_in_g {
                                let ic = g * c_in_g + ic_l;
                                let x_base = (b * c_in + ic) * l_in;
                                let w_base = (oc * c_in_g + ic_l) * k;
                                for ki in 0..k {
                                    let pos = (t * stride + ki * dilation) as isize - pad_l as isize;
                                    if pos >= 0 && (pos as usize) < l_in {
                                        sum += xv[x_base + pos as usize] * wv[w_base + ki];
                                    }
                                }
                            }
                            out[(b * c_out + oc) * l_out + t] = sum;
                        }
                    }
                }
            }
            Ok(OnnxTensor::from_f32(vec![n, c_out, l_out], out))
        }
        4 => {
            // 2D Convolution via im2col + f32 GEMM: X [N, C_in, H, W], W [C_out, C_in/G, KH, KW].
            let (n, c_in, h_in, w_in) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
            let (c_out, c_in_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
            if group != 1 || c_in_g != c_in {
                return Err(OnnxError::Runtime(
                    "grouped 2D Conv not supported".to_string(),
                ));
            }
            let pad_t = pads.first().copied().unwrap_or(0);
            let pad_l = pads.get(1).copied().unwrap_or(pad_t);
            let pad_b = pads.get(2).copied().unwrap_or(pad_t);
            let pad_r = pads.get(3).copied().unwrap_or(pad_l);
            let sh = strides.first().copied().unwrap_or(1);
            let sw = strides.get(1).copied().unwrap_or(sh);
            let dh = dilations.first().copied().unwrap_or(1);
            let dw = dilations.get(1).copied().unwrap_or(dh);

            let h_out = (h_in + pad_t + pad_b - (dh * (kh - 1) + 1)) / sh + 1;
            let w_out = (w_in + pad_l + pad_r - (dw * (kw - 1) + 1)) / sw + 1;
            let k_dim = c_in * kh * kw;
            let spatial_out = h_out * w_out;

            let mut out = vec![0.0f32; n * c_out * spatial_out];
            let mut col = vec![0.0f32; k_dim * spatial_out];

            for b in 0..n {
                col.fill(0.0);
                for c in 0..c_in {
                    let x_c_base = (b * c_in + c) * h_in * w_in;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let row = (c * kh + ky) * kw + kx;
                            let row_base = row * spatial_out;
                            for oy in 0..h_out {
                                let iy = (oy * sh + ky * dh) as isize - pad_t as isize;
                                if iy < 0 || iy >= h_in as isize {
                                    continue;
                                }
                                let iy_u = iy as usize;
                                for ox in 0..w_out {
                                    let ix = (ox * sw + kx * dw) as isize - pad_l as isize;
                                    if ix >= 0 && ix < w_in as isize {
                                        col[row_base + oy * w_out + ox] =
                                            xv[x_c_base + iy_u * w_in + ix as usize];
                                    }
                                }
                            }
                        }
                    }
                }

                let o_mat = &mut out[b * c_out * spatial_out..(b + 1) * c_out * spatial_out];
                gemm.gemm(
                    o_mat,
                    GemmInputA::Unpacked(NdTensorView::from_data([c_out, k_dim], wv)),
                    GemmInputB::Unpacked(NdTensorView::from_data([k_dim, spatial_out], col.as_slice())),
                    GemmOptions {
                        alpha: 1.0,
                        beta: 0.0,
                        bias: bv.map(BiasVector::Column),
                        a_quant: None,
                        b_quant: None,
                    },
                )
                .map_err(|e| OnnxError::Runtime(format!("Conv2D im2col GEMM failed: {e:?}")))?;
            }

            Ok(OnnxTensor::from_f32(vec![n, c_out, h_out, w_out], out))
        }
        r => Err(OnnxError::Runtime(format!("unsupported Conv rank {r}"))),
    }
}

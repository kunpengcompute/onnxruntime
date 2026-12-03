# Feature Introduction

<!-- md-trans-meta sourceCommit=eac733aa61bca3e6ade31a9e070dfc67cc048a88 translatedAt=2026-11-30T08:58:34.403Z pushedAt=2026-12-01T01:07:09.484Z -->

This document describes the graph optimization and parallel scheduling optimization of Kunpeng ONNX Runtime. It focuses on principle explanation and is intended for technical decision-makers and R&D personnel who need to evaluate the value of the optimizations.

## ONNX Runtime Graph Optimization

### Overview

Kunpeng ONNX Runtime focuses on models in search, recommendation, and advertising scenarios. To improve inference performance, the ONNX Runtime graph optimization feature patch is released. Based on open-source ONNX Runtime v1.26.0, Kunpeng ONNX Runtime is integrated through source code patches and linking of the Execution Provider (EP). On top of the open-source version, it adds three common subgraph pattern recognition and fusion capabilities, and implements high-performance fused operators with Kunpeng-affinity optimizations.<br>
Kunpeng ONNX Runtime currently supports the following operators:

- LayerNormalization
- FusedTensordotMatmul
- KdnnFusedAttention
- FusedBatchMatmulAdd
- FusedMaskedMul

>![note](./public_sys-resources/icon-note.gif) **NOTE:**
>The models to which the preceding operator optimizations apply must contain, in the computational graph, a subgraph structure matching at least one of the preceding fused operators. Otherwise, applying the preceding graph optimizations yields no benefit.

### Implementation Principles

This section describes the basic concepts and implementation principles of the ONNX Runtime graph optimization feature.

The overall process of ONNX Runtime graph optimization is shown in [**Figure 1** ONNX Runtime graph optimization process](#onnx-runtime-graph-optimization-process). During level 2 optimization, Kunpeng BoostKit identifies subgraphs of typical models and adds three graph fusion policies and the corresponding high-performance fused operators.

Subgraph identification and fusion are implemented through `ApplyImpl`. The implementation process is as follows:

1. **Control the traversal policy internally** within the method (typically traversing each node in the graph in topological order), and recursively enter subgraphs for each node first.
2. **Locate candidate subgraph entry points through anchor filtering** (for example, locking onto a specific operator type), then match the predefined node sequence hop by hop along edges (verifying `op_type`, `opset version`, `domain`, and edge index one by one).
3. After a successful match, perform **fine-grained validation** on all matched nodes (shape constraints, constant checks, and EP compatibility).
4. Perform **graph rewriting**: merge weight constants, create a fused operator node and inherit the original EP, reconnect the output edges of old nodes to the new node, and delete intermediate nodes in batches.

**Figure 1** ONNX Runtime graph optimization process <a id="onnx-runtime-graph-optimization-process"></a>

!["ONNX Runtime graph optimization process: After an ONNX model is loaded, graph optimization is enabled and four levels of optimization are performed in sequence before the model is assigned to the execution provider."](figures/graph-compilation-optimization-flow.png)

### Fused Operators

**LayerNormalization**

The subgraph of LayerNormalization is shown in [**Figure 2** LayerNormalization](#LayerNormalization). The input is `(X, Scale, Bias)`, and the computation process is:

$$
y = \frac{X - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta

$$

Where:

$$
\mu = \text{ReduceMean}(X), \quad \sigma^2 = \text{ReduceMean}((X - \mu)^2)

$$

**Figure 2** LayerNormalization <a id="LayerNormalization"></a>

!["LayerNormalization: In the blue box on the left, a computational subgraph starts from the MatMul and Add results. The output of Add splits into three paths: one computes the mean through ReduceMean; one completes variance and normalization through Sub, Mul, ReduceMean, ReduceMean, Add, Sqrt, Reciprocal, and Mul; and the third is multiplied by the normalization result through Mul and then merged with another Mul path through the final Add before output. The arrow on the right points to a LayerNormalization node."](figures/Layernorm.png)

**FusedTensordotMatmul**

The subgraph of FusedTensordotMatmul is shown in [**Figure 3** FusedTensordotMatmul](#FusedTensordotMatmul). This fused operator identifies the `tensordot(A, B, axes=([rank(A) - 1], [0]))` operation, saving redundant operations such as Reshape, Concat, and Unsqueeze to reduce operator overhead.

**Figure 3** FusedTensordotMatmul <a id="FusedTensordotMatmul"></a>

!["FusedTensordotMatmul: The blue box contains two paths. One goes through Transpose, Reshape, and Matmul; the other goes through Shape and Cast and then splits into two branches of Gather, ReduceProd, Unsqueeze, Concat, and Cast, which merge into two Reshape operations respectively. The Matmul result is output after another Reshape. The arrow on the right points to a FusedTensordotMatmul node."](figures/FusedTensordotMatmul.png)

**KdnnFusedAttention**

The subgraph of KdnnFusedAttention is shown in [**Figure 4** KdnnFusedAttention](#KdnnFusedAttention). Through pattern recognition, the original unfused attention graph structure is matched to KdnnFusedAttention, and the high-performance KDNN MultiHeadAttention kernel is invoked. A single kernel performs operations such as matmul, add, and softmax, eliminating redundant intermediate data copies, keeping hot data resident in cache, and reducing memory round trips and bandwidth consumption.

**Figure 4** KdnnFusedAttention <a id="KdnnFusedAttention"></a>

!["KdnnFusedAttention: Q and K pass through Reshape/Transpose respectively into the first Matmul, whose result passes through Mul/Div, Add, and Softmax in sequence into the second Matmul. V passes through Reshape/Transpose and then enters the second Matmul, whose output is delivered through Reshape/Transpose. The arrow below points to a KdnnFusedAttention node."](figures/KdnnFusedAttention.png)

**FusedBatchMatmulAdd**

The subgraph of FusedBatchMatmulAdd is shown in [**Figure 5** FusedBatchMatmulAdd](#FusedBatchMatmulAdd). The input of this fused operator is `(Data, Weight, Bias)`, and the computation process is:

- Rank3 main form

    Both the input `(Data, Weight, Bias)` and the output are 3-dimensional.

    $$
    \text{Out}_{i,t,n} = \text{Bias}_{i,0,n} + \sum_{k}\text{Data}_{i,t,k}*\text{Weight}_{i,k,n}
    $$

- Rank4 form

    The Rank3 kernel cannot express the additional batch dimension. In this case, the independent Rank4 form is used, corresponding to the fused operator BatchMatmulAdd4.

    $$
    \text{Out}_{i,j,t,n} = \text{Bias}_{i,j,0,n} + \sum_{k}\text{Data}_{i,j,t,k}*\text{Weight}_{i,j,k,n}
    $$

**Figure 5** FusedBatchMatmulAdd <a id="FusedBatchMatmulAdd"></a>

!["FusedBatchMatmulAdd: Data and weight enter Matmul, and the result and bias are input to Add and then output. The arrow below points to a FusedBatchMatmulAdd node."](figures/FusedBatchMatmulAdd.png)

**FusedMaskedMul**

The subgraph of FusedMaskedMul is shown in [**Figure 6** FusedMaskedMul](#FusedMaskedMul). This fused operator identifies the `MaskedMul` operation, saving redundant operations such as Equal, Unsqueeze, and Tile to reduce operator overhead.

**Figure 6** FusedMaskedMul <a id="FusedMaskedMul"></a>

!["FusedMaskedMul: ids pass through Equal, Not, Cast, Unsqueeze, and Tile in sequence to generate a mask, which is multiplied with data by Mul and then output. The arrow below points to a FusedMaskedMul node."](figures/FusedMaskedMul.png)

## ONNX Runtime Parallel Scheduling Optimization

### Overview

To improve ONNX Runtime inference performance, Kunpeng BoostKit enhances the ONNX Runtime graph execution engine. Targeting the inherent topological parallelism between nodes in the computational graph for search, recommendation, and advertising scenarios, it implements a node-level parallel scheduler, ParallelExecutor, based on reference counting.

### Implementation Principles

Assume that there is an operator execution graph as shown in [**Figure 7** Inference graph](#inference-graph). The original execution is as shown in [**Figure 8** Serial execution graph](#serial-execution-graph), where the execution order of each operator is determined to be serial before scheduling. After the Kunpeng parallel scheduler is introduced, the execution order is as shown in [**Figure 9** Parallel execution graph](#parallel-execution-graph), featuring multi-core scheduling with Kunpeng affinity.

**Figure 7** Inference graph <a id="inference-graph"></a>

!["Inference graph: A branches to B and C at the same time, and inference finally produces D."](figures/Inference.png)

**Figure 8** Serial execution graph <a id="serial-execution-graph"></a>

!["Serial execution graph: A to B to C to D"](figures/Serial.png)

**Figure 9** Parallel execution graph <a id="parallel-execution-graph"></a>

!["Parallel execution graph: A to B to D, with C executed at the same time"](figures/Parallel.png)

The scheduler uses the graph topology as the basis for scheduling and maintains an input dependency count for each node. Root nodes are directly enqueued into the ready queue. Multiple worker threads pull nodes from the shared ready queue for concurrent execution using a hybrid spin-wait policy. After a node completes, the reference count of its downstream nodes is atomically decremented, and when the count reaches zero, the downstream nodes are immediately enqueued, enabling fine-grained pipeline-style parallel scheduling across the entire graph.

## Change History

| Version | Date | Description |
| ---- | ---- | ---- |
| 01 | 2026-12-30 | This is the first official release. |

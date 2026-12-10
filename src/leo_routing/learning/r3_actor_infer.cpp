// C++17 高性能 R3 Actor 单流推理引擎（100% 数值等价于 PyTorch HeteroFlowActorCritic.masked_distribution）
//
// 设计目标：
// 1. 消除多进程采样中 CPU 单核小图推理的 Python/ATen 算子调度开销（此前占单事件 decode 约 75%）；
// 2. 利用焦点流剪枝（Focal-Flow Pruning）：只为当前决策流及其关联竞争邻居计算必要消息与路径打分，
//    完全跳过 Critic 专用 edge_init 与无关流的路径编码；
// 3. 零额外三方依赖（仅需 Python C-API 与标准 C++17 buffer 协议），跨 Linux/Windows 原生编译。

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kFlowDim = 20;
constexpr int kPathDim = 18;
constexpr int kEdgeDim = 18;
constexpr int kTermDim = 7;
constexpr int kPeDim = 4;
constexpr int kDemDim = 6;
constexpr float kLeakySlope = 0.1f;
constexpr float kLnEps = 1e-5f;

// ---------------------------------------------------------------------------
// RAII Py_buffer 封装，确保任何异常路径都不会泄漏 Python buffer 引用计数
// ---------------------------------------------------------------------------
struct PyBufferGuard {
    Py_buffer view{};
    bool active = false;

    PyBufferGuard() = default;
    PyBufferGuard(const PyBufferGuard&) = delete;
    PyBufferGuard& operator=(const PyBufferGuard&) = delete;

    ~PyBufferGuard() {
        if (active) {
            PyBuffer_Release(&view);
        }
    }

    bool acquire(PyObject* obj, int expected_itemsize) {
        if (PyObject_GetBuffer(obj, &view, PyBUF_RECORDS_RO) != 0) {
            return false;
        }
        active = true;
        if (!PyBuffer_IsContiguous(&view, 'C')) {
            PyErr_SetString(PyExc_ValueError, "r3_actor_infer: tensor 必须为 C 连续内存");
            return false;
        }
        if (expected_itemsize > 0 && view.len > 0 && view.itemsize != expected_itemsize) {
            PyErr_SetString(PyExc_TypeError, "r3_actor_infer: tensor dtype/itemsize 不匹配");
            return false;
        }
        return true;
    }

    const float* f32() const noexcept { return static_cast<const float*>(view.buf); }
    const int64_t* i64() const noexcept { return static_cast<const int64_t*>(view.buf); }
    int64_t count_f32() const noexcept { return view.len / static_cast<Py_ssize_t>(sizeof(float)); }
    int64_t count_i64() const noexcept { return view.len / static_cast<Py_ssize_t>(sizeof(int64_t)); }
};

// ---------------------------------------------------------------------------
// 权重结构体定义（全采用连续 FP32 一维数组存储，行优先 [out_dim, in_dim]）
// ---------------------------------------------------------------------------
struct LinearParam {
    int out_dim = 0;
    int in_dim = 0;
    bool has_bias = false;
    // out_dim == 1 时保留 [in_dim] 行向量；out_dim > 1 时预转置为 [in_dim, out_dim]，
    // 使 x @ W^T 按输出通道并置累加，在严格 IEEE-754 下触发 AVX-512/AVX2 FMA 向量化。
    std::vector<float> weight;
    std::vector<float> weight_t;
    std::vector<float> bias;
};

struct MlpParam {
    LinearParam l1;
    LinearParam l2;
};

struct LayerNormParam {
    int dim = 0;
    bool affine = true;
    std::vector<float> gamma;
    std::vector<float> beta;
};

struct ExtremumPoolParam {
    LinearParam attn_score;  // [1, H], no bias
    MlpParam res_proj;       // [2H -> H -> H], no bias
};

struct R3ActorWeights {
    int hidden_dim = 64;
    bool ablate_share = false;
    bool ablate_port = false;
    bool enable_alt_pool = true;
    bool enable_bottleneck_pool = true;
    bool enable_unified_head = true;

    // Actor 编码器权重
    MlpParam path_init;
    LayerNormParam norm_path_init;
    ExtremumPoolParam flow_pool_ext;
    MlpParam phi_f;
    LayerNormParam norm_flow;
    MlpParam phi_z;
    ExtremumPoolParam demand_pool_ext;
    MlpParam phi_d;
    LayerNormParam norm_demand;
    MlpParam phi_s;
    MlpParam phi_c;
    MlpParam phi_r;
    LayerNormParam norm_edge_ctx;
    ExtremumPoolParam hop_pool_ext;
    MlpParam phi_p;
    LayerNormParam norm_path;

    // 基础打分头权重
    LayerNormParam actor_flow_norm;
    LayerNormParam actor_path_norm;
    LinearParam actor_w_flow;
    LinearParam actor_w_path;
    LinearParam actor_score;
    MlpParam actor_keep_head;
    MlpParam actor_cancel_head;

    // P0-2 竞争感知统一动作头权重
    ExtremumPoolParam actor_post_cand_pool;
    MlpParam actor_keep_act_proj;
    LayerNormParam actor_keep_act_norm;
    MlpParam actor_keep_ctx_head;
    float actor_keep_uni_scale = 1.0f;
    MlpParam actor_cancel_act_proj;
    LayerNormParam actor_cancel_act_norm;
    MlpParam actor_cancel_ctx_head;
    float actor_cancel_uni_scale = 1.0f;
};

// ---------------------------------------------------------------------------
// 从 Python dict 提取并校验权重数组
// ---------------------------------------------------------------------------
bool read_f32_array(PyObject* dict, const char* key, std::vector<float>& dst, int64_t expected_len) {
    PyObject* obj = PyDict_GetItemString(dict, key);
    if (!obj) {
        PyErr_Format(PyExc_KeyError, "r3_actor_infer 缺少权重键: %s", key);
        return false;
    }
    PyBufferGuard buf;
    if (!buf.acquire(obj, static_cast<int>(sizeof(float)))) {
        return false;
    }
    int64_t n = buf.count_f32();
    if (expected_len >= 0 && n != expected_len) {
        PyErr_Format(PyExc_ValueError, "权重 %s 长度期望 %lld，实际 %lld",
                     key, static_cast<long long>(expected_len), static_cast<long long>(n));
        return false;
    }
    dst.assign(buf.f32(), buf.f32() + n);
    return true;
}

bool read_scalar_f32(PyObject* dict, const char* key, float& out) {
    PyObject* obj = PyDict_GetItemString(dict, key);
    if (!obj) {
        PyErr_Format(PyExc_KeyError, "r3_actor_infer 缺少标量权重键: %s", key);
        return false;
    }
    double v = PyFloat_AsDouble(obj);
    if (v == -1.0 && PyErr_Occurred()) {
        return false;
    }
    out = static_cast<float>(v);
    return true;
}

bool load_linear(PyObject* dict, const char* prefix, int in_dim, int out_dim, bool has_bias, LinearParam& p) {
    p.in_dim = in_dim;
    p.out_dim = out_dim;
    p.has_bias = has_bias;
    std::string w_key = std::string(prefix) + ".weight";
    if (!read_f32_array(dict, w_key.c_str(), p.weight, static_cast<int64_t>(in_dim) * out_dim)) {
        return false;
    }
    if (out_dim > 1) {
        p.weight_t.resize(static_cast<size_t>(in_dim) * out_dim);
        for (int o = 0; o < out_dim; ++o) {
            const float* src_row = p.weight.data() + static_cast<size_t>(o) * in_dim;
            for (int i = 0; i < in_dim; ++i) {
                p.weight_t[static_cast<size_t>(i) * out_dim + o] = src_row[i];
            }
        }
    } else {
        p.weight_t.clear();
    }
    if (has_bias) {
        std::string b_key = std::string(prefix) + ".bias";
        if (!read_f32_array(dict, b_key.c_str(), p.bias, out_dim)) {
            return false;
        }
    } else {
        p.bias.clear();
    }
    return true;
}

bool load_mlp(PyObject* dict, const char* prefix, int in_dim, int hid_dim, int out_dim, bool has_bias, MlpParam& m) {
    std::string p1 = std::string(prefix) + ".0";
    std::string p2 = std::string(prefix) + ".2";
    return load_linear(dict, p1.c_str(), in_dim, hid_dim, has_bias, m.l1) &&
           load_linear(dict, p2.c_str(), hid_dim, out_dim, has_bias, m.l2);
}

bool load_ln(PyObject* dict, const char* prefix, int dim, LayerNormParam& ln) {
    ln.dim = dim;
    ln.affine = true;
    std::string g_key = std::string(prefix) + ".weight";
    std::string b_key = std::string(prefix) + ".bias";
    return read_f32_array(dict, g_key.c_str(), ln.gamma, dim) &&
           read_f32_array(dict, b_key.c_str(), ln.beta, dim);
}

bool load_ext_pool(PyObject* dict, const char* prefix, int hid_dim, ExtremumPoolParam& ep) {
    std::string a_prefix = std::string(prefix) + ".attn_score";
    std::string r_prefix = std::string(prefix) + ".res_proj";
    return load_linear(dict, a_prefix.c_str(), hid_dim, 1, false, ep.attn_score) &&
           load_mlp(dict, r_prefix.c_str(), 2 * hid_dim, hid_dim, hid_dim, false, ep.res_proj);
}

// 4 路展开点积：打断单累加器标量 FMA 延迟链，用于 out_dim == 1 等标量归约
inline float dot_f32(const float* __restrict a, const float* __restrict b, int n) noexcept {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float tail = 0.0f;
    for (; i < n; ++i) {
        tail += a[i] * b[i];
    }
    return (s0 + s1) + (s2 + s3) + tail;
}

// 预转置向量化累加核：y[o] += x[i] * W^T[i, o]（各输出通道彼此无关，可直接 AVX-512 向量化）
inline void accum_segment_wt(
    const float* __restrict x, int len,
    const float* __restrict wt, int out_d,
    float* __restrict y
) noexcept {
    for (int i = 0; i < len; ++i) {
        const float xi = x[i];
        const float* __restrict row = wt + static_cast<size_t>(i) * out_d;
        for (int o = 0; o < out_d; ++o) {
            y[o] += xi * row[o];
        }
    }
}

// 4 行分块预转置累加核：每加载一次 wt[i, :] 同时更新 4 个输入样本输出向量，
// 在严格保持与单行累加相同 FP32 求和顺序下将权重带宽降至 1/4。
inline void accum_segment_wt_x4(
    const float* __restrict x0, const float* __restrict x1,
    const float* __restrict x2, const float* __restrict x3,
    int len,
    const float* __restrict wt, int out_d,
    float* __restrict y0, float* __restrict y1,
    float* __restrict y2, float* __restrict y3
) noexcept {
    for (int i = 0; i < len; ++i) {
        const float v0 = x0[i];
        const float v1 = x1[i];
        const float v2 = x2[i];
        const float v3 = x3[i];
        const float* __restrict row = wt + static_cast<size_t>(i) * out_d;
        for (int o = 0; o < out_d; ++o) {
            const float w = row[o];
            y0[o] += v0 * w;
            y1[o] += v1 * w;
            y2[o] += v2 * w;
            y3[o] += v3 * w;
        }
    }
}

// 单行线性层：y = x * W^T (+ b)
inline void linear_row(const LinearParam& p, const float* __restrict x, float* __restrict y) noexcept {
    const int in_d = p.in_dim;
    const int out_d = p.out_dim;
    if (out_d == 1) {
        float s = p.has_bias ? p.bias[0] : 0.0f;
        y[0] = s + dot_f32(x, p.weight.data(), in_d);
        return;
    }
    if (p.has_bias) {
        std::copy(p.bias.data(), p.bias.data() + out_d, y);
    } else {
        std::fill(y, y + out_d, 0.0f);
    }
    accum_segment_wt(x, in_d, p.weight_t.data(), out_d, y);
}

inline void linear_init_4(
    const LinearParam& p,
    float* __restrict y0, float* __restrict y1,
    float* __restrict y2, float* __restrict y3
) noexcept {
    const int out_d = p.out_dim;
    if (p.has_bias) {
        const float* __restrict b = p.bias.data();
        std::copy(b, b + out_d, y0);
        std::copy(b, b + out_d, y1);
        std::copy(b, b + out_d, y2);
        std::copy(b, b + out_d, y3);
    } else {
        std::fill(y0, y0 + out_d, 0.0f);
        std::fill(y1, y1 + out_d, 0.0f);
        std::fill(y2, y2 + out_d, 0.0f);
        std::fill(y3, y3 + out_d, 0.0f);
    }
}

inline void linear_rows4(
    const LinearParam& p,
    const float* __restrict x0, const float* __restrict x1,
    const float* __restrict x2, const float* __restrict x3,
    float* __restrict y0, float* __restrict y1,
    float* __restrict y2, float* __restrict y3
) noexcept {
    if (p.out_dim == 1) {
        linear_row(p, x0, y0);
        linear_row(p, x1, y1);
        linear_row(p, x2, y2);
        linear_row(p, x3, y3);
        return;
    }
    linear_init_4(p, y0, y1, y2, y3);
    accum_segment_wt_x4(x0, x1, x2, x3, p.in_dim, p.weight_t.data(), p.out_dim, y0, y1, y2, y3);
}

// 两段拼接线性输入求和等价形式（避免多余拷贝且全程走预转置 SIMD 通道）
inline void linear_row_cat2(
    const LinearParam& p,
    const float* __restrict x1, int d1,
    const float* __restrict x2, int d2,
    float* __restrict y
) noexcept {
    const int out_d = p.out_dim;
    if (out_d == 1) {
        const float* __restrict w = p.weight.data();
        float s = p.has_bias ? p.bias[0] : 0.0f;
        y[0] = s + dot_f32(x1, w, d1) + dot_f32(x2, w + d1, d2);
        return;
    }
    if (p.has_bias) {
        std::copy(p.bias.data(), p.bias.data() + out_d, y);
    } else {
        std::fill(y, y + out_d, 0.0f);
    }
    const float* wt = p.weight_t.data();
    accum_segment_wt(x1, d1, wt, out_d, y);
    accum_segment_wt(x2, d2, wt + static_cast<size_t>(d1) * out_d, out_d, y);
}

inline void linear_row_cat3(
    const LinearParam& p,
    const float* __restrict x1, int d1,
    const float* __restrict x2, int d2,
    const float* __restrict x3, int d3,
    float* __restrict y
) noexcept {
    const int out_d = p.out_dim;
    if (out_d == 1) {
        const float* __restrict w = p.weight.data();
        float s = p.has_bias ? p.bias[0] : 0.0f;
        y[0] = s + dot_f32(x1, w, d1) + dot_f32(x2, w + d1, d2) + dot_f32(x3, w + d1 + d2, d3);
        return;
    }
    if (p.has_bias) {
        std::copy(p.bias.data(), p.bias.data() + out_d, y);
    } else {
        std::fill(y, y + out_d, 0.0f);
    }
    const float* wt = p.weight_t.data();
    accum_segment_wt(x1, d1, wt, out_d, y);
    accum_segment_wt(x2, d2, wt + static_cast<size_t>(d1) * out_d, out_d, y);
    accum_segment_wt(x3, d3, wt + static_cast<size_t>(d1 + d2) * out_d, out_d, y);
}

inline void linear_row_cat4(
    const LinearParam& p,
    const float* __restrict x1, int d1,
    const float* __restrict x2, int d2,
    const float* __restrict x3, int d3,
    const float* __restrict x4, int d4,
    float* __restrict y
) noexcept {
    const int out_d = p.out_dim;
    if (out_d == 1) {
        const float* __restrict w = p.weight.data();
        float s = p.has_bias ? p.bias[0] : 0.0f;
        y[0] = s + dot_f32(x1, w, d1) + dot_f32(x2, w + d1, d2)
                 + dot_f32(x3, w + d1 + d2, d3) + dot_f32(x4, w + d1 + d2 + d3, d4);
        return;
    }
    if (p.has_bias) {
        std::copy(p.bias.data(), p.bias.data() + out_d, y);
    } else {
        std::fill(y, y + out_d, 0.0f);
    }
    const float* wt = p.weight_t.data();
    accum_segment_wt(x1, d1, wt, out_d, y);
    accum_segment_wt(x2, d2, wt + static_cast<size_t>(d1) * out_d, out_d, y);
    accum_segment_wt(x3, d3, wt + static_cast<size_t>(d1 + d2) * out_d, out_d, y);
    accum_segment_wt(x4, d4, wt + static_cast<size_t>(d1 + d2 + d3) * out_d, out_d, y);
}

inline void linear_rows4_cat2(
    const LinearParam& p,
    const float* __restrict x1_0, const float* __restrict x1_1,
    const float* __restrict x1_2, const float* __restrict x1_3, int d1,
    const float* __restrict x2_0, const float* __restrict x2_1,
    const float* __restrict x2_2, const float* __restrict x2_3, int d2,
    float* __restrict y0, float* __restrict y1,
    float* __restrict y2, float* __restrict y3
) noexcept {
    const int out_d = p.out_dim;
    if (out_d == 1) {
        linear_row_cat2(p, x1_0, d1, x2_0, d2, y0);
        linear_row_cat2(p, x1_1, d1, x2_1, d2, y1);
        linear_row_cat2(p, x1_2, d1, x2_2, d2, y2);
        linear_row_cat2(p, x1_3, d1, x2_3, d2, y3);
        return;
    }
    linear_init_4(p, y0, y1, y2, y3);
    const float* wt = p.weight_t.data();
    accum_segment_wt_x4(x1_0, x1_1, x1_2, x1_3, d1, wt, out_d, y0, y1, y2, y3);
    accum_segment_wt_x4(x2_0, x2_1, x2_2, x2_3, d2, wt + static_cast<size_t>(d1) * out_d, out_d, y0, y1, y2, y3);
}

inline void linear_rows4_cat3(
    const LinearParam& p,
    const float* __restrict x1_0, const float* __restrict x1_1,
    const float* __restrict x1_2, const float* __restrict x1_3, int d1,
    const float* __restrict x2_0, const float* __restrict x2_1,
    const float* __restrict x2_2, const float* __restrict x2_3, int d2,
    const float* __restrict x3_0, const float* __restrict x3_1,
    const float* __restrict x3_2, const float* __restrict x3_3, int d3,
    float* __restrict y0, float* __restrict y1,
    float* __restrict y2, float* __restrict y3
) noexcept {
    const int out_d = p.out_dim;
    if (out_d == 1) {
        linear_row_cat3(p, x1_0, d1, x2_0, d2, x3_0, d3, y0);
        linear_row_cat3(p, x1_1, d1, x2_1, d2, x3_1, d3, y1);
        linear_row_cat3(p, x1_2, d1, x2_2, d2, x3_2, d3, y2);
        linear_row_cat3(p, x1_3, d1, x2_3, d2, x3_3, d3, y3);
        return;
    }
    linear_init_4(p, y0, y1, y2, y3);
    const float* wt = p.weight_t.data();
    accum_segment_wt_x4(x1_0, x1_1, x1_2, x1_3, d1, wt, out_d, y0, y1, y2, y3);
    accum_segment_wt_x4(x2_0, x2_1, x2_2, x2_3, d2, wt + static_cast<size_t>(d1) * out_d, out_d, y0, y1, y2, y3);
    accum_segment_wt_x4(x3_0, x3_1, x3_2, x3_3, d3, wt + static_cast<size_t>(d1 + d2) * out_d, out_d, y0, y1, y2, y3);
}

inline void linear_rows4_cat4(
    const LinearParam& p,
    const float* __restrict x1_0, const float* __restrict x1_1,
    const float* __restrict x1_2, const float* __restrict x1_3, int d1,
    const float* __restrict x2_0, const float* __restrict x2_1,
    const float* __restrict x2_2, const float* __restrict x2_3, int d2,
    const float* __restrict x3_0, const float* __restrict x3_1,
    const float* __restrict x3_2, const float* __restrict x3_3, int d3,
    const float* __restrict x4_0, const float* __restrict x4_1,
    const float* __restrict x4_2, const float* __restrict x4_3, int d4,
    float* __restrict y0, float* __restrict y1,
    float* __restrict y2, float* __restrict y3
) noexcept {
    const int out_d = p.out_dim;
    if (out_d == 1) {
        linear_row_cat4(p, x1_0, d1, x2_0, d2, x3_0, d3, x4_0, d4, y0);
        linear_row_cat4(p, x1_1, d1, x2_1, d2, x3_1, d3, x4_1, d4, y1);
        linear_row_cat4(p, x1_2, d1, x2_2, d2, x3_2, d3, x4_2, d4, y2);
        linear_row_cat4(p, x1_3, d1, x2_3, d2, x3_3, d3, x4_3, d4, y3);
        return;
    }
    linear_init_4(p, y0, y1, y2, y3);
    const float* wt = p.weight_t.data();
    accum_segment_wt_x4(x1_0, x1_1, x1_2, x1_3, d1, wt, out_d, y0, y1, y2, y3);
    accum_segment_wt_x4(x2_0, x2_1, x2_2, x2_3, d2, wt + static_cast<size_t>(d1) * out_d, out_d, y0, y1, y2, y3);
    accum_segment_wt_x4(x3_0, x3_1, x3_2, x3_3, d3, wt + static_cast<size_t>(d1 + d2) * out_d, out_d, y0, y1, y2, y3);
    accum_segment_wt_x4(x4_0, x4_1, x4_2, x4_3, d4, wt + static_cast<size_t>(d1 + d2 + d3) * out_d, out_d, y0, y1, y2, y3);
}

// 两层 LeakyReLU(0.1) MLP
inline void mlp_finish_from_hidden(const LinearParam& l2, float* __restrict hid, float* __restrict out) noexcept {
    const int h_d = l2.in_dim;
    for (int i = 0; i < h_d; ++i) {
        if (hid[i] < 0.0f) {
            hid[i] *= kLeakySlope;
        }
    }
    linear_row(l2, hid, out);
}

inline void mlp_row(const MlpParam& m, const float* __restrict x, float* __restrict hid, float* __restrict out) noexcept {
    linear_row(m.l1, x, hid);
    mlp_finish_from_hidden(m.l2, hid, out);
}

inline void mlp_row_cat2(
    const MlpParam& m,
    const float* __restrict x1, int d1,
    const float* __restrict x2, int d2,
    float* __restrict hid, float* __restrict out
) noexcept {
    linear_row_cat2(m.l1, x1, d1, x2, d2, hid);
    mlp_finish_from_hidden(m.l2, hid, out);
}

inline void mlp_row_cat3(
    const MlpParam& m,
    const float* __restrict x1, int d1,
    const float* __restrict x2, int d2,
    const float* __restrict x3, int d3,
    float* __restrict hid, float* __restrict out
) noexcept {
    linear_row_cat3(m.l1, x1, d1, x2, d2, x3, d3, hid);
    mlp_finish_from_hidden(m.l2, hid, out);
}

inline void mlp_row_cat4(
    const MlpParam& m,
    const float* __restrict x1, int d1,
    const float* __restrict x2, int d2,
    const float* __restrict x3, int d3,
    const float* __restrict x4, int d4,
    float* __restrict hid, float* __restrict out
) noexcept {
    linear_row_cat4(m.l1, x1, d1, x2, d2, x3, d3, x4, d4, hid);
    mlp_finish_from_hidden(m.l2, hid, out);
}

inline void mlp_finish4_from_hidden(
    const LinearParam& l2,
    float* __restrict h0, float* __restrict h1,
    float* __restrict h2, float* __restrict h3,
    float* __restrict out0, float* __restrict out1,
    float* __restrict out2, float* __restrict out3
) noexcept {
    const int h_d = l2.in_dim;
    for (int i = 0; i < h_d; ++i) {
        if (h0[i] < 0.0f) h0[i] *= kLeakySlope;
        if (h1[i] < 0.0f) h1[i] *= kLeakySlope;
        if (h2[i] < 0.0f) h2[i] *= kLeakySlope;
        if (h3[i] < 0.0f) h3[i] *= kLeakySlope;
    }
    linear_rows4(l2, h0, h1, h2, h3, out0, out1, out2, out3);
}

inline void mlp_rows4(
    const MlpParam& m,
    const float* __restrict x0, const float* __restrict x1,
    const float* __restrict x2, const float* __restrict x3,
    float* __restrict hid4,
    float* __restrict out0, float* __restrict out1,
    float* __restrict out2, float* __restrict out3
) noexcept {
    const int h_d = m.l2.in_dim;
    float* h0 = hid4;
    float* h1 = hid4 + h_d;
    float* h2 = hid4 + 2 * h_d;
    float* h3 = hid4 + 3 * h_d;
    linear_rows4(m.l1, x0, x1, x2, x3, h0, h1, h2, h3);
    mlp_finish4_from_hidden(m.l2, h0, h1, h2, h3, out0, out1, out2, out3);
}

inline void mlp_rows4_cat2(
    const MlpParam& m,
    const float* __restrict x1_0, const float* __restrict x1_1,
    const float* __restrict x1_2, const float* __restrict x1_3, int d1,
    const float* __restrict x2_0, const float* __restrict x2_1,
    const float* __restrict x2_2, const float* __restrict x2_3, int d2,
    float* __restrict hid4,
    float* __restrict out0, float* __restrict out1,
    float* __restrict out2, float* __restrict out3
) noexcept {
    const int h_d = m.l2.in_dim;
    float* h0 = hid4;
    float* h1 = hid4 + h_d;
    float* h2 = hid4 + 2 * h_d;
    float* h3 = hid4 + 3 * h_d;
    linear_rows4_cat2(m.l1, x1_0, x1_1, x1_2, x1_3, d1, x2_0, x2_1, x2_2, x2_3, d2, h0, h1, h2, h3);
    mlp_finish4_from_hidden(m.l2, h0, h1, h2, h3, out0, out1, out2, out3);
}

inline void mlp_rows4_cat3(
    const MlpParam& m,
    const float* __restrict x1_0, const float* __restrict x1_1,
    const float* __restrict x1_2, const float* __restrict x1_3, int d1,
    const float* __restrict x2_0, const float* __restrict x2_1,
    const float* __restrict x2_2, const float* __restrict x2_3, int d2,
    const float* __restrict x3_0, const float* __restrict x3_1,
    const float* __restrict x3_2, const float* __restrict x3_3, int d3,
    float* __restrict hid4,
    float* __restrict out0, float* __restrict out1,
    float* __restrict out2, float* __restrict out3
) noexcept {
    const int h_d = m.l2.in_dim;
    float* h0 = hid4;
    float* h1 = hid4 + h_d;
    float* h2 = hid4 + 2 * h_d;
    float* h3 = hid4 + 3 * h_d;
    linear_rows4_cat3(m.l1, x1_0, x1_1, x1_2, x1_3, d1, x2_0, x2_1, x2_2, x2_3, d2,
                      x3_0, x3_1, x3_2, x3_3, d3, h0, h1, h2, h3);
    mlp_finish4_from_hidden(m.l2, h0, h1, h2, h3, out0, out1, out2, out3);
}

inline void mlp_rows4_cat4(
    const MlpParam& m,
    const float* __restrict x1_0, const float* __restrict x1_1,
    const float* __restrict x1_2, const float* __restrict x1_3, int d1,
    const float* __restrict x2_0, const float* __restrict x2_1,
    const float* __restrict x2_2, const float* __restrict x2_3, int d2,
    const float* __restrict x3_0, const float* __restrict x3_1,
    const float* __restrict x3_2, const float* __restrict x3_3, int d3,
    const float* __restrict x4_0, const float* __restrict x4_1,
    const float* __restrict x4_2, const float* __restrict x4_3, int d4,
    float* __restrict hid4,
    float* __restrict out0, float* __restrict out1,
    float* __restrict out2, float* __restrict out3
) noexcept {
    const int h_d = m.l2.in_dim;
    float* h0 = hid4;
    float* h1 = hid4 + h_d;
    float* h2 = hid4 + 2 * h_d;
    float* h3 = hid4 + 3 * h_d;
    linear_rows4_cat4(m.l1, x1_0, x1_1, x1_2, x1_3, d1, x2_0, x2_1, x2_2, x2_3, d2,
                      x3_0, x3_1, x3_2, x3_3, d3, x4_0, x4_1, x4_2, x4_3, d4, h0, h1, h2, h3);
    mlp_finish4_from_hidden(m.l2, h0, h1, h2, h3, out0, out1, out2, out3);
}

// LayerNorm（完全对齐 torch.nn.LayerNorm(eps=1e-5, unbiased=False)）
inline void layer_norm_inplace(const LayerNormParam& ln, float* __restrict x) noexcept {
    const int d = ln.dim;
    float mean = 0.0f;
    for (int i = 0; i < d; ++i) {
        mean += x[i];
    }
    mean /= static_cast<float>(d);
    float var = 0.0f;
    for (int i = 0; i < d; ++i) {
        float diff = x[i] - mean;
        var += diff * diff;
    }
    var /= static_cast<float>(d);
    float inv_std = 1.0f / std::sqrt(var + kLnEps);
    if (ln.affine) {
        const float* __restrict g = ln.gamma.data();
        const float* __restrict b = ln.beta.data();
        for (int i = 0; i < d; ++i) {
            x[i] = ((x[i] - mean) * inv_std) * g[i] + b[i];
        }
    } else {
        for (int i = 0; i < d; ++i) {
            x[i] = (x[i] - mean) * inv_std;
        }
    }
}

inline void layer_norm_copy(const LayerNormParam& ln, const float* __restrict x, float* __restrict y) noexcept {
    const int d = ln.dim;
    float mean = 0.0f;
    for (int i = 0; i < d; ++i) {
        mean += x[i];
    }
    mean /= static_cast<float>(d);
    float var = 0.0f;
    for (int i = 0; i < d; ++i) {
        float diff = x[i] - mean;
        var += diff * diff;
    }
    var /= static_cast<float>(d);
    float inv_std = 1.0f / std::sqrt(var + kLnEps);
    const float* __restrict g = ln.gamma.data();
    const float* __restrict b = ln.beta.data();
    for (int i = 0; i < d; ++i) {
        y[i] = ((x[i] - mean) * inv_std) * g[i] + b[i];
    }
}

// 计算 score_paths 单行标量打分（仅需预先算好 w_flow_norm = w_flow(flow_norm(h_f))）
inline float score_single_path_with_wflow(
    const R3ActorWeights& w,
    const float* __restrict w_flow_f,
    const float* __restrict h_path_vec,
    float* __restrict tmp_pn,
    float* __restrict tmp_u
) noexcept {
    const int H = w.hidden_dim;
    layer_norm_copy(w.actor_path_norm, h_path_vec, tmp_pn);
    linear_row(w.actor_w_path, tmp_pn, tmp_u);
    float mean = 0.0f;
    for (int i = 0; i < H; ++i) {
        float v = w_flow_f[i] + tmp_u[i];
        tmp_u[i] = v;
        mean += v;
    }
    mean /= static_cast<float>(H);
    float var = 0.0f;
    for (int i = 0; i < H; ++i) {
        float d = tmp_u[i] - mean;
        var += d * d;
    }
    var /= static_cast<float>(H);
    float inv_std = 1.0f / std::sqrt(var + kLnEps);
    const float* __restrict sw = w.actor_score.weight.data();
    float score = 0.0f;
    for (int i = 0; i < H; ++i) {
        float u_norm = (tmp_u[i] - mean) * inv_std;
        score += std::tanh(u_norm) * sw[i];
    }
    return score;
}

// ---------------------------------------------------------------------------
// 线程局部可复用演算缓冲区，彻底避免每次单流推理反复 malloc/free
// ---------------------------------------------------------------------------
struct InferScratch {
    std::vector<float> h0_path;
    std::vector<float> h_flow;
    std::vector<float> z_demand;

    std::vector<int> group_counts;
    std::vector<int> group_offsets;
    std::vector<int> group_cursor;
    std::vector<int> grouped_items;

    std::vector<uint8_t> needed_dem;
    std::vector<uint8_t> needed_edge;
    std::vector<uint8_t> needed_term;
    std::vector<uint8_t> active_dem;

    std::vector<int> own_paths;
    std::vector<int> needed_dem_list;
    std::vector<int> active_dem_list;

    // 边关联与终端关联索引表（仅覆盖 active demands）
    std::vector<int> edge_deg;
    std::vector<int> edge_off;
    std::vector<int> edge_cur;
    std::vector<int> edge_dems;

    std::vector<int> term_deg;
    std::vector<int> term_off;
    std::vector<int> term_cur;
    std::vector<int> term_dems;
    std::vector<uint8_t> term_sides;

    std::vector<int> dem_active_rank;
    std::vector<float> active_s_msg;
    std::vector<float> active_c_both;
    std::vector<float> phi_r_in;

    // 去重计数 timestamp
    std::vector<int> flow_seen_stamp;
    int stamp = 1;

    // 原先在 py_infer_flow_logits 栈内反复创建的变长缓冲统一收归 InferScratch，实现零 malloc 热路径
    std::vector<int> feas_indices;
    std::vector<float> path_scores;
    std::vector<float> own_hp;
    std::vector<const float*> feas_ptrs;
    std::vector<float> h_act;
    std::vector<int> sel_m;
    std::vector<float> z_inputs_buf;
    std::vector<int> dem_to_need_slot;
    std::vector<float> term_sum_vec;
    std::vector<float> es_sum_vec;
    std::vector<float> ft_sum_vec;
    std::vector<int> path_to_own_slot;
    std::vector<int> own_p_deg;
    std::vector<int> own_p_off;
    std::vector<int> own_p_cur;
    std::vector<int> own_p_dems;
    std::vector<const float*> hop_ptrs;
    std::vector<float> srv_max;
    std::vector<float> tar_max;

    // 单行临时向量与 4 行分块缓冲
    std::vector<float> tmp_h1;
    std::vector<float> tmp_h1_x4;
    std::vector<float> tmp_h2;
    std::vector<float> tmp_h2_x4;
    std::vector<float> tmp_h3;
    std::vector<float> phi_r_in_x4;
    std::vector<int> s_act_ranks;
    std::vector<int> s_act_edges;
    std::vector<int> c_act_ranks;
    std::vector<int> c_act_edges;
    std::vector<int> c_act_terms;
    std::vector<int> c_act_out_slots;
    std::vector<float> tmp_mean;
    std::vector<float> tmp_max;
    std::vector<float> tmp_attn;
    std::vector<float> tmp_delta;
    std::vector<float> tmp_scores;
    std::vector<float> tmp_fn;
    std::vector<float> tmp_wf;
    std::vector<float> srv_ctx;
    std::vector<float> tar_ctx;
    std::vector<float> cand_ctx;
    std::vector<float> comp_tri;
    std::vector<float> dem_ctx;

    void ensure_h(int H) {
        tmp_h1.resize(H);
        tmp_h1_x4.resize(4 * H);
        tmp_h2.resize(H);
        tmp_h2_x4.resize(4 * H);
        tmp_h3.resize(H);
        tmp_mean.resize(H);
        tmp_max.resize(H);
        tmp_attn.resize(H);
        tmp_delta.resize(2 * H);
        tmp_fn.resize(H);
        tmp_wf.resize(H);
        srv_ctx.resize(H);
        tar_ctx.resize(H);
        cand_ctx.resize(H);
        comp_tri.resize(3 * H);
        h_act.resize(H);
        term_sum_vec.resize(H);
        es_sum_vec.resize(H);
        ft_sum_vec.resize(H);
        srv_max.resize(H);
        tar_max.resize(H);
    }
};

// 将分组极值+注意力残差池化（与 _ExtremumAttnResidualPool / _scatter_mean 100% 数值等价）
// 若 groups_filter != nullptr，仅计算 groups_filter[g] != 0 的目标组并填入 out[g * H .. (g+1)*H)
void pool_grouped_rows(
    InferScratch& sc,
    const float* values,
    const int* item_indices,
    const int64_t* group_of_item,
    int num_items,
    int num_groups,
    int H,
    bool use_extremum,
    const ExtremumPoolParam* ep,
    float* out,
    const uint8_t* groups_filter = nullptr
) {
    std::fill(out, out + static_cast<size_t>(num_groups) * H, 0.0f);
    if (num_items == 0 || num_groups == 0) {
        return;
    }

    sc.group_counts.assign(num_groups, 0);
    for (int k = 0; k < num_items; ++k) {
        int idx = item_indices ? item_indices[k] : k;
        int g = static_cast<int>(group_of_item[idx]);
        if (!groups_filter || groups_filter[g]) {
            sc.group_counts[g] += 1;
        }
    }

    sc.group_offsets.assign(num_groups + 1, 0);
    for (int g = 0; g < num_groups; ++g) {
        sc.group_offsets[g + 1] = sc.group_offsets[g] + sc.group_counts[g];
    }
    int total_sel = sc.group_offsets[num_groups];
    if (total_sel == 0) {
        return;
    }

    sc.grouped_items.resize(total_sel);
    sc.group_cursor.assign(sc.group_offsets.begin(), sc.group_offsets.begin() + num_groups);
    for (int k = 0; k < num_items; ++k) {
        int idx = item_indices ? item_indices[k] : k;
        int g = static_cast<int>(group_of_item[idx]);
        if (!groups_filter || groups_filter[g]) {
            sc.grouped_items[sc.group_cursor[g]++] = idx;
        }
    }

    float* mean_v = sc.tmp_mean.data();
    float* max_v = sc.tmp_max.data();
    float* attn_v = sc.tmp_attn.data();
    float* delta_v = sc.tmp_delta.data();
    float* hid_v = sc.tmp_h1.data();
    float* res_v = sc.tmp_h2.data();

    for (int g = 0; g < num_groups; ++g) {
        int cnt = sc.group_counts[g];
        if (cnt == 0) {
            continue;
        }
        int beg = sc.group_offsets[g];
        float* dst = out + static_cast<size_t>(g) * H;
        if (cnt == 1) {
            const float* v0 = values + static_cast<size_t>(sc.grouped_items[beg]) * H;
            std::copy(v0, v0 + H, dst);
            continue;
        }
        // 计算均值与（如需极值池化）逐通道极大值
        const float* v_first = values + static_cast<size_t>(sc.grouped_items[beg]) * H;
        std::copy(v_first, v_first + H, mean_v);
        if (use_extremum) {
            std::copy(v_first, v_first + H, max_v);
        }
        for (int t = 1; t < cnt; ++t) {
            const float* vt = values + static_cast<size_t>(sc.grouped_items[beg + t]) * H;
            for (int j = 0; j < H; ++j) {
                mean_v[j] += vt[j];
                if (use_extremum && vt[j] > max_v[j]) {
                    max_v[j] = vt[j];
                }
            }
        }
        float inv_cnt = 1.0f / static_cast<float>(cnt);
        for (int j = 0; j < H; ++j) {
            mean_v[j] *= inv_cnt;
        }
        if (!use_extremum) {
            std::copy(mean_v, mean_v + H, dst);
            continue;
        }

        // 计算注意力池化：s = attn_score(v), w = exp(clamp(s - max_s, -60, 0))
        sc.tmp_scores.resize(cnt);
        const float* aw = ep->attn_score.weight.data();
        float max_s = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < cnt; ++t) {
            const float* vt = values + static_cast<size_t>(sc.grouped_items[beg + t]) * H;
            float s = dot_f32(vt, aw, H);
            sc.tmp_scores[t] = s;
            if (s > max_s) {
                max_s = s;
            }
        }
        std::fill(attn_v, attn_v + H, 0.0f);
        float denom = 0.0f;
        for (int t = 0; t < cnt; ++t) {
            float diff = sc.tmp_scores[t] - max_s;
            if (diff < -60.0f) diff = -60.0f;
            if (diff > 0.0f) diff = 0.0f;
            float wt = std::exp(diff);
            denom += wt;
            const float* vt = values + static_cast<size_t>(sc.grouped_items[beg + t]) * H;
            for (int j = 0; j < H; ++j) {
                attn_v[j] += vt[j] * wt;
            }
        }
        float inv_den = 1.0f / std::max(denom, 1e-12f);
        for (int j = 0; j < H; ++j) {
            float a = attn_v[j] * inv_den;
            delta_v[j] = max_v[j] - mean_v[j];
            delta_v[H + j] = a - mean_v[j];
        }
        mlp_row(ep->res_proj, delta_v, hid_v, res_v);
        for (int j = 0; j < H; ++j) {
            dst[j] = mean_v[j] + res_v[j];
        }
    }
}

// ---------------------------------------------------------------------------
// 单组聚焦流池化：专用于 flow_index 自身的 cand_ctx 计算（无需为所有流分配缓冲）
// ---------------------------------------------------------------------------
void pool_single_group(
    InferScratch& sc,
    const float* const* vec_ptrs,
    int cnt,
    int H,
    const ExtremumPoolParam& ep,
    float* dst
) {
    if (cnt == 0) {
        std::fill(dst, dst + H, 0.0f);
        return;
    }
    if (cnt == 1) {
        std::copy(vec_ptrs[0], vec_ptrs[0] + H, dst);
        return;
    }
    float* mean_v = sc.tmp_mean.data();
    float* max_v = sc.tmp_max.data();
    float* attn_v = sc.tmp_attn.data();
    float* delta_v = sc.tmp_delta.data();
    std::copy(vec_ptrs[0], vec_ptrs[0] + H, mean_v);
    std::copy(vec_ptrs[0], vec_ptrs[0] + H, max_v);
    for (int t = 1; t < cnt; ++t) {
        const float* vt = vec_ptrs[t];
        for (int j = 0; j < H; ++j) {
            mean_v[j] += vt[j];
            if (vt[j] > max_v[j]) max_v[j] = vt[j];
        }
    }
    float inv_cnt = 1.0f / static_cast<float>(cnt);
    for (int j = 0; j < H; ++j) {
        mean_v[j] *= inv_cnt;
    }
    sc.tmp_scores.resize(cnt);
    const float* aw = ep.attn_score.weight.data();
    float max_s = -std::numeric_limits<float>::infinity();
    for (int t = 0; t < cnt; ++t) {
        float s = dot_f32(vec_ptrs[t], aw, H);
        sc.tmp_scores[t] = s;
        if (s > max_s) max_s = s;
    }
    std::fill(attn_v, attn_v + H, 0.0f);
    float denom = 0.0f;
    for (int t = 0; t < cnt; ++t) {
        float diff = sc.tmp_scores[t] - max_s;
        if (diff < -60.0f) diff = -60.0f;
        if (diff > 0.0f) diff = 0.0f;
        float wt = std::exp(diff);
        denom += wt;
        const float* vt = vec_ptrs[t];
        for (int j = 0; j < H; ++j) {
            attn_v[j] += vt[j] * wt;
        }
    }
    float inv_den = 1.0f / std::max(denom, 1e-12f);
    for (int j = 0; j < H; ++j) {
        float a = attn_v[j] * inv_den;
        delta_v[j] = max_v[j] - mean_v[j];
        delta_v[H + j] = a - mean_v[j];
    }
    mlp_row(ep.res_proj, delta_v, sc.tmp_h1.data(), sc.tmp_h2.data());
    for (int j = 0; j < H; ++j) {
        dst[j] = mean_v[j] + sc.tmp_h2[j];
    }
}

void capsule_destructor(PyObject* cap) {
    auto* ptr = static_cast<R3ActorWeights*>(PyCapsule_GetPointer(cap, "leo_routing.r3_actor_weights"));
    delete ptr;
}

// ---------------------------------------------------------------------------
// Python 导出函数 1：create_actor_weights(...) -> PyCapsule
// ---------------------------------------------------------------------------
PyObject* py_create_actor_weights(PyObject* /*self*/, PyObject* args) {
    PyObject* dict = nullptr;
    int hidden_dim = 64;
    int ablate_share = 0;
    int ablate_port = 0;
    int enable_alt_pool = 1;
    int enable_bottleneck_pool = 1;
    int enable_unified_head = 1;
    if (!PyArg_ParseTuple(
            args, "O!ippppp",
            &PyDict_Type, &dict,
            &hidden_dim, &ablate_share, &ablate_port,
            &enable_alt_pool, &enable_bottleneck_pool, &enable_unified_head)) {
        return nullptr;
    }
    if (hidden_dim <= 0) {
        PyErr_SetString(PyExc_ValueError, "hidden_dim 必须为正整数");
        return nullptr;
    }
    auto w = std::make_unique<R3ActorWeights>();
    w->hidden_dim = hidden_dim;
    w->ablate_share = (ablate_share != 0);
    w->ablate_port = (ablate_port != 0);
    w->enable_alt_pool = (enable_alt_pool != 0);
    w->enable_bottleneck_pool = (enable_bottleneck_pool != 0);
    w->enable_unified_head = (enable_unified_head != 0);

    const int H = hidden_dim;
    bool ok =
        load_mlp(dict, "actor_encoder.path_init", kPathDim, H, H, true, w->path_init) &&
        load_ln(dict, "actor_encoder.norm_path_init", H, w->norm_path_init) &&
        load_ext_pool(dict, "actor_encoder.flow_pool_ext", H, w->flow_pool_ext) &&
        load_mlp(dict, "actor_encoder.phi_f", kFlowDim + H, H, H, true, w->phi_f) &&
        load_ln(dict, "actor_encoder.norm_flow", H, w->norm_flow) &&
        load_mlp(dict, "actor_encoder.phi_z", 2 * H + kEdgeDim + kPeDim, H, H, true, w->phi_z) &&
        load_ext_pool(dict, "actor_encoder.demand_pool_ext", H, w->demand_pool_ext) &&
        load_mlp(dict, "actor_encoder.phi_d", H + kEdgeDim + kDemDim, H, H, true, w->phi_d) &&
        load_ln(dict, "actor_encoder.norm_demand", H, w->norm_demand) &&
        load_mlp(dict, "actor_encoder.phi_s", H + kEdgeDim, H, H, true, w->phi_s) &&
        load_mlp(dict, "actor_encoder.phi_c", H + kEdgeDim + kTermDim, H, H, true, w->phi_c) &&
        load_mlp(dict, "actor_encoder.phi_r", kEdgeDim + 2 * H + 2, H, H, true, w->phi_r) &&
        load_ln(dict, "actor_encoder.norm_edge_ctx", H, w->norm_edge_ctx) &&
        load_ext_pool(dict, "actor_encoder.hop_pool_ext", H, w->hop_pool_ext) &&
        load_mlp(dict, "actor_encoder.phi_p", 3 * H, H, H, true, w->phi_p) &&
        load_ln(dict, "actor_encoder.norm_path", H, w->norm_path) &&
        load_ln(dict, "actor_flow_norm", H, w->actor_flow_norm) &&
        load_ln(dict, "actor_path_norm", H, w->actor_path_norm) &&
        load_linear(dict, "actor_w_flow", H, H, true, w->actor_w_flow) &&
        load_linear(dict, "actor_w_path", H, H, false, w->actor_w_path) &&
        load_linear(dict, "actor_score", H, 1, false, w->actor_score) &&
        load_mlp(dict, "actor_keep_head", H, H, 1, true, w->actor_keep_head) &&
        load_mlp(dict, "actor_cancel_head", H, H, 1, true, w->actor_cancel_head);

    if (ok && w->enable_unified_head) {
        ok =
            load_ext_pool(dict, "actor_post_cand_pool", H, w->actor_post_cand_pool) &&
            load_mlp(dict, "actor_keep_act_proj", 4 * H, H, H, true, w->actor_keep_act_proj) &&
            load_ln(dict, "actor_keep_act_norm", H, w->actor_keep_act_norm) &&
            load_mlp(dict, "actor_keep_ctx_head", 3 * H, H, 1, true, w->actor_keep_ctx_head) &&
            read_scalar_f32(dict, "actor_keep_uni_scale", w->actor_keep_uni_scale) &&
            load_mlp(dict, "actor_cancel_act_proj", 4 * H, H, H, true, w->actor_cancel_act_proj) &&
            load_ln(dict, "actor_cancel_act_norm", H, w->actor_cancel_act_norm) &&
            load_mlp(dict, "actor_cancel_ctx_head", 3 * H, H, 1, true, w->actor_cancel_ctx_head) &&
            read_scalar_f32(dict, "actor_cancel_uni_scale", w->actor_cancel_uni_scale);
    }

    if (!ok) {
        return nullptr;
    }
    PyObject* cap = PyCapsule_New(w.get(), "leo_routing.r3_actor_weights", capsule_destructor);
    if (!cap) {
        return nullptr;
    }
    w.release();
    return cap;
}

// ---------------------------------------------------------------------------
// Python 导出函数 2：infer_flow_logits(...) -> list[float]
// ---------------------------------------------------------------------------
PyObject* py_infer_flow_logits(PyObject* /*self*/, PyObject* args) {
    PyObject* cap_obj = nullptr;
    int flow_index = 0;
    int has_cancel = 0;
    PyObject *x_flow_o = nullptr, *x_path_o = nullptr, *x_edge_o = nullptr, *x_term_o = nullptr;
    PyObject *owner_flow_o = nullptr, *pe_path_o = nullptr, *pe_edge_o = nullptr;
    PyObject *pe_demand_o = nullptr, *pe_feat_o = nullptr;
    PyObject *d_flow_o = nullptr, *d_edge_o = nullptr, *edge_terms_o = nullptr, *x_demand_o = nullptr;

    if (!PyArg_ParseTuple(
            args, "OipOOOOOOOOOOOOO",
            &cap_obj, &flow_index, &has_cancel,
            &x_flow_o, &x_path_o, &x_edge_o, &x_term_o,
            &owner_flow_o, &pe_path_o, &pe_edge_o, &pe_demand_o, &pe_feat_o,
            &d_flow_o, &d_edge_o, &edge_terms_o, &x_demand_o)) {
        return nullptr;
    }

    const auto* w = static_cast<const R3ActorWeights*>(
        PyCapsule_GetPointer(cap_obj, "leo_routing.r3_actor_weights"));
    if (!w) {
        return nullptr;
    }

    PyBufferGuard b_xf, b_xp, b_xe, b_xt, b_of, b_pep, b_pee, b_ped, b_pef, b_df, b_de, b_et, b_xd;
    if (!b_xf.acquire(x_flow_o, 4) || !b_xp.acquire(x_path_o, 4) ||
        !b_xe.acquire(x_edge_o, 4) || !b_xt.acquire(x_term_o, 4) ||
        !b_of.acquire(owner_flow_o, 8) || !b_pep.acquire(pe_path_o, 8) ||
        !b_pee.acquire(pe_edge_o, 8) || !b_ped.acquire(pe_demand_o, 8) ||
        !b_pef.acquire(pe_feat_o, 4) || !b_df.acquire(d_flow_o, 8) ||
        !b_de.acquire(d_edge_o, 8) || !b_et.acquire(edge_terms_o, 8) ||
        !b_xd.acquire(x_demand_o, 4)) {
        return nullptr;
    }

    const int F = static_cast<int>(b_xf.count_f32() / kFlowDim);
    const int P = static_cast<int>(b_xp.count_f32() / kPathDim);
    const int E = static_cast<int>(b_xe.count_f32() / kEdgeDim);
    const int T = static_cast<int>(b_xt.count_f32() / kTermDim);
    const int M = static_cast<int>(b_pep.count_i64());
    const int U = static_cast<int>(b_df.count_i64());

    if (flow_index < 0 || flow_index >= F) {
        PyErr_SetString(PyExc_IndexError, "flow_index 超出当前图流数范围");
        return nullptr;
    }

    const float* x_flow = b_xf.f32();
    const float* x_path = b_xp.f32();
    const float* x_edge = b_xe.f32();
    const float* x_term = b_xt.f32();
    const int64_t* owner_flow = b_of.i64();
    const int64_t* pe_path = b_pep.i64();
    const int64_t* pe_edge = b_pee.i64();
    const int64_t* pe_demand = b_ped.i64();
    const float* pe_feat = b_pef.f32();
    const int64_t* d_flow = b_df.i64();
    const int64_t* d_edge = b_de.i64();
    const int64_t* edge_terms = b_et.i64();
    const float* x_demand = (b_xd.count_f32() == static_cast<int64_t>(U) * kDemDim) ? b_xd.f32() : nullptr;

    const int H = w->hidden_dim;
    thread_local InferScratch sc;
    sc.ensure_h(H);

    // 1) 计算候选路径初始嵌入 h0_path 与焦点流 owned paths 列表（4 行分块向量化）
    sc.own_paths.clear();
    if (P > 0) {
        sc.h0_path.resize(static_cast<size_t>(P) * H);
        sc.feas_indices.clear();
        int p = 0;
        for (; p + 3 < P; p += 4) {
            const float* xp0 = x_path + static_cast<size_t>(p) * kPathDim;
            const float* xp1 = xp0 + kPathDim;
            const float* xp2 = xp1 + kPathDim;
            const float* xp3 = xp2 + kPathDim;
            float* d0 = sc.h0_path.data() + static_cast<size_t>(p) * H;
            float* d1 = d0 + H;
            float* d2 = d1 + H;
            float* d3 = d2 + H;
            mlp_rows4(w->path_init, xp0, xp1, xp2, xp3, sc.tmp_h1_x4.data(), d0, d1, d2, d3);
            layer_norm_inplace(w->norm_path_init, d0);
            layer_norm_inplace(w->norm_path_init, d1);
            layer_norm_inplace(w->norm_path_init, d2);
            layer_norm_inplace(w->norm_path_init, d3);
            for (int k = 0; k < 4; ++k) {
                int pk = p + k;
                if (x_path[static_cast<size_t>(pk) * kPathDim + 14] > 0.5f) {
                    sc.feas_indices.push_back(pk);
                }
                if (owner_flow[pk] == flow_index) {
                    sc.own_paths.push_back(pk);
                }
            }
        }
        for (; p < P; ++p) {
            const float* xp = x_path + static_cast<size_t>(p) * kPathDim;
            float* dst = sc.h0_path.data() + static_cast<size_t>(p) * H;
            mlp_row(w->path_init, xp, sc.tmp_h1.data(), dst);
            layer_norm_inplace(w->norm_path_init, dst);
            if (xp[14] > 0.5f) {
                sc.feas_indices.push_back(p);
            }
            if (owner_flow[p] == flow_index) {
                sc.own_paths.push_back(p);
            }
        }
        // 复用 h_flow 前半缓冲暂存 pooled_init_paths，随后原地计算 h_flow
        sc.h_flow.resize(static_cast<size_t>(F) * H);
        pool_grouped_rows(
            sc,
            sc.h0_path.data(),
            sc.feas_indices.data(),
            owner_flow,
            static_cast<int>(sc.feas_indices.size()),
            F,
            H,
            w->enable_alt_pool,
            &w->flow_pool_ext,
            sc.h_flow.data()
        );
    } else {
        sc.h0_path.clear();
        sc.h_flow.assign(static_cast<size_t>(F) * H, 0.0f);
    }

    // 2) 式(30) 第一行：h_f = norm_flow(phi_f([x_f, pooled_init_paths]))（4 行分块向量化）
    {
        int f = 0;
        for (; f + 3 < F; f += 4) {
            float* d0 = sc.h_flow.data() + static_cast<size_t>(f) * H;
            float* d1 = d0 + H;
            float* d2 = d1 + H;
            float* d3 = d2 + H;
            std::copy(d0, d0 + 4 * H, sc.tmp_h2_x4.data());
            const float* p0 = sc.tmp_h2_x4.data();
            const float* p1 = p0 + H;
            const float* p2 = p1 + H;
            const float* p3 = p2 + H;
            const float* xf0 = x_flow + static_cast<size_t>(f) * kFlowDim;
            mlp_rows4_cat2(
                w->phi_f,
                xf0, xf0 + kFlowDim, xf0 + 2 * kFlowDim, xf0 + 3 * kFlowDim, kFlowDim,
                p0, p1, p2, p3, H,
                sc.tmp_h1_x4.data(),
                d0, d1, d2, d3
            );
            layer_norm_inplace(w->norm_flow, d0);
            layer_norm_inplace(w->norm_flow, d1);
            layer_norm_inplace(w->norm_flow, d2);
            layer_norm_inplace(w->norm_flow, d3);
        }
        for (; f < F; ++f) {
            float* hf_dst = sc.h_flow.data() + static_cast<size_t>(f) * H;
            std::copy(hf_dst, hf_dst + H, sc.tmp_h2.data());
            mlp_row_cat2(
                w->phi_f,
                x_flow + static_cast<size_t>(f) * kFlowDim, kFlowDim,
                sc.tmp_h2.data(), H,
                sc.tmp_h1.data(),
                hf_dst
            );
            layer_norm_inplace(w->norm_flow, hf_dst);
        }
    }

    // 预计算焦点流打分公用的 w_flow_f = actor_w_flow(actor_flow_norm(h_flow[flow_index]))
    const float* h_f_self = sc.h_flow.data() + static_cast<size_t>(flow_index) * H;
    layer_norm_copy(w->actor_flow_norm, h_f_self, sc.tmp_fn.data());
    linear_row(w->actor_w_flow, sc.tmp_fn.data(), sc.tmp_wf.data());

    const int n_own_p = static_cast<int>(sc.own_paths.size());
    sc.path_scores.assign(n_own_p, 0.0f);
    float keep_logit = 0.0f;
    float cancel_logit = 0.0f;

    // 3) 空需求快路径（U == 0）：直接计算焦点流 KEEP/CANCEL 与 h_path
    if (U == 0) {
        std::fill(sc.tmp_h3.data(), sc.tmp_h3.data() + H, 0.0f);
        sc.own_hp.resize(static_cast<size_t>(n_own_p) * H);
        sc.feas_ptrs.clear();
        for (int idx = 0; idx < n_own_p; ++idx) {
            int p = sc.own_paths[idx];
            const float* h0p = sc.h0_path.data() + static_cast<size_t>(p) * H;
            float* hp_out = sc.own_hp.data() + static_cast<size_t>(idx) * H;
            mlp_row_cat3(w->phi_p, h0p, H, h_f_self, H, sc.tmp_h3.data(), H, sc.tmp_h1.data(), hp_out);
            for (int j = 0; j < H; ++j) hp_out[j] += h0p[j];
            layer_norm_inplace(w->norm_path, hp_out);
            sc.path_scores[idx] = score_single_path_with_wflow(*w, sc.tmp_wf.data(), hp_out, sc.tmp_h1.data(), sc.tmp_h2.data());
            if (x_path[static_cast<size_t>(p) * kPathDim + 14] > 0.5f) {
                sc.feas_ptrs.push_back(hp_out);
            }
        }
        mlp_row(w->actor_keep_head, sc.tmp_fn.data(), sc.tmp_h1.data(), &keep_logit);
        if (has_cancel) {
            mlp_row(w->actor_cancel_head, sc.tmp_fn.data(), sc.tmp_h1.data(), &cancel_logit);
        }
        if (w->enable_unified_head) {
            std::fill(sc.srv_ctx.begin(), sc.srv_ctx.end(), 0.0f);
            std::fill(sc.tar_ctx.begin(), sc.tar_ctx.end(), 0.0f);
            pool_single_group(sc, sc.feas_ptrs.data(), static_cast<int>(sc.feas_ptrs.size()), H, w->actor_post_cand_pool, sc.cand_ctx.data());
            std::copy(sc.srv_ctx.begin(), sc.srv_ctx.end(), sc.comp_tri.data());
            std::copy(sc.tar_ctx.begin(), sc.tar_ctx.end(), sc.comp_tri.data() + H);
            std::copy(sc.cand_ctx.begin(), sc.cand_ctx.end(), sc.comp_tri.data() + 2 * H);

            mlp_row_cat2(w->actor_keep_act_proj, h_f_self, H, sc.comp_tri.data(), 3 * H, sc.tmp_h1.data(), sc.h_act.data());
            layer_norm_inplace(w->actor_keep_act_norm, sc.h_act.data());
            float uni_k = score_single_path_with_wflow(*w, sc.tmp_wf.data(), sc.h_act.data(), sc.tmp_h1.data(), sc.tmp_h2.data());
            float ctx_k = 0.0f;
            mlp_row(w->actor_keep_ctx_head, sc.comp_tri.data(), sc.tmp_h1.data(), &ctx_k);
            keep_logit += w->actor_keep_uni_scale * uni_k + ctx_k;

            if (has_cancel) {
                mlp_row_cat2(w->actor_cancel_act_proj, h_f_self, H, sc.comp_tri.data(), 3 * H, sc.tmp_h1.data(), sc.h_act.data());
                layer_norm_inplace(w->actor_cancel_act_norm, sc.h_act.data());
                float uni_c = score_single_path_with_wflow(*w, sc.tmp_wf.data(), sc.h_act.data(), sc.tmp_h1.data(), sc.tmp_h2.data());
                float ctx_c = 0.0f;
                mlp_row(w->actor_cancel_ctx_head, sc.comp_tri.data(), sc.tmp_h1.data(), &ctx_c);
                cancel_logit += w->actor_cancel_uni_scale * uni_c + ctx_c;
            }
        }
    } else {
        // 4) U > 0：识别焦点流需要输出 demand_edge_ctx 的需求与关联边/终端
        sc.needed_dem.assign(U, 0);
        sc.needed_edge.assign(E, 0);
        sc.needed_term.assign(T, 0);
        sc.needed_dem_list.clear();

        for (int u = 0; u < U; ++u) {
            if (d_flow[u] == flow_index) {
                sc.needed_dem[u] = 1;
            }
        }
        // 也把焦点路径直接指向的需求并入 needed_dem（保持在任何合成图下均严格等价）
        const bool has_pe = (P > 0 && M > 0);
        if (has_pe) {
            for (int m = 0; m < M; ++m) {
                if (owner_flow[pe_path[m]] == flow_index) {
                    sc.needed_dem[pe_demand[m]] = 1;
                }
            }
        }
        for (int u = 0; u < U; ++u) {
            if (sc.needed_dem[u]) {
                sc.needed_dem_list.push_back(u);
                int e = static_cast<int>(d_edge[u]);
                sc.needed_edge[e] = 1;
                if (T > 0) {
                    sc.needed_term[edge_terms[2 * e]] = 1;
                    sc.needed_term[edge_terms[2 * e + 1]] = 1;
                }
            }
        }

        // 找出参与消息构造的 active demands（覆盖同边与同端竞争邻居）
        sc.active_dem.assign(U, 0);
        sc.active_dem_list.clear();
        sc.dem_active_rank.assign(U, -1);
        for (int u = 0; u < U; ++u) {
            int e = static_cast<int>(d_edge[u]);
            bool act = (sc.needed_dem[u] != 0) ||
                       (!w->ablate_share && sc.needed_edge[e] != 0) ||
                       (!w->ablate_port && T > 0 &&
                        (sc.needed_term[edge_terms[2 * e]] != 0 || sc.needed_term[edge_terms[2 * e + 1]] != 0));
            if (act) {
                sc.active_dem[u] = 1;
                sc.dem_active_rank[u] = static_cast<int>(sc.active_dem_list.size());
                sc.active_dem_list.push_back(u);
            }
        }

        // 若两条消息通道都关闭，无需算 z_demand；否则只对 active_dem 计算 z_demand
        const int n_act = static_cast<int>(sc.active_dem_list.size());
        if (!w->ablate_share || !w->ablate_port) {
            sc.z_demand.assign(static_cast<size_t>(U) * H, 0.0f);
            if (has_pe && n_act > 0) {
                sc.sel_m.clear();
                for (int m = 0; m < M; ++m) {
                    if (sc.active_dem[pe_demand[m]]) {
                        sc.sel_m.push_back(m);
                    }
                }
                const int n_sel = static_cast<int>(sc.sel_m.size());
                if (n_sel > 0) {
                    sc.z_inputs_buf.resize(static_cast<size_t>(M) * H);
                    int s = 0;
                    for (; s + 3 < n_sel; s += 4) {
                        int m0 = sc.sel_m[s];
                        int m1 = sc.sel_m[s + 1];
                        int m2 = sc.sel_m[s + 2];
                        int m3 = sc.sel_m[s + 3];
                        int p0 = static_cast<int>(pe_path[m0]), p1 = static_cast<int>(pe_path[m1]);
                        int p2 = static_cast<int>(pe_path[m2]), p3 = static_cast<int>(pe_path[m3]);
                        int e0 = static_cast<int>(pe_edge[m0]), e1 = static_cast<int>(pe_edge[m1]);
                        int e2 = static_cast<int>(pe_edge[m2]), e3 = static_cast<int>(pe_edge[m3]);
                        int f0 = static_cast<int>(owner_flow[p0]), f1 = static_cast<int>(owner_flow[p1]);
                        int f2 = static_cast<int>(owner_flow[p2]), f3 = static_cast<int>(owner_flow[p3]);
                        mlp_rows4_cat4(
                            w->phi_z,
                            sc.h0_path.data() + static_cast<size_t>(p0) * H,
                            sc.h0_path.data() + static_cast<size_t>(p1) * H,
                            sc.h0_path.data() + static_cast<size_t>(p2) * H,
                            sc.h0_path.data() + static_cast<size_t>(p3) * H, H,
                            sc.h_flow.data() + static_cast<size_t>(f0) * H,
                            sc.h_flow.data() + static_cast<size_t>(f1) * H,
                            sc.h_flow.data() + static_cast<size_t>(f2) * H,
                            sc.h_flow.data() + static_cast<size_t>(f3) * H, H,
                            x_edge + static_cast<size_t>(e0) * kEdgeDim,
                            x_edge + static_cast<size_t>(e1) * kEdgeDim,
                            x_edge + static_cast<size_t>(e2) * kEdgeDim,
                            x_edge + static_cast<size_t>(e3) * kEdgeDim, kEdgeDim,
                            pe_feat + static_cast<size_t>(m0) * kPeDim,
                            pe_feat + static_cast<size_t>(m1) * kPeDim,
                            pe_feat + static_cast<size_t>(m2) * kPeDim,
                            pe_feat + static_cast<size_t>(m3) * kPeDim, kPeDim,
                            sc.tmp_h1_x4.data(),
                            sc.z_inputs_buf.data() + static_cast<size_t>(m0) * H,
                            sc.z_inputs_buf.data() + static_cast<size_t>(m1) * H,
                            sc.z_inputs_buf.data() + static_cast<size_t>(m2) * H,
                            sc.z_inputs_buf.data() + static_cast<size_t>(m3) * H
                        );
                    }
                    for (; s < n_sel; ++s) {
                        int m = sc.sel_m[s];
                        int p = static_cast<int>(pe_path[m]);
                        int e = static_cast<int>(pe_edge[m]);
                        int pf = static_cast<int>(owner_flow[p]);
                        mlp_row_cat4(
                            w->phi_z,
                            sc.h0_path.data() + static_cast<size_t>(p) * H, H,
                            sc.h_flow.data() + static_cast<size_t>(pf) * H, H,
                            x_edge + static_cast<size_t>(e) * kEdgeDim, kEdgeDim,
                            pe_feat + static_cast<size_t>(m) * kPeDim, kPeDim,
                            sc.tmp_h1.data(),
                            sc.z_inputs_buf.data() + static_cast<size_t>(m) * H
                        );
                    }
                    pool_grouped_rows(
                        sc,
                        sc.z_inputs_buf.data(),
                        sc.sel_m.data(),
                        pe_demand,
                        n_sel,
                        U,
                        H,
                        w->enable_alt_pool,
                        &w->demand_pool_ext,
                        sc.z_demand.data(),
                        sc.active_dem.data()
                    );
                }
            }
            float zero_dem[kDemDim] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            int r_idx = 0;
            for (; r_idx + 3 < n_act; r_idx += 4) {
                int u0 = sc.active_dem_list[r_idx], u1 = sc.active_dem_list[r_idx + 1];
                int u2 = sc.active_dem_list[r_idx + 2], u3 = sc.active_dem_list[r_idx + 3];
                int f0 = static_cast<int>(d_flow[u0]), f1 = static_cast<int>(d_flow[u1]);
                int f2 = static_cast<int>(d_flow[u2]), f3 = static_cast<int>(d_flow[u3]);
                int e0 = static_cast<int>(d_edge[u0]), e1 = static_cast<int>(d_edge[u1]);
                int e2 = static_cast<int>(d_edge[u2]), e3 = static_cast<int>(d_edge[u3]);
                const float* xd0 = x_demand ? (x_demand + static_cast<size_t>(u0) * kDemDim) : zero_dem;
                const float* xd1 = x_demand ? (x_demand + static_cast<size_t>(u1) * kDemDim) : zero_dem;
                const float* xd2 = x_demand ? (x_demand + static_cast<size_t>(u2) * kDemDim) : zero_dem;
                const float* xd3 = x_demand ? (x_demand + static_cast<size_t>(u3) * kDemDim) : zero_dem;
                float* h2_0 = sc.tmp_h2_x4.data();
                float* h2_1 = h2_0 + H;
                float* h2_2 = h2_1 + H;
                float* h2_3 = h2_2 + H;
                mlp_rows4_cat3(
                    w->phi_d,
                    sc.h_flow.data() + static_cast<size_t>(f0) * H,
                    sc.h_flow.data() + static_cast<size_t>(f1) * H,
                    sc.h_flow.data() + static_cast<size_t>(f2) * H,
                    sc.h_flow.data() + static_cast<size_t>(f3) * H, H,
                    x_edge + static_cast<size_t>(e0) * kEdgeDim,
                    x_edge + static_cast<size_t>(e1) * kEdgeDim,
                    x_edge + static_cast<size_t>(e2) * kEdgeDim,
                    x_edge + static_cast<size_t>(e3) * kEdgeDim, kEdgeDim,
                    xd0, xd1, xd2, xd3, kDemDim,
                    sc.tmp_h1_x4.data(),
                    h2_0, h2_1, h2_2, h2_3
                );
                int us[4] = {u0, u1, u2, u3};
                float* h2s[4] = {h2_0, h2_1, h2_2, h2_3};
                for (int k = 0; k < 4; ++k) {
                    float* zd = sc.z_demand.data() + static_cast<size_t>(us[k]) * H;
                    for (int j = 0; j < H; ++j) zd[j] += h2s[k][j];
                    layer_norm_inplace(w->norm_demand, zd);
                }
            }
            for (; r_idx < n_act; ++r_idx) {
                int u = sc.active_dem_list[r_idx];
                int f = static_cast<int>(d_flow[u]);
                int e = static_cast<int>(d_edge[u]);
                const float* xd = x_demand ? (x_demand + static_cast<size_t>(u) * kDemDim) : zero_dem;
                mlp_row_cat3(
                    w->phi_d,
                    sc.h_flow.data() + static_cast<size_t>(f) * H, H,
                    x_edge + static_cast<size_t>(e) * kEdgeDim, kEdgeDim,
                    xd, kDemDim,
                    sc.tmp_h1.data(),
                    sc.tmp_h2.data()
                );
                float* zd = sc.z_demand.data() + static_cast<size_t>(u) * H;
                for (int j = 0; j < H; ++j) zd[j] += sc.tmp_h2[j];
                layer_norm_inplace(w->norm_demand, zd);
            }
        }

        // 计算同边共享通路所需统计与消息（仅围绕 needed_edge，4 行分块计算 phi_s）
        if (!w->ablate_share) {
            sc.edge_deg.assign(E, 0);
            for (int u : sc.active_dem_list) {
                int e = static_cast<int>(d_edge[u]);
                if (sc.needed_edge[e]) sc.edge_deg[e] += 1;
            }
            sc.edge_off.assign(E + 1, 0);
            for (int e = 0; e < E; ++e) sc.edge_off[e + 1] = sc.edge_off[e] + sc.edge_deg[e];
            sc.edge_dems.resize(sc.edge_off[E]);
            sc.edge_cur.assign(sc.edge_off.begin(), sc.edge_off.begin() + E);
            sc.active_s_msg.resize(static_cast<size_t>(n_act) * H);
            sc.s_act_ranks.clear();
            sc.s_act_edges.clear();
            for (int r = 0; r < n_act; ++r) {
                int u = sc.active_dem_list[r];
                int e = static_cast<int>(d_edge[u]);
                if (sc.needed_edge[e]) {
                    sc.edge_dems[sc.edge_cur[e]++] = r;
                    sc.s_act_ranks.push_back(r);
                    sc.s_act_edges.push_back(e);
                }
            }
            const int n_s = static_cast<int>(sc.s_act_ranks.size());
            int k = 0;
            for (; k + 3 < n_s; k += 4) {
                int r0 = sc.s_act_ranks[k], r1 = sc.s_act_ranks[k + 1];
                int r2 = sc.s_act_ranks[k + 2], r3 = sc.s_act_ranks[k + 3];
                int u0 = sc.active_dem_list[r0], u1 = sc.active_dem_list[r1];
                int u2 = sc.active_dem_list[r2], u3 = sc.active_dem_list[r3];
                mlp_rows4_cat2(
                    w->phi_s,
                    sc.z_demand.data() + static_cast<size_t>(u0) * H,
                    sc.z_demand.data() + static_cast<size_t>(u1) * H,
                    sc.z_demand.data() + static_cast<size_t>(u2) * H,
                    sc.z_demand.data() + static_cast<size_t>(u3) * H, H,
                    x_edge + static_cast<size_t>(sc.s_act_edges[k]) * kEdgeDim,
                    x_edge + static_cast<size_t>(sc.s_act_edges[k + 1]) * kEdgeDim,
                    x_edge + static_cast<size_t>(sc.s_act_edges[k + 2]) * kEdgeDim,
                    x_edge + static_cast<size_t>(sc.s_act_edges[k + 3]) * kEdgeDim, kEdgeDim,
                    sc.tmp_h1_x4.data(),
                    sc.active_s_msg.data() + static_cast<size_t>(r0) * H,
                    sc.active_s_msg.data() + static_cast<size_t>(r1) * H,
                    sc.active_s_msg.data() + static_cast<size_t>(r2) * H,
                    sc.active_s_msg.data() + static_cast<size_t>(r3) * H
                );
            }
            for (; k < n_s; ++k) {
                int r = sc.s_act_ranks[k];
                int u = sc.active_dem_list[r];
                int e = sc.s_act_edges[k];
                mlp_row_cat2(
                    w->phi_s,
                    sc.z_demand.data() + static_cast<size_t>(u) * H, H,
                    x_edge + static_cast<size_t>(e) * kEdgeDim, kEdgeDim,
                    sc.tmp_h1.data(),
                    sc.active_s_msg.data() + static_cast<size_t>(r) * H
                );
            }
        }

        // 计算异向端口争用通路所需关联表与消息（仅围绕 needed_term，4 行分块计算 phi_c）
        if (!w->ablate_port && T > 0) {
            sc.term_deg.assign(T, 0);
            for (int r = 0; r < n_act; ++r) {
                int u = sc.active_dem_list[r];
                int e = static_cast<int>(d_edge[u]);
                int t0 = static_cast<int>(edge_terms[2 * e]);
                int t1 = static_cast<int>(edge_terms[2 * e + 1]);
                if (sc.needed_term[t0]) sc.term_deg[t0] += 1;
                if (sc.needed_term[t1]) sc.term_deg[t1] += 1;
            }
            sc.term_off.assign(T + 1, 0);
            for (int t = 0; t < T; ++t) sc.term_off[t + 1] = sc.term_off[t] + sc.term_deg[t];
            int total_td = sc.term_off[T];
            sc.term_dems.resize(total_td);
            sc.term_sides.resize(total_td);
            sc.term_cur.assign(sc.term_off.begin(), sc.term_off.begin() + T);
            sc.active_c_both.resize(static_cast<size_t>(2 * n_act) * H);
            sc.c_act_ranks.clear();
            sc.c_act_edges.clear();
            sc.c_act_terms.clear();
            sc.c_act_out_slots.clear();
            for (int r = 0; r < n_act; ++r) {
                int u = sc.active_dem_list[r];
                int e = static_cast<int>(d_edge[u]);
                int t0 = static_cast<int>(edge_terms[2 * e]);
                int t1 = static_cast<int>(edge_terms[2 * e + 1]);
                if (sc.needed_term[t0]) {
                    int pos = sc.term_cur[t0]++;
                    sc.term_dems[pos] = r;
                    sc.term_sides[pos] = 0;
                    sc.c_act_ranks.push_back(r);
                    sc.c_act_edges.push_back(e);
                    sc.c_act_terms.push_back(t0);
                    sc.c_act_out_slots.push_back(2 * r);
                }
                if (sc.needed_term[t1]) {
                    int pos = sc.term_cur[t1]++;
                    sc.term_dems[pos] = r;
                    sc.term_sides[pos] = 1;
                    sc.c_act_ranks.push_back(r);
                    sc.c_act_edges.push_back(e);
                    sc.c_act_terms.push_back(t1);
                    sc.c_act_out_slots.push_back(2 * r + 1);
                }
            }
            const int n_c = static_cast<int>(sc.c_act_ranks.size());
            int k = 0;
            for (; k + 3 < n_c; k += 4) {
                int u0 = sc.active_dem_list[sc.c_act_ranks[k]];
                int u1 = sc.active_dem_list[sc.c_act_ranks[k + 1]];
                int u2 = sc.active_dem_list[sc.c_act_ranks[k + 2]];
                int u3 = sc.active_dem_list[sc.c_act_ranks[k + 3]];
                mlp_rows4_cat3(
                    w->phi_c,
                    sc.z_demand.data() + static_cast<size_t>(u0) * H,
                    sc.z_demand.data() + static_cast<size_t>(u1) * H,
                    sc.z_demand.data() + static_cast<size_t>(u2) * H,
                    sc.z_demand.data() + static_cast<size_t>(u3) * H, H,
                    x_edge + static_cast<size_t>(sc.c_act_edges[k]) * kEdgeDim,
                    x_edge + static_cast<size_t>(sc.c_act_edges[k + 1]) * kEdgeDim,
                    x_edge + static_cast<size_t>(sc.c_act_edges[k + 2]) * kEdgeDim,
                    x_edge + static_cast<size_t>(sc.c_act_edges[k + 3]) * kEdgeDim, kEdgeDim,
                    x_term + static_cast<size_t>(sc.c_act_terms[k]) * kTermDim,
                    x_term + static_cast<size_t>(sc.c_act_terms[k + 1]) * kTermDim,
                    x_term + static_cast<size_t>(sc.c_act_terms[k + 2]) * kTermDim,
                    x_term + static_cast<size_t>(sc.c_act_terms[k + 3]) * kTermDim, kTermDim,
                    sc.tmp_h1_x4.data(),
                    sc.active_c_both.data() + static_cast<size_t>(sc.c_act_out_slots[k]) * H,
                    sc.active_c_both.data() + static_cast<size_t>(sc.c_act_out_slots[k + 1]) * H,
                    sc.active_c_both.data() + static_cast<size_t>(sc.c_act_out_slots[k + 2]) * H,
                    sc.active_c_both.data() + static_cast<size_t>(sc.c_act_out_slots[k + 3]) * H
                );
            }
            for (; k < n_c; ++k) {
                int u = sc.active_dem_list[sc.c_act_ranks[k]];
                int e = sc.c_act_edges[k];
                int t = sc.c_act_terms[k];
                mlp_row_cat3(
                    w->phi_c,
                    sc.z_demand.data() + static_cast<size_t>(u) * H, H,
                    x_edge + static_cast<size_t>(e) * kEdgeDim, kEdgeDim,
                    x_term + static_cast<size_t>(t) * kTermDim, kTermDim,
                    sc.tmp_h1.data(),
                    sc.active_c_both.data() + static_cast<size_t>(sc.c_act_out_slots[k]) * H
                );
            }
            if (static_cast<int>(sc.flow_seen_stamp.size()) < F) {
                sc.flow_seen_stamp.assign(F, 0);
            }
        }

        // 只为 needed_dem 计算 demand_edge_ctx = norm_edge_ctx(phi_r(...))（4 行分块批处理 phi_r）
        const int n_need = static_cast<int>(sc.needed_dem_list.size());
        const int phi_r_dim = kEdgeDim + 2 * H + 2;
        sc.dem_ctx.resize(static_cast<size_t>(n_need) * H);
        sc.phi_r_in_x4.resize(static_cast<size_t>(4) * phi_r_dim);
        sc.dem_to_need_slot.assign(U, -1);

        for (int n_idx = 0; n_idx < n_need; ++n_idx) {
            int u = sc.needed_dem_list[n_idx];
            sc.dem_to_need_slot[u] = n_idx;
            int e_u = static_cast<int>(d_edge[u]);
            int f_u = static_cast<int>(d_flow[u]);
            int r_u = sc.dem_active_rank[u];
            int slot4 = n_idx & 3;
            float* r_in = sc.phi_r_in_x4.data() + static_cast<size_t>(slot4) * phi_r_dim;

            // [0..kEdgeDim) = x_edge[e_u]
            const float* xe_u = x_edge + static_cast<size_t>(e_u) * kEdgeDim;
            std::copy(xe_u, xe_u + kEdgeDim, r_in);

            // [kEdgeDim .. kEdgeDim + H) = m_share, [end - 2] = log1p(n_share)
            float* m_share_ptr = r_in + kEdgeDim;
            float log_n_share = 0.0f;
            if (w->ablate_share) {
                std::fill(m_share_ptr, m_share_ptr + H, 0.0f);
            } else {
                int beg = sc.edge_off[e_u];
                int end = sc.edge_off[e_u + 1];
                int cnt = end - beg;
                if (cnt <= 1) {
                    std::fill(m_share_ptr, m_share_ptr + H, 0.0f);
                } else {
                    std::fill(m_share_ptr, m_share_ptr + H, 0.0f);
                    for (int p = beg; p < end; ++p) {
                        int r_v = sc.edge_dems[p];
                        const float* sv = sc.active_s_msg.data() + static_cast<size_t>(r_v) * H;
                        for (int j = 0; j < H; ++j) m_share_ptr[j] += sv[j];
                    }
                    const float* s_self = sc.active_s_msg.data() + static_cast<size_t>(r_u) * H;
                    float inv_other = 1.0f / static_cast<float>(cnt - 1);
                    for (int j = 0; j < H; ++j) {
                        m_share_ptr[j] = (m_share_ptr[j] - s_self[j]) * inv_other;
                    }
                    log_n_share = std::log1p(static_cast<float>(cnt - 1));
                }
            }

            // [kEdgeDim + H .. kEdgeDim + 2H) = m_port, [end - 1] = log1p(n_port)
            float* m_port_ptr = r_in + kEdgeDim + H;
            float log_n_port = 0.0f;
            if (w->ablate_port || T == 0) {
                std::fill(m_port_ptr, m_port_ptr + H, 0.0f);
            } else {
                std::fill(m_port_ptr, m_port_ptr + H, 0.0f);
                int total_port_cnt = 0;
                int stamp = ++sc.stamp;
                if (stamp == 0) {
                    std::fill(sc.flow_seen_stamp.begin(), sc.flow_seen_stamp.end(), 0);
                    stamp = ++sc.stamp;
                }
                int distinct_comp_flows = 0;

                for (int side_u = 0; side_u < 2; ++side_u) {
                    int t = static_cast<int>(edge_terms[2 * e_u + side_u]);
                    int beg = sc.term_off[t];
                    int end = sc.term_off[t + 1];
                    int t_cnt = end - beg;
                    int es_cnt = 0;
                    int ft_cnt = 0;
                    std::fill(sc.term_sum_vec.begin(), sc.term_sum_vec.end(), 0.0f);
                    std::fill(sc.es_sum_vec.begin(), sc.es_sum_vec.end(), 0.0f);
                    std::fill(sc.ft_sum_vec.begin(), sc.ft_sum_vec.end(), 0.0f);

                    for (int pos = beg; pos < end; ++pos) {
                        int r_v = sc.term_dems[pos];
                        int s_v = static_cast<int>(sc.term_sides[pos]);
                        int v = sc.active_dem_list[r_v];
                        int e_v = static_cast<int>(d_edge[v]);
                        int f_v = static_cast<int>(d_flow[v]);
                        const float* cv = sc.active_c_both.data() + static_cast<size_t>(2 * r_v + s_v) * H;
                        for (int j = 0; j < H; ++j) sc.term_sum_vec[j] += cv[j];
                        if (e_v == e_u && s_v == side_u) {
                            es_cnt += 1;
                            for (int j = 0; j < H; ++j) sc.es_sum_vec[j] += cv[j];
                        }
                        if (f_v == f_u) {
                            ft_cnt += 1;
                            for (int j = 0; j < H; ++j) sc.ft_sum_vec[j] += cv[j];
                        }
                        if (e_v != e_u && f_v != f_u) {
                            if (sc.flow_seen_stamp[f_v] != stamp) {
                                sc.flow_seen_stamp[f_v] = stamp;
                                distinct_comp_flows += 1;
                            }
                        }
                    }
                    int inc_cnt = t_cnt - es_cnt - ft_cnt + 1;
                    if (inc_cnt > 0) {
                        const float* c_self = sc.active_c_both.data() + static_cast<size_t>(2 * r_u + side_u) * H;
                        for (int j = 0; j < H; ++j) {
                            m_port_ptr[j] += sc.term_sum_vec[j] - sc.es_sum_vec[j] - sc.ft_sum_vec[j] + c_self[j];
                        }
                        total_port_cnt += inc_cnt;
                    }
                }
                if (total_port_cnt > 0) {
                    float inv_pc = 1.0f / static_cast<float>(total_port_cnt);
                    for (int j = 0; j < H; ++j) m_port_ptr[j] *= inv_pc;
                } else {
                    std::fill(m_port_ptr, m_port_ptr + H, 0.0f);
                }
                log_n_port = std::log1p(static_cast<float>(distinct_comp_flows));
            }

            r_in[kEdgeDim + 2 * H] = log_n_share;
            r_in[kEdgeDim + 2 * H + 1] = log_n_port;

            if (slot4 == 3) {
                int base_idx = n_idx - 3;
                float* c0 = sc.dem_ctx.data() + static_cast<size_t>(base_idx) * H;
                float* c1 = c0 + H;
                float* c2 = c1 + H;
                float* c3 = c2 + H;
                const float* i0 = sc.phi_r_in_x4.data();
                const float* i1 = i0 + phi_r_dim;
                const float* i2 = i1 + phi_r_dim;
                const float* i3 = i2 + phi_r_dim;
                mlp_rows4(w->phi_r, i0, i1, i2, i3, sc.tmp_h1_x4.data(), c0, c1, c2, c3);
                layer_norm_inplace(w->norm_edge_ctx, c0);
                layer_norm_inplace(w->norm_edge_ctx, c1);
                layer_norm_inplace(w->norm_edge_ctx, c2);
                layer_norm_inplace(w->norm_edge_ctx, c3);
            }
        }
        for (int n_idx = (n_need & ~3); n_idx < n_need; ++n_idx) {
            int slot4 = n_idx & 3;
            const float* r_in = sc.phi_r_in_x4.data() + static_cast<size_t>(slot4) * phi_r_dim;
            float* ctx_out = sc.dem_ctx.data() + static_cast<size_t>(n_idx) * H;
            mlp_row(w->phi_r, r_in, sc.tmp_h1.data(), ctx_out);
            layer_norm_inplace(w->norm_edge_ctx, ctx_out);
        }

        // 只为焦点流的候选路径 own_paths 计算 h_path 与打分（CSR 展开避免二次 vector 分配）
        sc.own_hp.resize(static_cast<size_t>(n_own_p) * H);
        if (n_own_p > 0) {
            sc.path_to_own_slot.assign(P, -1);
            for (int idx = 0; idx < n_own_p; ++idx) {
                sc.path_to_own_slot[sc.own_paths[idx]] = idx;
            }
            if (has_pe) {
                sc.own_p_deg.assign(n_own_p, 0);
                for (int m = 0; m < M; ++m) {
                    int slot = sc.path_to_own_slot[pe_path[m]];
                    if (slot >= 0) sc.own_p_deg[slot] += 1;
                }
                sc.own_p_off.assign(n_own_p + 1, 0);
                for (int idx = 0; idx < n_own_p; ++idx) sc.own_p_off[idx + 1] = sc.own_p_off[idx] + sc.own_p_deg[idx];
                sc.own_p_dems.resize(sc.own_p_off[n_own_p]);
                sc.own_p_cur.assign(sc.own_p_off.begin(), sc.own_p_off.begin() + n_own_p);
                for (int m = 0; m < M; ++m) {
                    int slot = sc.path_to_own_slot[pe_path[m]];
                    if (slot >= 0) {
                        sc.own_p_dems[sc.own_p_cur[slot]++] = sc.dem_to_need_slot[pe_demand[m]];
                    }
                }
                for (int idx = 0; idx < n_own_p; ++idx) {
                    int p = sc.own_paths[idx];
                    int beg = sc.own_p_off[idx];
                    int end = sc.own_p_off[idx + 1];
                    int cnt = end - beg;
                    if (cnt == 0) {
                        std::fill(sc.tmp_h3.data(), sc.tmp_h3.data() + H, 0.0f);
                    } else if (!w->enable_bottleneck_pool) {
                        std::fill(sc.tmp_h3.data(), sc.tmp_h3.data() + H, 0.0f);
                        for (int pos = beg; pos < end; ++pos) {
                            const float* v = sc.dem_ctx.data() + static_cast<size_t>(sc.own_p_dems[pos]) * H;
                            for (int j = 0; j < H; ++j) sc.tmp_h3[j] += v[j];
                        }
                        float inv_c = 1.0f / static_cast<float>(cnt);
                        for (int j = 0; j < H; ++j) sc.tmp_h3[j] *= inv_c;
                    } else {
                        sc.hop_ptrs.resize(cnt);
                        for (int k = 0; k < cnt; ++k) {
                            sc.hop_ptrs[k] = sc.dem_ctx.data() + static_cast<size_t>(sc.own_p_dems[beg + k]) * H;
                        }
                        pool_single_group(sc, sc.hop_ptrs.data(), cnt, H, w->hop_pool_ext, sc.tmp_h3.data());
                    }
                    const float* h0p = sc.h0_path.data() + static_cast<size_t>(p) * H;
                    float* hp_out = sc.own_hp.data() + static_cast<size_t>(idx) * H;
                    mlp_row_cat3(w->phi_p, h0p, H, h_f_self, H, sc.tmp_h3.data(), H, sc.tmp_h1.data(), hp_out);
                    for (int j = 0; j < H; ++j) hp_out[j] += h0p[j];
                    layer_norm_inplace(w->norm_path, hp_out);
                }
            } else {
                std::fill(sc.tmp_h3.data(), sc.tmp_h3.data() + H, 0.0f);
                for (int idx = 0; idx < n_own_p; ++idx) {
                    int p = sc.own_paths[idx];
                    const float* h0p = sc.h0_path.data() + static_cast<size_t>(p) * H;
                    float* hp_out = sc.own_hp.data() + static_cast<size_t>(idx) * H;
                    mlp_row_cat3(w->phi_p, h0p, H, h_f_self, H, sc.tmp_h3.data(), H, sc.tmp_h1.data(), hp_out);
                    for (int j = 0; j < H; ++j) hp_out[j] += h0p[j];
                    layer_norm_inplace(w->norm_path, hp_out);
                }
            }

            for (int idx = 0; idx < n_own_p; ++idx) {
                const float* hp = sc.own_hp.data() + static_cast<size_t>(idx) * H;
                sc.path_scores[idx] = score_single_path_with_wflow(*w, sc.tmp_wf.data(), hp, sc.tmp_h1.data(), sc.tmp_h2.data());
            }
        }

        // 计算 KEEP 与 CANCEL logits（基础头 + P0-2 竞争感知统一协同头）
        mlp_row(w->actor_keep_head, sc.tmp_fn.data(), sc.tmp_h1.data(), &keep_logit);
        if (has_cancel) {
            mlp_row(w->actor_cancel_head, sc.tmp_fn.data(), sc.tmp_h1.data(), &cancel_logit);
        }

        if (w->enable_unified_head) {
            // srv_ctx / tar_ctx：对应 _pool_held_demand_ctx = 0.5 * (mean + max)
            std::fill(sc.srv_ctx.begin(), sc.srv_ctx.end(), 0.0f);
            std::fill(sc.tar_ctx.begin(), sc.tar_ctx.end(), 0.0f);
            if (x_demand != nullptr) {
                int srv_cnt = 0;
                int tar_cnt = 0;
                std::fill(sc.srv_max.begin(), sc.srv_max.end(), -std::numeric_limits<float>::infinity());
                std::fill(sc.tar_max.begin(), sc.tar_max.end(), -std::numeric_limits<float>::infinity());
                for (int n_idx = 0; n_idx < n_need; ++n_idx) {
                    int u = sc.needed_dem_list[n_idx];
                    if (d_flow[u] != flow_index) continue;
                    const float* xd = x_demand + static_cast<size_t>(u) * kDemDim;
                    const float* ctx = sc.dem_ctx.data() + static_cast<size_t>(n_idx) * H;
                    if (xd[0] > 0.5f) {
                        for (int j = 0; j < H; ++j) {
                            sc.srv_ctx[j] += ctx[j];
                            if (ctx[j] > sc.srv_max[j]) sc.srv_max[j] = ctx[j];
                        }
                        srv_cnt += 1;
                    }
                    if (xd[1] > 0.5f) {
                        for (int j = 0; j < H; ++j) {
                            sc.tar_ctx[j] += ctx[j];
                            if (ctx[j] > sc.tar_max[j]) sc.tar_max[j] = ctx[j];
                        }
                        tar_cnt += 1;
                    }
                }
                if (srv_cnt > 0) {
                    float inv_s = 1.0f / static_cast<float>(srv_cnt);
                    for (int j = 0; j < H; ++j) sc.srv_ctx[j] = 0.5f * (sc.srv_ctx[j] * inv_s + sc.srv_max[j]);
                }
                if (tar_cnt > 0) {
                    float inv_t = 1.0f / static_cast<float>(tar_cnt);
                    for (int j = 0; j < H; ++j) sc.tar_ctx[j] = 0.5f * (sc.tar_ctx[j] * inv_t + sc.tar_max[j]);
                }
            }

            sc.feas_ptrs.clear();
            for (int idx = 0; idx < n_own_p; ++idx) {
                int p = sc.own_paths[idx];
                if (x_path[static_cast<size_t>(p) * kPathDim + 14] > 0.5f) {
                    sc.feas_ptrs.push_back(sc.own_hp.data() + static_cast<size_t>(idx) * H);
                }
            }
            pool_single_group(sc, sc.feas_ptrs.data(), static_cast<int>(sc.feas_ptrs.size()), H, w->actor_post_cand_pool, sc.cand_ctx.data());

            std::copy(sc.srv_ctx.begin(), sc.srv_ctx.end(), sc.comp_tri.data());
            std::copy(sc.tar_ctx.begin(), sc.tar_ctx.end(), sc.comp_tri.data() + H);
            std::copy(sc.cand_ctx.begin(), sc.cand_ctx.end(), sc.comp_tri.data() + 2 * H);

            mlp_row_cat2(w->actor_keep_act_proj, h_f_self, H, sc.comp_tri.data(), 3 * H, sc.tmp_h1.data(), sc.h_act.data());
            layer_norm_inplace(w->actor_keep_act_norm, sc.h_act.data());
            float uni_k = score_single_path_with_wflow(*w, sc.tmp_wf.data(), sc.h_act.data(), sc.tmp_h1.data(), sc.tmp_h2.data());
            float ctx_k = 0.0f;
            mlp_row(w->actor_keep_ctx_head, sc.comp_tri.data(), sc.tmp_h1.data(), &ctx_k);
            keep_logit += w->actor_keep_uni_scale * uni_k + ctx_k;

            if (has_cancel) {
                mlp_row_cat2(w->actor_cancel_act_proj, h_f_self, H, sc.comp_tri.data(), 3 * H, sc.tmp_h1.data(), sc.h_act.data());
                layer_norm_inplace(w->actor_cancel_act_norm, sc.h_act.data());
                float uni_c = score_single_path_with_wflow(*w, sc.tmp_wf.data(), sc.h_act.data(), sc.tmp_h1.data(), sc.tmp_h2.data());
                float ctx_c = 0.0f;
                mlp_row(w->actor_cancel_ctx_head, sc.comp_tri.data(), sc.tmp_h1.data(), &ctx_c);
                cancel_logit += w->actor_cancel_uni_scale * uni_c + ctx_c;
            }
        }
    }

    // 5) 按 [KEEP, (CANCEL 若允许), *ROUTE_p] 顺序构造返回列表
    const Py_ssize_t total_actions = 1 + (has_cancel ? 1 : 0) + n_own_p;
    PyObject* out_list = PyList_New(total_actions);
    if (!out_list) {
        return nullptr;
    }
    Py_ssize_t cursor = 0;
    PyObject* v_keep = PyFloat_FromDouble(static_cast<double>(keep_logit));
    if (!v_keep) { Py_DECREF(out_list); return nullptr; }
    PyList_SET_ITEM(out_list, cursor++, v_keep);

    if (has_cancel) {
        PyObject* v_cancel = PyFloat_FromDouble(static_cast<double>(cancel_logit));
        if (!v_cancel) { Py_DECREF(out_list); return nullptr; }
        PyList_SET_ITEM(out_list, cursor++, v_cancel);
    }
    for (int idx = 0; idx < n_own_p; ++idx) {
        PyObject* vp = PyFloat_FromDouble(static_cast<double>(sc.path_scores[idx]));
        if (!vp) { Py_DECREF(out_list); return nullptr; }
        PyList_SET_ITEM(out_list, cursor++, vp);
    }
    return out_list;
}

PyMethodDef kMethods[] = {
    {"create_actor_weights", py_create_actor_weights, METH_VARARGS,
     "提取 R3 Actor 连续 FP32 权重并构建 C++17 推理句柄"},
    {"infer_flow_logits", py_infer_flow_logits, METH_VARARGS,
     "在 CPU 上等价计算单条聚焦流的全部候选动作 logits"},
    {nullptr, nullptr, 0, nullptr},
};

struct PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "r3_actor_infer",
    "C++17 R3 Actor 单流焦点推理加速扩展",
    -1,
    kMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit_r3_actor_infer(void) {
    return PyModule_Create(&kModuleDef);
}

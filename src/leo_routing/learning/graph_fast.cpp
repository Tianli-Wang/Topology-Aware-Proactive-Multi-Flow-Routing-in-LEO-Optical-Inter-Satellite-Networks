// C++17 异构图局部切片与整数索引化整轮构图核心（严格等价于 PyTorch / Python 参考实现）
//
// 提供两项核心加速能力：
// 1. slice_local_substep_cpp：一步完成焦点流 1-hop 资源邻域筛选与 5 张特征矩阵 + 8 张索引表的紧凑重编码，
//    消除轮内每流建图上万次 PyTorch `index_select` / `nonzero` / `cumsum` 小张量调度开销；
// 2. build_round_graph_cpp：在整轮首部以平坦 int32 物理边/终端编号完成所有路径物理可行性校验、
//    受阻解锁等待估计、FP64 FOU-PAT 就绪与预约释放积分、流内边际与绕行后悔计算，以及全套异构特征与
//    master/active 索引矩阵直接输出，彻底消灭上百万次 Python Edge 哈希与字典查询开销。

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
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

// ---------------------------------------------------------------------------
// RAII Py_buffer 只读守卫
// ---------------------------------------------------------------------------
struct ReadBuf {
    Py_buffer view{};
    bool active = false;

    ReadBuf() = default;
    ReadBuf(const ReadBuf&) = delete;
    ReadBuf& operator=(const ReadBuf&) = delete;
    ~ReadBuf() {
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
            PyErr_SetString(PyExc_ValueError, "graph_fast: 输入缓冲区必须为 C 连续内存");
            return false;
        }
        if (expected_itemsize > 0 && view.len > 0 && view.itemsize != expected_itemsize) {
            PyErr_SetString(PyExc_TypeError, "graph_fast: 输入缓冲元素字节大小不匹配");
            return false;
        }
        return true;
    }

    const float* f32() const noexcept { return static_cast<const float*>(view.buf); }
    const double* f64() const noexcept { return static_cast<const double*>(view.buf); }
    const int64_t* i64() const noexcept { return static_cast<const int64_t*>(view.buf); }
    const int32_t* i32() const noexcept { return static_cast<const int32_t*>(view.buf); }
    const uint8_t* u8() const noexcept { return static_cast<const uint8_t*>(view.buf); }
    Py_ssize_t n_f32() const noexcept { return view.len / static_cast<Py_ssize_t>(sizeof(float)); }
    Py_ssize_t n_f64() const noexcept { return view.len / static_cast<Py_ssize_t>(sizeof(double)); }
    Py_ssize_t n_i64() const noexcept { return view.len / static_cast<Py_ssize_t>(sizeof(int64_t)); }
    Py_ssize_t n_i32() const noexcept { return view.len / static_cast<Py_ssize_t>(sizeof(int32_t)); }
    Py_ssize_t n_u8() const noexcept { return view.len; }
};

template <typename T>
inline PyObject* alloc_bytearray(Py_ssize_t count, T** out_ptr) {
    Py_ssize_t nbytes = count * static_cast<Py_ssize_t>(sizeof(T));
    PyObject* obj = PyByteArray_FromStringAndSize(nullptr, nbytes);
    if (!obj) {
        return nullptr;
    }
    *out_ptr = reinterpret_cast<T*>(PyByteArray_AS_STRING(obj));
    return obj;
}

template <typename T>
inline void gather_rows_by_indices(
    const T* __restrict src,
    int cols,
    const int* __restrict indices,
    int count,
    T* __restrict dst
) noexcept {
    const size_t row_bytes = static_cast<size_t>(cols) * sizeof(T);
    for (int i = 0; i < count; ++i) {
        std::memcpy(
            dst + static_cast<size_t>(i) * cols,
            src + static_cast<size_t>(indices[i]) * cols,
            row_bytes
        );
    }
}

// ===========================================================================
// 模块 1：C++17 局部子图切片器（slice_local_substep_cpp）
// ===========================================================================
struct SliceScratch {
    std::vector<uint8_t> own_edge_mask;
    std::vector<uint8_t> own_term_mask;
    std::vector<uint8_t> keep_d;
    std::vector<uint8_t> keep_f;
    std::vector<uint8_t> keep_p;
    std::vector<uint8_t> keep_e;
    std::vector<uint8_t> keep_t;
    std::vector<int> f_map;
    std::vector<int> p_map;
    std::vector<int> e_map;
    std::vector<int> d_map;
    std::vector<int> t_map;
    std::vector<int> flow_ids;
    std::vector<int> path_ids;
    std::vector<int> edge_ids;
    std::vector<int> term_ids;
    std::vector<int> demand_ids;
    std::vector<int> hop_ids;
};

PyObject* py_slice_local_substep(PyObject* /*self*/, PyObject* args) {
    int flow_index = 0;
    PyObject *x_flow_o = nullptr, *x_path_o = nullptr, *x_edge_o = nullptr;
    PyObject *x_term_o = nullptr, *x_demand_o = nullptr;
    PyObject *p_owner_o = nullptr, *p_slot_o = nullptr;
    PyObject *pe_p_o = nullptr, *pe_e_o = nullptr, *pe_d_o = nullptr, *pe_f_o = nullptr;
    PyObject *d_f_o = nullptr, *d_e_o = nullptr, *e_t_o = nullptr;
    PyObject *pend_o = nullptr, *act_d_o = nullptr, *act_pe_o = nullptr;

    if (!PyArg_ParseTuple(
            args, "iOOOOOOOOOOOOOOOOO",
            &flow_index,
            &x_flow_o, &x_path_o, &x_edge_o, &x_term_o, &x_demand_o,
            &p_owner_o, &p_slot_o,
            &pe_p_o, &pe_e_o, &pe_d_o, &pe_f_o,
            &d_f_o, &d_e_o, &e_t_o,
            &pend_o, &act_d_o, &act_pe_o)) {
        return nullptr;
    }

    ReadBuf b_xf, b_xp, b_xe, b_xt, b_xd;
    ReadBuf b_po, b_ps, b_pep, b_pee, b_ped, b_pef, b_df, b_de, b_et;
    ReadBuf b_pend, b_ad, b_ape;
    if (!b_xf.acquire(x_flow_o, 4) || !b_xp.acquire(x_path_o, 4) ||
        !b_xe.acquire(x_edge_o, 4) || !b_xt.acquire(x_term_o, 4) ||
        !b_xd.acquire(x_demand_o, 4) ||
        !b_po.acquire(p_owner_o, 8) || !b_ps.acquire(p_slot_o, 8) ||
        !b_pep.acquire(pe_p_o, 8) || !b_pee.acquire(pe_e_o, 8) ||
        !b_ped.acquire(pe_d_o, 8) || !b_pef.acquire(pe_f_o, 4) ||
        !b_df.acquire(d_f_o, 8) || !b_de.acquire(d_e_o, 8) ||
        !b_et.acquire(e_t_o, 8) ||
        !b_pend.acquire(pend_o, 1) || !b_ad.acquire(act_d_o, 1) ||
        !b_ape.acquire(act_pe_o, 1)) {
        return nullptr;
    }

    const int F = static_cast<int>(b_xf.n_f32() / kFlowDim);
    const int P = static_cast<int>(b_xp.n_f32() / kPathDim);
    const int E = static_cast<int>(b_xe.n_f32() / kEdgeDim);
    const int T = static_cast<int>(b_xt.n_f32() / kTermDim);
    const int D = static_cast<int>(b_df.n_i64());
    const int M = static_cast<int>(b_pep.n_i64());

    if (flow_index < 0 || flow_index >= F) {
        PyErr_SetString(PyExc_IndexError, "flow_index 超出流数量范围");
        return nullptr;
    }

    const float* x_flow = b_xf.f32();
    const float* x_path = b_xp.f32();
    const float* x_edge = b_xe.f32();
    const float* x_term = b_xt.f32();
    const float* x_demand = b_xd.f32();
    const int64_t* path_owner = b_po.i64();
    const int64_t* path_slot = b_ps.i64();
    const int64_t* pe_path = b_pep.i64();
    const int64_t* pe_edge = b_pee.i64();
    const int64_t* pe_dem = b_ped.i64();
    const float* pe_feat = b_pef.f32();
    const int64_t* d_flow = b_df.i64();
    const int64_t* d_edge = b_de.i64();
    const int64_t* edge_terms = b_et.i64();
    const uint8_t* pending = b_pend.u8();
    const uint8_t* d_active = b_ad.u8();
    const uint8_t* pe_active = b_ape.u8();

    thread_local SliceScratch sc;

    // 1) 检查焦点流是否存在活跃需求或未决路径
    bool has_own_d = false;
    sc.own_edge_mask.assign(E, 0);
    sc.own_term_mask.assign(T, 0);
    bool any_own_edge = false;
    for (int u = 0; u < D; ++u) {
        if (d_active[u] && d_flow[u] == flow_index) {
            has_own_d = true;
            int e = static_cast<int>(d_edge[u]);
            sc.own_edge_mask[e] = 1;
            any_own_edge = true;
            if (T > 0) {
                sc.own_term_mask[static_cast<int>(edge_terms[2 * e])] = 1;
                sc.own_term_mask[static_cast<int>(edge_terms[2 * e + 1])] = 1;
            }
        }
    }
    bool has_own_p = false;
    for (int p = 0; p < P; ++p) {
        if (path_owner[p] == flow_index && pending[flow_index]) {
            has_own_p = true;
            break;
        }
    }

    if (!has_own_d && !has_own_p) {
        // 空孤立节点快路径（仅返回 [flow_index] 单流列表）
        PyObject* empty_tuple = Py_BuildValue("(i)", flow_index);
        return empty_tuple;
    }

    // 2) 筛出共享边或共享端激光终端的 1-hop 邻域需求
    sc.keep_d.assign(D, 0);
    sc.demand_ids.clear();
    sc.keep_f.assign(F, 0);
    sc.keep_f[flow_index] = 1;
    sc.keep_e.assign(E, 0);
    for (int u = 0; u < D; ++u) {
        if (!d_active[u]) continue;
        int e = static_cast<int>(d_edge[u]);
        bool share = (sc.own_edge_mask[e] != 0);
        if (!share && T > 0 && any_own_edge) {
            int t0 = static_cast<int>(edge_terms[2 * e]);
            int t1 = static_cast<int>(edge_terms[2 * e + 1]);
            share = (sc.own_term_mask[t0] != 0) || (sc.own_term_mask[t1] != 0);
        }
        if (share) {
            sc.keep_d[u] = 1;
            sc.demand_ids.push_back(u);
            sc.keep_f[static_cast<int>(d_flow[u])] = 1;
            sc.keep_e[e] = 1;
        }
    }

    sc.keep_p.assign(P, 0);
    sc.path_ids.clear();
    for (int p = 0; p < P; ++p) {
        int owner = static_cast<int>(path_owner[p]);
        if (pending[owner] && sc.keep_f[owner]) {
            sc.keep_p[p] = 1;
            sc.path_ids.push_back(p);
        }
    }

    sc.hop_ids.clear();
    for (int m = 0; m < M; ++m) {
        if (pe_active[m] && sc.keep_d[static_cast<int>(pe_dem[m])]) {
            sc.hop_ids.push_back(m);
        }
    }

    sc.flow_ids.clear();
    sc.f_map.assign(F, -1);
    for (int f = 0; f < F; ++f) {
        if (sc.keep_f[f]) {
            sc.f_map[f] = static_cast<int>(sc.flow_ids.size());
            sc.flow_ids.push_back(f);
        }
    }

    sc.p_map.assign(P, -1);
    for (size_t i = 0; i < sc.path_ids.size(); ++i) {
        sc.p_map[sc.path_ids[i]] = static_cast<int>(i);
    }

    sc.edge_ids.clear();
    sc.e_map.assign(E, -1);
    sc.keep_t.assign(T, 0);
    for (int e = 0; e < E; ++e) {
        if (sc.keep_e[e]) {
            sc.e_map[e] = static_cast<int>(sc.edge_ids.size());
            sc.edge_ids.push_back(e);
            if (T > 0) {
                sc.keep_t[static_cast<int>(edge_terms[2 * e])] = 1;
                sc.keep_t[static_cast<int>(edge_terms[2 * e + 1])] = 1;
            }
        }
    }

    sc.d_map.assign(D, -1);
    for (size_t i = 0; i < sc.demand_ids.size(); ++i) {
        sc.d_map[sc.demand_ids[i]] = static_cast<int>(i);
    }

    sc.term_ids.clear();
    sc.t_map.assign(T, -1);
    for (int t = 0; t < T; ++t) {
        if (sc.keep_t[t]) {
            sc.t_map[t] = static_cast<int>(sc.term_ids.size());
            sc.term_ids.push_back(t);
        }
    }

    const int nF = static_cast<int>(sc.flow_ids.size());
    const int nP = static_cast<int>(sc.path_ids.size());
    const int nE = static_cast<int>(sc.edge_ids.size());
    const int nT = static_cast<int>(sc.term_ids.size());
    const int nD = static_cast<int>(sc.demand_ids.size());
    const int nM = static_cast<int>(sc.hop_ids.size());

    // 3) 分配 bytearray 输出缓冲并一次拷贝切片与重映射索引
    float *o_xf = nullptr, *o_xp = nullptr, *o_xe = nullptr, *o_xt = nullptr, *o_xd = nullptr, *o_pef = nullptr;
    int64_t *o_po = nullptr, *o_ps = nullptr, *o_pep = nullptr, *o_pee = nullptr, *o_ped = nullptr;
    int64_t *o_df = nullptr, *o_de = nullptr, *o_et = nullptr;

    PyObject* ba_xf = alloc_bytearray(static_cast<Py_ssize_t>(nF) * kFlowDim, &o_xf);
    PyObject* ba_xp = alloc_bytearray(static_cast<Py_ssize_t>(nP) * kPathDim, &o_xp);
    PyObject* ba_xe = alloc_bytearray(static_cast<Py_ssize_t>(nE) * kEdgeDim, &o_xe);
    PyObject* ba_xt = alloc_bytearray(static_cast<Py_ssize_t>(nT) * kTermDim, &o_xt);
    PyObject* ba_xd = alloc_bytearray(static_cast<Py_ssize_t>(nD) * kDemDim, &o_xd);
    PyObject* ba_po = alloc_bytearray(nP, &o_po);
    PyObject* ba_ps = alloc_bytearray(nP, &o_ps);
    PyObject* ba_pep = alloc_bytearray(nM, &o_pep);
    PyObject* ba_pee = alloc_bytearray(nM, &o_pee);
    PyObject* ba_ped = alloc_bytearray(nM, &o_ped);
    PyObject* ba_pef = alloc_bytearray(static_cast<Py_ssize_t>(nM) * kPeDim, &o_pef);
    PyObject* ba_df = alloc_bytearray(nD, &o_df);
    PyObject* ba_de = alloc_bytearray(nD, &o_de);
    PyObject* ba_et = alloc_bytearray(static_cast<Py_ssize_t>(nE) * 2, &o_et);
    PyObject* kept_list = PyList_New(nF);

    if (!ba_xf || !ba_xp || !ba_xe || !ba_xt || !ba_xd ||
        !ba_po || !ba_ps || !ba_pep || !ba_pee || !ba_ped || !ba_pef ||
        !ba_df || !ba_de || !ba_et || !kept_list) {
        Py_XDECREF(ba_xf); Py_XDECREF(ba_xp); Py_XDECREF(ba_xe); Py_XDECREF(ba_xt); Py_XDECREF(ba_xd);
        Py_XDECREF(ba_po); Py_XDECREF(ba_ps); Py_XDECREF(ba_pep); Py_XDECREF(ba_pee);
        Py_XDECREF(ba_ped); Py_XDECREF(ba_pef); Py_XDECREF(ba_df); Py_XDECREF(ba_de);
        Py_XDECREF(ba_et); Py_XDECREF(kept_list);
        return nullptr;
    }

    gather_rows_by_indices(x_flow, kFlowDim, sc.flow_ids.data(), nF, o_xf);
    gather_rows_by_indices(x_path, kPathDim, sc.path_ids.data(), nP, o_xp);
    gather_rows_by_indices(x_edge, kEdgeDim, sc.edge_ids.data(), nE, o_xe);
    gather_rows_by_indices(x_term, kTermDim, sc.term_ids.data(), nT, o_xt);
    gather_rows_by_indices(x_demand, kDemDim, sc.demand_ids.data(), nD, o_xd);
    gather_rows_by_indices(pe_feat, kPeDim, sc.hop_ids.data(), nM, o_pef);

    for (int i = 0; i < nF; ++i) {
        PyObject* v = PyLong_FromLong(sc.flow_ids[i]);
        if (!v) {
            Py_DECREF(ba_xf); Py_DECREF(ba_xp); Py_DECREF(ba_xe); Py_DECREF(ba_xt); Py_DECREF(ba_xd);
            Py_DECREF(ba_po); Py_DECREF(ba_ps); Py_DECREF(ba_pep); Py_DECREF(ba_pee);
            Py_DECREF(ba_ped); Py_DECREF(ba_pef); Py_DECREF(ba_df); Py_DECREF(ba_de);
            Py_DECREF(ba_et); Py_DECREF(kept_list);
            return nullptr;
        }
        PyList_SET_ITEM(kept_list, i, v);
    }

    for (int i = 0; i < nP; ++i) {
        int p = sc.path_ids[i];
        o_po[i] = sc.f_map[static_cast<int>(path_owner[p])];
        o_ps[i] = path_slot[p];
    }
    for (int i = 0; i < nM; ++i) {
        int m = sc.hop_ids[i];
        o_pep[i] = sc.p_map[static_cast<int>(pe_path[m])];
        o_pee[i] = sc.e_map[static_cast<int>(pe_edge[m])];
        o_ped[i] = sc.d_map[static_cast<int>(pe_dem[m])];
    }
    for (int i = 0; i < nD; ++i) {
        int u = sc.demand_ids[i];
        o_df[i] = sc.f_map[static_cast<int>(d_flow[u])];
        o_de[i] = sc.e_map[static_cast<int>(d_edge[u])];
    }
    for (int i = 0; i < nE; ++i) {
        int e = sc.edge_ids[i];
        o_et[2 * i] = sc.t_map[static_cast<int>(edge_terms[2 * e])];
        o_et[2 * i + 1] = sc.t_map[static_cast<int>(edge_terms[2 * e + 1])];
    }

    PyObject* res = Py_BuildValue(
        "(iNNNNNNNNNNNNNNN(iiiiii))",
        sc.f_map[flow_index],
        ba_xf, ba_xp, ba_xe, ba_xt, ba_xd,
        ba_po, ba_ps, ba_pep, ba_pee, ba_ped, ba_pef,
        ba_df, ba_de, ba_et, kept_list,
        nF, nP, nE, nT, nD, nM
    );
    return res;
}

// ===========================================================================
// 模块 2：内置 FP64 FOU-PAT 解析与求积（严格对齐 pat.py + candidates.py）
// ===========================================================================
struct GL5Consts {
    double nodes[5];
    double weights[5];
};

const GL5Consts& get_gl5() noexcept {
    static const GL5Consts kConsts = []() {
        const double inner = std::sqrt(5.0 - 2.0 * std::sqrt(10.0 / 7.0)) / 3.0;
        const double outer = std::sqrt(5.0 + 2.0 * std::sqrt(10.0 / 7.0)) / 3.0;
        const double w_inner = (322.0 + 13.0 * std::sqrt(70.0)) / 900.0;
        const double w_outer = (322.0 - 13.0 * std::sqrt(70.0)) / 900.0;
        const double w_mid = 128.0 / 225.0;
        GL5Consts c{};
        c.nodes[0] = -outer;
        c.nodes[1] = -inner;
        c.nodes[2] = 0.0;
        c.nodes[3] = inner;
        c.nodes[4] = outer;
        c.weights[0] = w_outer;
        c.weights[1] = w_inner;
        c.weights[2] = w_mid;
        c.weights[3] = w_inner;
        c.weights[4] = w_outer;
        return c;
    }();
    return kConsts;
}

struct PatSeg {
    double prob;
    double left;
    double right;
};

struct HopCdf {
    std::vector<PatSeg> segments;
    double point_prob = 0.0;
    double point_rem = 0.0;
    double max_rem = 0.0;
    std::vector<double> breakpoints;

    double cdf(double t) const noexcept {
        if (t < 0.0) return 0.0;
        if (t >= max_rem) return 1.0;
        double acc = 0.0;
        for (const auto& s : segments) {
            if (t >= s.right) {
                acc += s.prob;
            } else if (t > s.left) {
                acc += s.prob * ((t - s.left) / (s.right - s.left));
            }
        }
        if (point_prob > 0.0 && t >= point_rem) {
            acc += point_prob;
        }
        if (acc < 0.0) return 0.0;
        if (acc > 1.0) return 1.0;
        return acc;
    }

    double mean() const noexcept {
        double expected = 0.0;
        for (const auto& s : segments) {
            expected += s.prob * 0.5 * (s.left + s.right);
        }
        return expected + point_prob * point_rem;
    }

    double quantile(double q) const noexcept {
        if (q <= 0.0) return 0.0;
        if (q >= 1.0) return max_rem;
        double acc = 0.0;
        for (const auto& s : segments) {
            if (acc + s.prob >= q) {
                const double frac = (q - acc) / s.prob;
                return s.left + frac * (s.right - s.left);
            }
            acc += s.prob;
        }
        return point_rem;
    }
};

// 对齐 PATDescriptor.conditional_rem_cdf(elapsed)
HopCdf make_conditional_rem_cdf(double p, double t_fail, int max_scans, double elapsed_s) {
    HopCdf out;
    const double elapsed = (elapsed_s > 0.0) ? elapsed_s : 0.0;
    const double max_duration = static_cast<double>(max_scans) * t_fail;
    if (elapsed >= max_duration - 1e-12) {
        out.point_prob = 1.0;
        out.point_rem = 0.0;
        out.max_rem = 0.0;
        out.breakpoints.push_back(0.0);
        return out;
    }
    const double q = 1.0 - p;
    int k0 = static_cast<int>(std::floor(elapsed / t_fail));
    if (k0 > max_scans - 1) k0 = max_scans - 1;
    if (k0 < 0) k0 = 0;
    const double r0 = elapsed - static_cast<double>(k0) * t_fail;

    std::vector<PatSeg> raw;
    raw.reserve(static_cast<size_t>(max_scans));
    const double first_mass = std::pow(q, k0) * p * ((t_fail - r0) / t_fail);
    if (first_mass > 0.0 && (t_fail - r0) > 0.0) {
        raw.push_back(PatSeg{first_mass, 0.0, t_fail - r0});
    }
    for (int k = k0 + 1; k < max_scans; ++k) {
        const double mass = std::pow(q, k) * p;
        if (mass > 0.0) {
            const double left = static_cast<double>(k - k0) * t_fail - r0;
            const double right = left + t_fail;
            raw.push_back(PatSeg{mass, left, right});
        }
    }
    const double fail_mass = std::pow(q, max_scans);
    const double fail_rem = std::max(0.0, max_duration - elapsed);
    double total_mass = fail_mass;
    for (const auto& s : raw) total_mass += s.prob;
    if (total_mass <= 0.0) {
        out.point_prob = 1.0;
        out.point_rem = 0.0;
        out.max_rem = 0.0;
        out.breakpoints.push_back(0.0);
        return out;
    }
    out.segments.reserve(raw.size());
    out.breakpoints.push_back(0.0);
    out.breakpoints.push_back(fail_rem);
    for (const auto& s : raw) {
        out.segments.push_back(PatSeg{s.prob / total_mass, s.left, s.right});
        out.breakpoints.push_back(s.left);
        out.breakpoints.push_back(s.right);
    }
    std::sort(out.breakpoints.begin(), out.breakpoints.end());
    out.breakpoints.erase(std::unique(out.breakpoints.begin(), out.breakpoints.end()), out.breakpoints.end());
    out.point_prob = fail_mass / total_mass;
    out.point_rem = fail_rem;
    out.max_rem = out.breakpoints.back();
    return out;
}

inline double descriptor_nominal_mean_s(double p, double t_fail, int max_scans) noexcept {
    const double q = 1.0 - p;
    const double total_succ = 1.0 - std::pow(q, max_scans);
    if (total_succ <= 0.0) {
        return static_cast<double>(max_scans) * t_fail;
    }
    double weighted = 0.0;
    for (int k = 0; k < max_scans; ++k) {
        weighted += std::pow(q, k) * p * (static_cast<double>(k) + 0.5) * t_fail;
    }
    return weighted / total_succ;
}

inline double descriptor_success_prob(double p, int max_scans) noexcept {
    if (p <= 0.0) return 0.0;
    if (p == 1.0) return 1.0;
    return -std::expm1(static_cast<double>(max_scans) * std::log1p(-p));
}

// 对齐 ConditionalRemCDF.success_before(deadline)
inline std::pair<double, bool> success_before_cdf(const HopCdf& raw, double deadline, HopCdf& out) {
    out.segments.clear();
    out.breakpoints.clear();
    if (deadline <= 0.0) {
        return {0.0, false};
    }
    if (!std::isfinite(deadline) || deadline >= raw.max_rem) {
        double total = 0.0;
        for (const auto& s : raw.segments) total += s.prob;
        if (total == 0.0) {
            return {0.0, false};
        }
        const double inv = 1.0 / total;
        out.segments.reserve(raw.segments.size());
        out.breakpoints.push_back(0.0);
        double max_end = 0.0;
        for (const auto& s : raw.segments) {
            out.segments.push_back(PatSeg{s.prob * inv, s.left, s.right});
            out.breakpoints.push_back(s.left);
            out.breakpoints.push_back(s.right);
            if (s.right > max_end) max_end = s.right;
        }
        std::sort(out.breakpoints.begin(), out.breakpoints.end());
        out.breakpoints.erase(std::unique(out.breakpoints.begin(), out.breakpoints.end()), out.breakpoints.end());
        out.point_prob = 0.0;
        out.point_rem = max_end;
        out.max_rem = max_end;
        return {(total < 1.0) ? total : 1.0, true};
    }

    double total = 0.0;
    double max_end = 0.0;
    for (const auto& s : raw.segments) {
        const double end = (deadline < s.right) ? deadline : s.right;
        if (end > s.left) {
            const double mass = s.prob * (end - s.left) / (s.right - s.left);
            out.segments.push_back(PatSeg{mass, s.left, end});
            total += mass;
            if (end > max_end) max_end = end;
        }
    }
    if (total == 0.0) {
        return {0.0, false};
    }
    const double inv = 1.0 / total;
    out.breakpoints.push_back(0.0);
    for (auto& s : out.segments) {
        s.prob *= inv;
        out.breakpoints.push_back(s.left);
        out.breakpoints.push_back(s.right);
    }
    std::sort(out.breakpoints.begin(), out.breakpoints.end());
    out.breakpoints.erase(std::unique(out.breakpoints.begin(), out.breakpoints.end()), out.breakpoints.end());
    out.point_prob = 0.0;
    out.point_rem = max_end;
    out.max_rem = max_end;
    return {(total < 1.0) ? total : 1.0, true};
}

// 严格对齐 pat_fast.cpp 的联合最大分布求积与分位数计算
std::pair<double, double> compute_joint_max_hops(
    const std::vector<HopCdf>& hops,
    double quantile,
    std::vector<double>& bps,
    std::vector<const HopCdf*>& stoch_hops
) {
    const size_t n = hops.size();
    if (n == 0) return {0.0, 0.0};
    if (n == 1) return {hops[0].mean(), hops[0].quantile(quantile)};

    bool all_det = true;
    double max_det_rem = 0.0;
    double t_max = 0.0;
    for (const auto& h : hops) {
        if (!h.segments.empty()) {
            all_det = false;
        } else {
            if (h.point_rem > max_det_rem) max_det_rem = h.point_rem;
        }
        if (h.max_rem > t_max) t_max = h.max_rem;
    }
    if (all_det) return {max_det_rem, max_det_rem};
    if (t_max <= 0.0) return {0.0, 0.0};

    bps.clear();
    bps.push_back(0.0);
    bps.push_back(t_max);
    for (const auto& h : hops) {
        for (double bp : h.breakpoints) {
            if (bp >= 0.0 && bp <= t_max) bps.push_back(bp);
        }
    }
    std::sort(bps.begin(), bps.end());
    bps.erase(std::unique(bps.begin(), bps.end()), bps.end());

    stoch_hops.clear();
    for (const auto& h : hops) {
        if (!h.segments.empty()) stoch_hops.push_back(&h);
    }

    auto joint_cdf = [&](double t) noexcept -> double {
        if (t < max_det_rem) return 0.0;
        double prod = 1.0;
        for (const HopCdf* h : stoch_hops) prod *= h->cdf(t);
        return prod;
    };

    const GL5Consts& gl = get_gl5();
    auto gl5_tail = [&](double a, double b) noexcept -> double {
        const double half = 0.5 * (b - a);
        const double mid = 0.5 * (a + b);
        double acc = 0.0;
        for (int k = 0; k < 5; ++k) {
            acc += gl.weights[k] * (1.0 - joint_cdf(mid + half * gl.nodes[k]));
        }
        return half * acc;
    };

    const bool bisect_sub = (n > 9);
    double expected_ready = (max_det_rem < t_max) ? max_det_rem : t_max;
    const size_t n_bps = bps.size();
    for (size_t idx = 0; idx + 1 < n_bps; ++idx) {
        double a = bps[idx];
        const double b = bps[idx + 1];
        if (b <= max_det_rem || (b - a) <= 1e-15) continue;
        if (a < max_det_rem) a = max_det_rem;
        if (bisect_sub) {
            const double m = 0.5 * (a + b);
            expected_ready += gl5_tail(a, m) + gl5_tail(m, b);
        } else {
            expected_ready += gl5_tail(a, b);
        }
    }

    if (quantile <= 0.0 || joint_cdf(0.0) >= quantile) {
        return {expected_ready, 0.0};
    }
    if (quantile >= 1.0) {
        return {expected_ready, t_max};
    }
    double q_ready = t_max;
    for (size_t idx = 0; idx + 1 < n_bps; ++idx) {
        const double a = bps[idx];
        const double b = bps[idx + 1];
        if (b < max_det_rem) continue;
        if (joint_cdf(b) >= quantile) {
            if (joint_cdf(a) >= quantile) {
                q_ready = a;
                break;
            }
            double lo = a, hi = b;
            for (int iter = 0; iter < 50; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (joint_cdf(mid) >= quantile) hi = mid;
                else lo = mid;
            }
            q_ready = hi;
            break;
        }
    }
    return {expected_ready, q_ready};
}

// ===========================================================================
// 模块 3：C++17 整数索引化整轮构图引擎（build_round_graph_cpp）
// ===========================================================================
struct BuildScratch {
    std::vector<uint8_t> edge_cdf_ready;
    std::vector<HopCdf> edge_cdfs;
    std::vector<double> edge_setup_s;
    std::vector<double> edge_succ_p;

    std::vector<double> edge_min_rel;
    std::vector<double> edge_max_rel;
    std::vector<uint8_t> edge_has_rel;
    std::vector<double> flow_srv_hold;
    std::vector<double> flow_tar_hold;

    // 复用临时向量
    std::vector<HopCdf> hop_cdfs;
    std::vector<double> bps;
    std::vector<const HopCdf*> stoch_hops;
    std::vector<std::pair<double, double>> failures;

    std::vector<int> seen_node_stamp;
    int node_stamp = 1;
    std::vector<int> seen_term_stamp;
    int term_stamp = 1;
    std::vector<int> old_edge_stamp;
    std::vector<int> srv_edge_stamp;
    std::vector<int> path_edge_stamp;
    int edge_stamp = 1;

    // 流内候选边与持有边归集
    std::vector<int> cand_edge_marker;
    int cand_marker_stamp = 1;
    std::vector<int> flow_cand_edges;
    std::vector<int> flow_held_edges;
    std::vector<int> flow_all_edges;
    std::vector<uint8_t> is_held_edge;
    std::vector<uint8_t> is_srv_edge;
    std::vector<uint8_t> is_tar_edge;
    std::vector<double> edge_regret_s;
    std::vector<uint8_t> edge_is_crit;
    std::vector<uint8_t> edge_has_cand;

    // 临时路径特征与代价（单流通常 <= 16 条候选）
    std::vector<double> p_dist;
    std::vector<double> p_lat;
    std::vector<double> p_act_frac;
    std::vector<double> p_pat_frac;
    std::vector<double> p_off_frac;
    std::vector<double> p_min_rem_cap;
    std::vector<double> p_ready_prob;
    std::vector<double> p_exp_ready;
    std::vector<double> p_p90_ready;
    std::vector<double> p_min_life;
    std::vector<uint8_t> p_all_act;
    std::vector<uint8_t> p_share_srv;
    std::vector<uint8_t> p_share_tar;
    std::vector<uint8_t> p_feas;
    std::vector<double> p_local_cost;
    std::vector<int> feas_list;

    // 主表与活跃表扁平缓存（构建完毕一次写入 bytearray）
    std::vector<int64_t> m_d_flow, m_d_edge;
    std::vector<float> m_d_feat;
    std::vector<uint8_t> m_act_d;
    std::vector<int64_t> a_d_flow, a_d_edge;
    std::vector<float> a_d_feat;

    std::vector<int64_t> m_pe_p, m_pe_e, m_pe_d;
    std::vector<float> m_pe_feat;
    std::vector<uint8_t> m_act_pe;
    std::vector<int64_t> a_pe_p, a_pe_e, a_pe_d;
    std::vector<float> a_pe_feat;

    std::vector<int> edge_to_md;
    std::vector<int> edge_to_ad;
    std::vector<int32_t> master_fd_offsets;

    void reset_stamps(int num_nodes, int num_terms, int num_edges) {
        if (static_cast<int>(seen_node_stamp.size()) < num_nodes) {
            seen_node_stamp.assign(num_nodes, 0);
        }
        if (static_cast<int>(seen_term_stamp.size()) < num_terms) {
            seen_term_stamp.assign(num_terms, 0);
        }
        if (static_cast<int>(old_edge_stamp.size()) < num_edges) {
            old_edge_stamp.assign(num_edges, 0);
            srv_edge_stamp.assign(num_edges, 0);
            path_edge_stamp.assign(num_edges, 0);
            cand_edge_marker.assign(num_edges, 0);
        }
        is_held_edge.assign(num_edges, 0);
        is_srv_edge.assign(num_edges, 0);
        is_tar_edge.assign(num_edges, 0);
        edge_to_md.assign(num_edges, -1);
        edge_to_ad.assign(num_edges, -1);
    }

    int next_node_stamp() {
        if (node_stamp >= 2000000000) {
            std::fill(seen_node_stamp.begin(), seen_node_stamp.end(), 0);
            node_stamp = 1;
        }
        return ++node_stamp;
    }

    int next_term_stamp() {
        if (term_stamp >= 2000000000) {
            std::fill(seen_term_stamp.begin(), seen_term_stamp.end(), 0);
            term_stamp = 1;
        }
        return ++term_stamp;
    }

    int next_edge_stamp() {
        if (edge_stamp >= 2000000000) {
            std::fill(old_edge_stamp.begin(), old_edge_stamp.end(), 0);
            std::fill(srv_edge_stamp.begin(), srv_edge_stamp.end(), 0);
            std::fill(path_edge_stamp.begin(), path_edge_stamp.end(), 0);
            edge_stamp = 1;
        }
        return ++edge_stamp;
    }

    int next_cand_stamp() {
        if (cand_marker_stamp >= 2000000000) {
            std::fill(cand_edge_marker.begin(), cand_edge_marker.end(), 0);
            cand_marker_stamp = 1;
        }
        return ++cand_marker_stamp;
    }
};

struct EdgeArrays {
    const int32_t* ei;
    const int32_t* ej;
    const int32_t* et0;
    const int32_t* et1;
    const int32_t* status;  // 0=OFF, 1=PAT, 2=ACTIVE
    const uint8_t* avail;
    const int32_t* occ;
    const int32_t* act;
    const uint8_t* is_gsl;
    const uint8_t* has_desc;
    const int32_t* max_scans;
    const double* dist;
    const double* omega;
    const double* life;
    const double* rem_pat;
    const double* elapsed;
    const double* pat_dur;
    const double* scan_p;
    const double* scan_fail_s;
};

inline double setup_seconds_edge(const EdgeArrays& ea, int e) noexcept {
    if (ea.status[e] == 2) return 0.0;
    return (ea.status[e] == 1) ? ea.rem_pat[e] : ea.pat_dur[e];
}

inline const HopCdf& get_edge_cond_cdf(
    const EdgeArrays& ea,
    int e,
    BuildScratch& sc
) {
    if (!sc.edge_cdf_ready[e]) {
        const double age = (ea.status[e] == 1) ? ea.elapsed[e] : 0.0;
        sc.edge_cdfs[e] = make_conditional_rem_cdf(
            ea.scan_p[e], ea.scan_fail_s[e], ea.max_scans[e], age
        );
        sc.edge_cdf_ready[e] = 1;
    }
    return sc.edge_cdfs[e];
}

struct ReadinessResult {
    double ready_prob;
    double expected_ready_s;
    double p90_ready_s;
    double min_lifetime_s;
};

ReadinessResult compute_path_readiness_edge_ids(
    const EdgeArrays& ea,
    const int32_t* p_edges,
    int plen,
    double horizon,
    bool use_lookahead,
    BuildScratch& sc
) {
    if (plen == 0) {
        return {1.0, 0.0, 0.0, use_lookahead ? horizon : 0.0};
    }
    double min_life = std::numeric_limits<double>::infinity();
    for (int i = 0; i < plen; ++i) {
        int e = p_edges[i];
        if (!ea.avail[e]) {
            return {0.0, horizon, horizon, 0.0};
        }
        if (use_lookahead && ea.life[e] < min_life) {
            min_life = ea.life[e];
        }
    }
    const double min_life_ret = use_lookahead ? min_life : 0.0;
    const double window = use_lookahead ? std::max(0.0, std::min(horizon, min_life)) : horizon;
    if (use_lookahead && window <= 0.0) {
        return {0.0, 0.0, 0.0, min_life_ret};
    }

    sc.hop_cdfs.clear();
    double ready_prob = 1.0;
    HopCdf clipped;
    for (int i = 0; i < plen; ++i) {
        int e = p_edges[i];
        if (ea.status[e] == 2) continue;
        if (ea.has_desc[e]) {
            const HopCdf& raw = get_edge_cond_cdf(ea, e, sc);
            const double dl = use_lookahead ? window : std::numeric_limits<double>::infinity();
            const auto sb = success_before_cdf(raw, dl, clipped);
            if (!sb.second) {
                return {0.0, window, window, min_life_ret};
            }
            ready_prob *= sb.first;
            sc.hop_cdfs.push_back(std::move(clipped));
        } else {
            double rem = setup_seconds_edge(ea, e);
            if (rem < 0.0) rem = 0.0;
            const bool ok = (!use_lookahead) || (rem < window);
            if (!ok) {
                return {0.0, window, window, min_life_ret};
            }
            HopCdf det;
            det.point_prob = 1.0;
            det.point_rem = rem;
            det.max_rem = rem;
            sc.hop_cdfs.push_back(std::move(det));
        }
    }
    if (sc.hop_cdfs.empty()) {
        return {ready_prob, 0.0, 0.0, min_life_ret};
    }
    const auto jq = compute_joint_max_hops(sc.hop_cdfs, 0.9, sc.bps, sc.stoch_hops);
    return {ready_prob, jq.first, jq.second, min_life_ret};
}

double compute_expected_reservation_edge_ids(
    const EdgeArrays& ea,
    const int32_t* p_edges,
    int plen,
    double tx_s,
    double horizon,
    bool use_lookahead,
    BuildScratch& sc
) {
    if (plen == 0) return 0.0;
    double end = horizon;
    if (use_lookahead) {
        for (int i = 0; i < plen; ++i) {
            double lf = ea.life[p_edges[i]];
            if (lf < end) end = lf;
        }
    }
    if (end < 0.0) end = 0.0;

    sc.failures.clear();
    sc.hop_cdfs.clear();
    double success_prob = 1.0;
    const double deadline = end - ((tx_s > 0.0) ? tx_s : 0.0);
    HopCdf clipped;
    for (int i = 0; i < plen; ++i) {
        int e = p_edges[i];
        if (ea.status[e] == 2) continue;
        if (!ea.has_desc[e]) {
            double rem = setup_seconds_edge(ea, e);
            if (rem < 0.0) rem = 0.0;
            if (rem >= deadline) success_prob = 0.0;
            HopCdf det;
            det.point_prob = 1.0;
            det.point_rem = rem;
            det.max_rem = rem;
            sc.hop_cdfs.push_back(std::move(det));
            continue;
        }
        const HopCdf& raw = get_edge_cond_cdf(ea, e, sc);
        if (raw.point_prob != 0.0 && raw.point_rem < end) {
            sc.failures.push_back({raw.point_rem, raw.point_prob});
        }
        const auto sb = success_before_cdf(raw, deadline, clipped);
        success_prob *= sb.first;
        if (sb.second) {
            sc.hop_cdfs.push_back(std::move(clipped));
        }
    }
    std::sort(sc.failures.begin(), sc.failures.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    double last = 0.0;
    double area = 0.0;
    double survival = 1.0;
    for (const auto& fp : sc.failures) {
        area += (fp.first - last) * survival;
        survival *= (1.0 - fp.second);
        last = fp.first;
    }
    area += (end - last) * survival;
    if (deadline > 0.0 && success_prob != 0.0) {
        const auto jq = compute_joint_max_hops(sc.hop_cdfs, 0.9, sc.bps, sc.stoch_hops);
        area -= success_prob * (deadline - jq.first);
    }
    if (area < 0.0) return 0.0;
    if (area > end) return end;
    return area;
}

inline bool paths_equal_i32(const int32_t* a, int la, const int32_t* b, int lb) noexcept {
    if (la != lb) return false;
    for (int i = 0; i < la; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

// 严格对齐 _is_snapshot_route_feasible（仅使用整数编号）
bool is_route_feasible_int(
    const EdgeArrays& ea,
    const int32_t* term_owner_edge,
    const uint8_t* is_ground,
    int f_src,
    int f_dst,
    const int32_t* srv_edges, int srv_len,
    const int32_t* tar_edges, int tar_len,
    const int32_t* path_edges, int plen,
    bool is_mbb,
    int channel_slots,
    BuildScratch& sc
) {
    if (plen <= 0) return false;
    int node = f_src;
    const int nst = sc.next_node_stamp();
    sc.seen_node_stamp[node] = nst;
    for (int i = 0; i < plen; ++i) {
        int e = path_edges[i];
        if (!ea.avail[e]) return false;
        if (node == ea.ei[e]) node = ea.ej[e];
        else if (node == ea.ej[e]) node = ea.ei[e];
        else return false;
        if (sc.seen_node_stamp[node] == nst) return false;
        if (is_ground[node] && node != f_dst) return false;
        sc.seen_node_stamp[node] = nst;
    }
    if (node != f_dst) return false;

    if ((tar_len > 0 && paths_equal_i32(path_edges, plen, tar_edges, tar_len)) ||
        (tar_len == 0 && srv_len > 0 && paths_equal_i32(path_edges, plen, srv_edges, srv_len))) {
        return true;
    }

    const int est = sc.next_edge_stamp();
    for (int i = 0; i < srv_len; ++i) {
        int e = srv_edges[i];
        sc.old_edge_stamp[e] = est;
        if (is_mbb) sc.srv_edge_stamp[e] = est;
    }
    for (int i = 0; i < tar_len; ++i) {
        sc.old_edge_stamp[tar_edges[i]] = est;
    }
    for (int i = 0; i < plen; ++i) {
        sc.path_edge_stamp[path_edges[i]] = est;
    }
    const bool has_old = (srv_len > 0 || tar_len > 0);
    const bool has_removable = ((!is_mbb) && has_old) || (tar_len > 0);

    const int tst = sc.next_term_stamp();
    for (int i = 0; i < plen; ++i) {
        int e = path_edges[i];
        if (sc.old_edge_stamp[e] == est) continue;
        if (channel_slots >= 0 && ea.occ[e] >= channel_slots) return false;
        int t0 = ea.et0[e];
        int t1 = ea.et1[e];
        if (sc.seen_term_stamp[t0] == tst || sc.seen_term_stamp[t1] == tst) return false;
        sc.seen_term_stamp[t0] = tst;
        sc.seen_term_stamp[t1] = tst;

        int owner0 = term_owner_edge[t0];
        if (owner0 >= 0 && owner0 != e) {
            if (!has_removable ||
                sc.old_edge_stamp[owner0] != est ||
                sc.srv_edge_stamp[owner0] == est ||
                sc.path_edge_stamp[owner0] == est ||
                ea.occ[owner0] > 1) {
                return false;
            }
        }
        int owner1 = term_owner_edge[t1];
        if (owner1 >= 0 && owner1 != e) {
            if (!has_removable ||
                sc.old_edge_stamp[owner1] != est ||
                sc.srv_edge_stamp[owner1] == est ||
                sc.path_edge_stamp[owner1] == est ||
                ea.occ[owner1] > 1) {
                return false;
            }
        }
    }
    return true;
}

// 严格对齐 _path_unblock_wait_s（结构无效返回 -1.0，否则返回 >= 0.0）
double path_unblock_wait_int(
    const EdgeArrays& ea,
    const int32_t* term_owner_edge,
    const uint8_t* is_ground,
    int f_src,
    int f_dst,
    const int32_t* srv_edges, int srv_len,
    const int32_t* tar_edges, int tar_len,
    const int32_t* path_edges, int plen,
    bool is_mbb,
    int channel_slots,
    BuildScratch& sc
) {
    if (plen <= 0) return -1.0;
    int node = f_src;
    const int nst = sc.next_node_stamp();
    sc.seen_node_stamp[node] = nst;
    for (int i = 0; i < plen; ++i) {
        int e = path_edges[i];
        if (!ea.avail[e]) return -1.0;
        if (node == ea.ei[e]) node = ea.ej[e];
        else if (node == ea.ej[e]) node = ea.ei[e];
        else return -1.0;
        if (sc.seen_node_stamp[node] == nst) return -1.0;
        if (is_ground[node] && node != f_dst) return -1.0;
        sc.seen_node_stamp[node] = nst;
    }
    if (node != f_dst) return -1.0;

    if ((tar_len > 0 && paths_equal_i32(path_edges, plen, tar_edges, tar_len)) ||
        (tar_len == 0 && srv_len > 0 && paths_equal_i32(path_edges, plen, srv_edges, srv_len))) {
        return 0.0;
    }

    const int est = sc.next_edge_stamp();
    for (int i = 0; i < srv_len; ++i) {
        int e = srv_edges[i];
        sc.old_edge_stamp[e] = est;
        if (is_mbb) sc.srv_edge_stamp[e] = est;
    }
    for (int i = 0; i < tar_len; ++i) {
        sc.old_edge_stamp[tar_edges[i]] = est;
    }
    for (int i = 0; i < plen; ++i) {
        sc.path_edge_stamp[path_edges[i]] = est;
    }
    const bool has_old = (srv_len > 0 || tar_len > 0);
    const bool has_removable = ((!is_mbb) && has_old) || (tar_len > 0);

    const int tst = sc.next_term_stamp();
    double max_wait_s = 0.0;
    for (int i = 0; i < plen; ++i) {
        int e = path_edges[i];
        if (sc.old_edge_stamp[e] == est) continue;
        int t0 = ea.et0[e];
        int t1 = ea.et1[e];
        if (sc.seen_term_stamp[t0] == tst || sc.seen_term_stamp[t1] == tst) return -1.0;
        sc.seen_term_stamp[t0] = tst;
        sc.seen_term_stamp[t1] = tst;

        if (channel_slots >= 0 && ea.occ[e] >= channel_slots) {
            double w = sc.edge_has_rel[e] ? sc.edge_min_rel[e] : 0.0;
            if (w > max_wait_s) max_wait_s = w;
        }
        int owners[2] = {term_owner_edge[t0], term_owner_edge[t1]};
        for (int s = 0; s < 2; ++s) {
            int owner = owners[s];
            if (owner >= 0 && owner != e) {
                if (!has_removable ||
                    sc.old_edge_stamp[owner] != est ||
                    sc.srv_edge_stamp[owner] == est ||
                    sc.path_edge_stamp[owner] == est ||
                    ea.occ[owner] > 1) {
                    double w = sc.edge_has_rel[owner] ? sc.edge_max_rel[owner] : 0.0;
                    if (w > max_wait_s) max_wait_s = w;
                }
            }
        }
    }
    return max_wait_s;
}

PyObject* py_build_round_graph(PyObject* /*self*/, PyObject* args) {
    // 标量配置
    double sim_time = 0.0, raw_horizon = 1.0, delta_t = 1.0, light_speed = 3e8, relay_proc_s = 0.0;
    int channel_slots = 4, is_mbb_i = 0, use_la_i = 1, is_cache_init_i = 0, has_gnd_i = 0;

    // 边数组对象
    PyObject *ei_o = nullptr, *ej_o = nullptr, *et0_o = nullptr, *et1_o = nullptr;
    PyObject *st_o = nullptr, *av_o = nullptr, *occ_o = nullptr, *act_o = nullptr;
    PyObject *gsl_o = nullptr, *hdesc_o = nullptr, *msc_o = nullptr;
    PyObject *dist_o = nullptr, *omg_o = nullptr, *life_o = nullptr;
    PyObject *rem_pat_o = nullptr, *elap_o = nullptr, *pdur_o = nullptr;
    PyObject *scp_o = nullptr, *scfs_o = nullptr;

    // 终端与地面站数组
    PyObject *t_node_o = nullptr, *t_slot_o = nullptr, *t_occ_o = nullptr, *t_owner_o = nullptr;
    PyObject *is_gnd_node_o = nullptr;

    // 流与 CSR 路径数组
    PyObject *f_src_o = nullptr, *f_dst_o = nullptr, *f_ever_o = nullptr, *f_acted_o = nullptr;
    PyObject *f_rem_o = nullptr, *f_tot_o = nullptr, *f_rate_o = nullptr, *f_arr_o = nullptr;
    PyObject *f_sr_o = nullptr, *f_dr_o = nullptr;
    PyObject *srv_off_o = nullptr, *srv_e_o = nullptr, *tar_off_o = nullptr, *tar_e_o = nullptr;
    PyObject *fp_off_o = nullptr, *pe_off_o = nullptr, *pe_ids_o = nullptr;

    if (!PyArg_ParseTuple(
            args,
            "dddddipppp"
            "OOOOOOOOOOOOOOOOOOO"
            "OOOOO"
            "OOOOOOOOOOOOOOOOO",
            &sim_time, &raw_horizon, &delta_t, &light_speed, &relay_proc_s,
            &channel_slots, &is_mbb_i, &use_la_i, &is_cache_init_i, &has_gnd_i,
            &ei_o, &ej_o, &et0_o, &et1_o, &st_o, &av_o, &occ_o, &act_o,
            &gsl_o, &hdesc_o, &msc_o, &dist_o, &omg_o, &life_o,
            &rem_pat_o, &elap_o, &pdur_o, &scp_o, &scfs_o,
            &t_node_o, &t_slot_o, &t_occ_o, &t_owner_o, &is_gnd_node_o,
            &f_src_o, &f_dst_o, &f_ever_o, &f_acted_o,
            &f_rem_o, &f_tot_o, &f_rate_o, &f_arr_o, &f_sr_o, &f_dr_o,
            &srv_off_o, &srv_e_o, &tar_off_o, &tar_e_o,
            &fp_off_o, &pe_off_o, &pe_ids_o)) {
        return nullptr;
    }

    ReadBuf b_ei, b_ej, b_et0, b_et1, b_st, b_av, b_occ, b_act, b_gsl, b_hdesc, b_msc;
    ReadBuf b_dist, b_omg, b_life, b_rpat, b_elap, b_pdur, b_scp, b_scfs;
    ReadBuf b_tn, b_ts, b_tocc, b_town, b_gnd;
    ReadBuf b_fsrc, b_fdst, b_fever, b_facted, b_frem, b_ftot, b_frate, b_farr, b_fsr, b_fdr;
    ReadBuf b_soff, b_se, b_toff, b_te, b_fpoff, b_peoff, b_peids;

    if (!b_ei.acquire(ei_o, 4) || !b_ej.acquire(ej_o, 4) || !b_et0.acquire(et0_o, 4) || !b_et1.acquire(et1_o, 4) ||
        !b_st.acquire(st_o, 4) || !b_av.acquire(av_o, 1) || !b_occ.acquire(occ_o, 4) || !b_act.acquire(act_o, 4) ||
        !b_gsl.acquire(gsl_o, 1) || !b_hdesc.acquire(hdesc_o, 1) || !b_msc.acquire(msc_o, 4) ||
        !b_dist.acquire(dist_o, 8) || !b_omg.acquire(omg_o, 8) || !b_life.acquire(life_o, 8) ||
        !b_rpat.acquire(rem_pat_o, 8) || !b_elap.acquire(elap_o, 8) || !b_pdur.acquire(pdur_o, 8) ||
        !b_scp.acquire(scp_o, 8) || !b_scfs.acquire(scfs_o, 8) ||
        !b_tn.acquire(t_node_o, 4) || !b_ts.acquire(t_slot_o, 4) || !b_tocc.acquire(t_occ_o, 1) ||
        !b_town.acquire(t_owner_o, 4) || !b_gnd.acquire(is_gnd_node_o, 1) ||
        !b_fsrc.acquire(f_src_o, 4) || !b_fdst.acquire(f_dst_o, 4) ||
        !b_fever.acquire(f_ever_o, 1) || !b_facted.acquire(f_acted_o, 1) ||
        !b_frem.acquire(f_rem_o, 8) || !b_ftot.acquire(f_tot_o, 8) ||
        !b_frate.acquire(f_rate_o, 8) || !b_farr.acquire(f_arr_o, 8) ||
        !b_fsr.acquire(f_sr_o, 8) || !b_fdr.acquire(f_dr_o, 8) ||
        !b_soff.acquire(srv_off_o, 4) || !b_se.acquire(srv_e_o, 4) ||
        !b_toff.acquire(tar_off_o, 4) || !b_te.acquire(tar_e_o, 4) ||
        !b_fpoff.acquire(fp_off_o, 4) || !b_peoff.acquire(pe_off_o, 4) || !b_peids.acquire(pe_ids_o, 4)) {
        return nullptr;
    }

    const int E = static_cast<int>(b_ei.n_i32());
    const int T = static_cast<int>(b_tn.n_i32());
    const int F = static_cast<int>(b_fsrc.n_i32());
    const int P = (F > 0) ? b_fpoff.i32()[F] : 0;
    const int num_nodes = static_cast<int>(b_gnd.n_u8());

    const double horizon = (raw_horizon > 1e-6) ? raw_horizon : 1e-6;
    const int slot_denom_i = (channel_slots >= 0) ? ((channel_slots > 1) ? channel_slots : 1) : 4;
    const double slot_denom = static_cast<double>(slot_denom_i);
    const int free_cap_base = (channel_slots >= 0) ? channel_slots : 4;
    const bool is_mbb = (is_mbb_i != 0);
    const bool use_la = (use_la_i != 0);
    const bool is_cache_init = (is_cache_init_i != 0);
    const bool has_gnd_nodes = (has_gnd_i != 0);

    EdgeArrays ea{
        b_ei.i32(), b_ej.i32(), b_et0.i32(), b_et1.i32(),
        b_st.i32(), b_av.u8(), b_occ.i32(), b_act.i32(),
        b_gsl.u8(), b_hdesc.u8(), b_msc.i32(),
        b_dist.f64(), b_omg.f64(), b_life.f64(),
        b_rpat.f64(), b_elap.f64(), b_pdur.f64(),
        b_scp.f64(), b_scfs.f64()
    };

    const int32_t* t_node = b_tn.i32();
    const int32_t* t_slot = b_ts.i32();
    const uint8_t* t_occ = b_tocc.u8();
    const int32_t* t_owner = b_town.i32();
    const uint8_t* is_ground = b_gnd.u8();

    const int32_t* f_src = b_fsrc.i32();
    const int32_t* f_dst = b_fdst.i32();
    const uint8_t* f_ever = b_fever.u8();
    const uint8_t* f_acted = b_facted.u8();
    const double* f_rem = b_frem.f64();
    const double* f_tot = b_ftot.f64();
    const double* f_rate = b_frate.f64();
    const double* f_arr = b_farr.f64();
    const double* f_sr = b_fsr.f64();
    const double* f_dr = b_fdr.f64();

    const int32_t* srv_off = b_soff.i32();
    const int32_t* srv_e = b_se.i32();
    const int32_t* tar_off = b_toff.i32();
    const int32_t* tar_e = b_te.i32();
    const int32_t* fp_off = b_fpoff.i32();
    const int32_t* pe_off = b_peoff.i32();
    const int32_t* pe_ids = b_peids.i32();

    thread_local BuildScratch sc;
    sc.edge_cdf_ready.assign(E, 0);
    if (static_cast<int>(sc.edge_cdfs.size()) < E) {
        sc.edge_cdfs.resize(E);
    }
    sc.edge_min_rel.assign(E, std::numeric_limits<double>::infinity());
    sc.edge_max_rel.assign(E, 0.0);
    sc.edge_has_rel.assign(E, 0);
    sc.flow_srv_hold.resize(F);
    sc.flow_tar_hold.resize(F);
    sc.reset_stamps(num_nodes, T, E);

    // 1) 汇总每条流的 (srv_hold_s, tar_hold_s) 与每条物理边的 min/max 释放时间
    for (int f = 0; f < F; ++f) {
        const double rate = (f_rate[f] > 1e-6) ? f_rate[f] : 1e-6;
        double rem_tx_s = f_rem[f] / rate;
        if (rem_tx_s < 0.0) rem_tx_s = 0.0;

        const int sb = srv_off[f], se = srv_off[f + 1], slen = se - sb;
        const int tb = tar_off[f], te = tar_off[f + 1], tlen = te - tb;

        double tar_hold = 0.0;
        if (tlen > 0) {
            tar_hold = compute_expected_reservation_edge_ids(
                ea, tar_e + tb, tlen, rem_tx_s, horizon, use_la, sc
            );
        }

        double srv_hold = 0.0;
        if (slen > 0) {
            double srv_window = (rem_tx_s < horizon) ? rem_tx_s : horizon;
            if (use_la) {
                double srv_life = std::numeric_limits<double>::infinity();
                for (int i = sb; i < se; ++i) {
                    double lf = ea.life[srv_e[i]];
                    if (lf < srv_life) srv_life = lf;
                }
                if (srv_life < srv_window) srv_window = srv_life;
            }
            if (srv_window < 0.0) srv_window = 0.0;
            if (tlen > 0 && is_mbb) {
                const ReadinessResult tr = compute_path_readiness_edge_ids(
                    ea, tar_e + tb, tlen, horizon, use_la, sc
                );
                const double exp_ready = tr.expected_ready_s;
                const double min_w_r = (srv_window < exp_ready) ? srv_window : exp_ready;
                if (use_la) {
                    const double p_ok = tr.ready_prob;
                    srv_hold = p_ok * min_w_r + (1.0 - p_ok) * srv_window;
                } else {
                    srv_hold = min_w_r;
                }
            } else {
                srv_hold = srv_window;
            }
        }
        sc.flow_srv_hold[f] = srv_hold;
        sc.flow_tar_hold[f] = tar_hold;

        if (slen > 0 || tlen > 0) {
            for (int i = sb; i < se; ++i) sc.is_srv_edge[srv_e[i]] = 1;
            for (int i = tb; i < te; ++i) sc.is_tar_edge[tar_e[i]] = 1;
            for (int i = sb; i < se; ++i) {
                int e = srv_e[i];
                if (!sc.is_held_edge[e]) {
                    sc.is_held_edge[e] = 1;
                    const double h_fe = sc.is_tar_edge[e] ? std::max(srv_hold, tar_hold) : srv_hold;
                    if (!sc.edge_has_rel[e] || h_fe < sc.edge_min_rel[e]) sc.edge_min_rel[e] = h_fe;
                    if (!sc.edge_has_rel[e] || h_fe > sc.edge_max_rel[e]) sc.edge_max_rel[e] = h_fe;
                    sc.edge_has_rel[e] = 1;
                }
            }
            for (int i = tb; i < te; ++i) {
                int e = tar_e[i];
                if (!sc.is_held_edge[e]) {
                    sc.is_held_edge[e] = 1;
                    const double h_fe = sc.is_srv_edge[e] ? std::max(srv_hold, tar_hold) : tar_hold;
                    if (!sc.edge_has_rel[e] || h_fe < sc.edge_min_rel[e]) sc.edge_min_rel[e] = h_fe;
                    if (!sc.edge_has_rel[e] || h_fe > sc.edge_max_rel[e]) sc.edge_max_rel[e] = h_fe;
                    sc.edge_has_rel[e] = 1;
                }
            }
            for (int i = sb; i < se; ++i) {
                int e = srv_e[i];
                sc.is_srv_edge[e] = 0;
                sc.is_held_edge[e] = 0;
            }
            for (int i = tb; i < te; ++i) {
                int e = tar_e[i];
                sc.is_tar_edge[e] = 0;
                sc.is_held_edge[e] = 0;
            }
        }
    }

    // 2) 直接生成 terminal_features (T, 7), edge_features (E, 18), edge_terminal_idx (E, 2),
    //    flow_features (F, 20), path_features (P, 18), path_feasible_flags (P,)
    float *o_term = nullptr, *o_edge = nullptr, *o_flow = nullptr, *o_path = nullptr;
    int64_t *o_et = nullptr, *o_pof = nullptr, *o_pas = nullptr;
    uint8_t *o_pfeas = nullptr;
    double *o_fholds = nullptr;

    PyObject* ba_term = alloc_bytearray(static_cast<Py_ssize_t>(T) * kTermDim, &o_term);
    PyObject* ba_edge = alloc_bytearray(static_cast<Py_ssize_t>(E) * kEdgeDim, &o_edge);
    PyObject* ba_et = alloc_bytearray(static_cast<Py_ssize_t>(E) * 2, &o_et);
    PyObject* ba_flow = alloc_bytearray(static_cast<Py_ssize_t>(F) * kFlowDim, &o_flow);
    PyObject* ba_path = alloc_bytearray(static_cast<Py_ssize_t>(P) * kPathDim, &o_path);
    PyObject* ba_pof = alloc_bytearray(P, &o_pof);
    PyObject* ba_pas = alloc_bytearray(P, &o_pas);
    PyObject* ba_pfeas = alloc_bytearray(P, &o_pfeas);
    PyObject* ba_fholds = alloc_bytearray(static_cast<Py_ssize_t>(F) * 2, &o_fholds);

    if (!ba_term || !ba_edge || !ba_et || !ba_flow || !ba_path ||
        !ba_pof || !ba_pas || !ba_pfeas || !ba_fholds) {
        Py_XDECREF(ba_term); Py_XDECREF(ba_edge); Py_XDECREF(ba_et);
        Py_XDECREF(ba_flow); Py_XDECREF(ba_path); Py_XDECREF(ba_pof);
        Py_XDECREF(ba_pas); Py_XDECREF(ba_pfeas); Py_XDECREF(ba_fholds);
        return nullptr;
    }

    constexpr double kTwoPi = 6.283185307179586476925286766559;
    for (int t = 0; t < T; ++t) {
        float* row = o_term + static_cast<size_t>(t) * kTermDim;
        const int own_e = t_owner[t];
        double clr_log = 0.0;
        double ratio = 0.0;
        if (own_e >= 0) {
            if (sc.edge_has_rel[own_e]) clr_log = std::log1p(sc.edge_max_rel[own_e]);
            double r = static_cast<double>(ea.occ[own_e]) / slot_denom;
            ratio = (r < 1.0) ? r : 1.0;
        }
        const int n = t_node[t];
        const int sl = t_slot[t];
        const bool is_n_gnd = (is_ground[n] != 0);
        row[0] = t_occ[t] ? 1.0f : 0.0f;
        row[1] = is_n_gnd ? 1.0f : 0.0f;
        row[2] = (has_gnd_nodes && !is_n_gnd && sl == 4) ? 1.0f : 0.0f;
        row[3] = static_cast<float>(std::sin(kTwoPi * (static_cast<double>(sl) / 8.0)));
        row[4] = static_cast<float>(std::cos(kTwoPi * (static_cast<double>(sl) / 8.0)));
        row[5] = static_cast<float>(clr_log);
        row[6] = static_cast<float>(ratio);
    }

    for (int e = 0; e < E; ++e) {
        o_et[2 * e] = static_cast<int64_t>(ea.et0[e]);
        o_et[2 * e + 1] = static_cast<int64_t>(ea.et1[e]);

        float* row = o_edge + static_cast<size_t>(e) * kEdgeDim;
        const int st = ea.status[e];
        const int used = ea.occ[e];
        const int srv = ea.act[e];
        const double elapsed = (st == 1) ? ea.elapsed[e] : 0.0;
        const double omega = (ea.omega[e] > 0.0) ? ea.omega[e] : 0.0;
        const double life = use_la ? ea.life[e] : 0.0;

        double exp_setup_s = 0.0;
        double total_succ = 1.0;
        if (st == 1) {
            if (ea.has_desc[e]) {
                const HopCdf& raw = get_edge_cond_cdf(ea, e, sc);
                HopCdf succ;
                const auto sb = success_before_cdf(raw, std::numeric_limits<double>::infinity(), succ);
                total_succ = sb.first;
                exp_setup_s = sb.second ? succ.mean() : 0.0;
            } else {
                exp_setup_s = (ea.rem_pat[e] > 0.0) ? ea.rem_pat[e] : 0.0;
                total_succ = 1.0;
            }
        } else if (st == 0) {
            if (ea.has_desc[e]) {
                exp_setup_s = descriptor_nominal_mean_s(ea.scan_p[e], ea.scan_fail_s[e], ea.max_scans[e]);
                if (exp_setup_s < 0.0) exp_setup_s = 0.0;
                total_succ = descriptor_success_prob(ea.scan_p[e], ea.max_scans[e]);
            } else {
                exp_setup_s = (ea.pat_dur[e] > 0.0) ? ea.pat_dur[e] : 0.0;
                total_succ = 1.0;
            }
        } else {
            total_succ = 1.0;
        }

        double all_clr_log = 0.0;
        double next_rel_log = 0.0;
        if (sc.edge_has_rel[e]) {
            all_clr_log = std::log1p(sc.edge_max_rel[e]);
            const bool is_full = (channel_slots >= 0) && (used >= channel_slots);
            if (is_full) next_rel_log = std::log1p(sc.edge_min_rel[e]);
        }

        const double rem_pat_norm = std::min(ea.rem_pat[e] / horizon, 10.0);
        const int free_slots = std::max(0, free_cap_base - used);
        const double life_norm = std::min(life / horizon, 1.0);

        row[0] = (st == 0) ? 1.0f : 0.0f;
        row[1] = (st == 1) ? 1.0f : 0.0f;
        row[2] = (st == 2) ? 1.0f : 0.0f;
        row[3] = static_cast<float>(std::log1p(elapsed));
        row[4] = static_cast<float>(rem_pat_norm);
        row[5] = ea.has_desc[e] ? static_cast<float>(ea.scan_p[e]) : 1.0f;
        row[6] = static_cast<float>(ea.dist[e] / 1e7);
        row[7] = static_cast<float>(std::log1p(omega * 1000.0));
        row[8] = static_cast<float>(static_cast<double>(srv) / slot_denom);
        row[9] = static_cast<float>(static_cast<double>(used) / slot_denom);
        row[10] = static_cast<float>(static_cast<double>(free_slots) / slot_denom);
        row[11] = static_cast<float>(life_norm);
        row[12] = ea.avail[e] ? 1.0f : 0.0f;
        row[13] = ea.is_gsl[e] ? 1.0f : 0.0f;
        row[14] = static_cast<float>(std::log1p(exp_setup_s));
        row[15] = static_cast<float>(total_succ);
        row[16] = static_cast<float>(next_rel_log);
        row[17] = static_cast<float>(all_clr_log);
    }

    // 3) 逐流构建 path / flow / demand / pe 特征与索引
    sc.m_d_flow.clear(); sc.m_d_edge.clear(); sc.m_d_feat.clear(); sc.m_act_d.clear();
    sc.a_d_flow.clear(); sc.a_d_edge.clear(); sc.a_d_feat.clear();
    sc.m_pe_p.clear(); sc.m_pe_e.clear(); sc.m_pe_d.clear(); sc.m_pe_feat.clear(); sc.m_act_pe.clear();
    sc.a_pe_p.clear(); sc.a_pe_e.clear(); sc.a_pe_d.clear(); sc.a_pe_feat.clear();
    sc.master_fd_offsets.clear();
    sc.master_fd_offsets.reserve(F + 1);
    sc.master_fd_offsets.push_back(0);

    sc.edge_regret_s.assign(E, 0.0);
    sc.edge_is_crit.assign(E, 0);
    sc.edge_has_cand.assign(E, 0);

    for (int f = 0; f < F; ++f) {
        const double sh = sc.flow_srv_hold[f];
        const double th = sc.flow_tar_hold[f];
        o_fholds[2 * f] = sh;
        o_fholds[2 * f + 1] = th;

        const int sb = srv_off[f], se = srv_off[f + 1], slen = se - sb;
        const int tb = tar_off[f], te = tar_off[f + 1], tlen = te - tb;
        const int p_beg = fp_off[f], p_end = fp_off[f + 1], n_p = p_end - p_beg;

        const double rate = (f_rate[f] > 1e-6) ? f_rate[f] : 1e-6;
        double rem_tx_s = f_rem[f] / rate;
        if (rem_tx_s < 0.0) rem_tx_s = 0.0;
        const double stranded_s = std::min(horizon, std::max(delta_t, rem_tx_s));

        for (int i = sb; i < se; ++i) sc.is_srv_edge[srv_e[i]] = 1;
        for (int i = tb; i < te; ++i) sc.is_tar_edge[tar_e[i]] = 1;

        sc.p_dist.resize(n_p); sc.p_lat.resize(n_p);
        sc.p_act_frac.resize(n_p); sc.p_pat_frac.resize(n_p); sc.p_off_frac.resize(n_p);
        sc.p_min_rem_cap.resize(n_p);
        sc.p_ready_prob.resize(n_p); sc.p_exp_ready.resize(n_p);
        sc.p_p90_ready.resize(n_p); sc.p_min_life.resize(n_p);
        sc.p_all_act.resize(n_p); sc.p_share_srv.resize(n_p); sc.p_share_tar.resize(n_p);
        sc.p_feas.resize(n_p); sc.p_local_cost.resize(n_p);
        sc.feas_list.clear();

        double min_feas_cost = 0.0;
        double min_feas_ready_log = 0.0;

        for (int k = 0; k < n_p; ++k) {
            const int gp = p_beg + k;
            const int eb = pe_off[gp], ee = pe_off[gp + 1], hops = ee - eb;
            const int denom_i = (hops > 1) ? hops : 1;
            const double denom = static_cast<double>(denom_i);
            const int32_t* p_edges = pe_ids + eb;

            double dist_sum = 0.0;
            int cnt_act = 0, cnt_pat = 0, cnt_off = 0;
            double min_rem_cap = std::numeric_limits<double>::infinity();
            bool all_act = true, share_s = false, share_t = false;
            for (int h = 0; h < hops; ++h) {
                int e = p_edges[h];
                dist_sum += ea.dist[e];
                int st = ea.status[e];
                if (st == 2) ++cnt_act;
                else {
                    all_act = false;
                    if (st == 1) ++cnt_pat;
                    else ++cnt_off;
                }
                double cap = static_cast<double>(std::max(0, free_cap_base - ea.occ[e])) / slot_denom;
                if (cap < min_rem_cap) min_rem_cap = cap;
                if (sc.is_srv_edge[e]) share_s = true;
                if (sc.is_tar_edge[e]) share_t = true;
            }
            const double lat_s = dist_sum / light_speed + static_cast<double>(hops) * relay_proc_s;
            const ReadinessResult rr = compute_path_readiness_edge_ids(
                ea, p_edges, hops, horizon, use_la, sc
            );
            const bool is_f = is_route_feasible_int(
                ea, t_owner, is_ground, f_src[f], f_dst[f],
                srv_e + sb, slen, tar_e + tb, tlen, p_edges, hops,
                is_mbb, channel_slots, sc
            );
            const double risk_pen = use_la ? (-std::log(std::max(rr.ready_prob, 1e-3))) : 0.0;
            const double lcost = rr.expected_ready_s + lat_s + risk_pen;

            sc.p_dist[k] = dist_sum;
            sc.p_lat[k] = lat_s;
            sc.p_act_frac[k] = static_cast<double>(cnt_act) / denom;
            sc.p_pat_frac[k] = static_cast<double>(cnt_pat) / denom;
            sc.p_off_frac[k] = static_cast<double>(cnt_off) / denom;
            sc.p_min_rem_cap[k] = (hops > 0) ? min_rem_cap : 0.0;
            sc.p_ready_prob[k] = rr.ready_prob;
            sc.p_exp_ready[k] = rr.expected_ready_s;
            sc.p_p90_ready[k] = rr.p90_ready_s;
            sc.p_min_life[k] = std::min(rr.min_lifetime_s / horizon, 1.0);
            sc.p_all_act[k] = all_act ? 1 : 0;
            sc.p_share_srv[k] = share_s ? 1 : 0;
            sc.p_share_tar[k] = share_t ? 1 : 0;
            sc.p_feas[k] = is_f ? 1 : 0;
            sc.p_local_cost[k] = lcost;
            if (is_f) {
                if (sc.feas_list.empty() || lcost < min_feas_cost) {
                    min_feas_cost = lcost;
                }
                if (sc.feas_list.empty() || std::log1p(rr.expected_ready_s) < min_feas_ready_log) {
                    // 先记录最小 ready；下面精确取 min(expected_ready_s) 再 log1p
                }
                sc.feas_list.push_back(k);
            }
        }

        const int n_feas = static_cast<int>(sc.feas_list.size());
        if (n_feas > 0) {
            double min_r = sc.p_exp_ready[sc.feas_list[0]];
            for (int idx : sc.feas_list) {
                if (sc.p_exp_ready[idx] < min_r) min_r = sc.p_exp_ready[idx];
            }
            min_feas_ready_log = std::log1p(min_r);
        }

        // 写 path_features (P, 18), path_owner_flow, path_action_slot, path_feasible
        const bool can_cancel = (tlen > 0);
        const int route_slot_base = can_cancel ? 2 : 1;
        for (int k = 0; k < n_p; ++k) {
            const int gp = p_beg + k;
            const int hops = pe_off[gp + 1] - pe_off[gp];
            const bool is_f = (sc.p_feas[k] != 0);
            o_pof[gp] = static_cast<int64_t>(f);
            o_pas[gp] = static_cast<int64_t>(route_slot_base + k);
            o_pfeas[gp] = is_f ? 1 : 0;

            double delta_log = 0.0, regret_log = 0.0, sole = 0.0;
            if (is_f) {
                const double c_k = sc.p_local_cost[k];
                delta_log = std::log1p(std::max(0.0, c_k - min_feas_cost));
                if (n_feas == 1) {
                    regret_log = std::log1p(stranded_s);
                    sole = 1.0;
                } else {
                    double other_best = std::numeric_limits<double>::infinity();
                    for (int j : sc.feas_list) {
                        if (j != k && sc.p_local_cost[j] < other_best) other_best = sc.p_local_cost[j];
                    }
                    regret_log = std::log1p(std::max(0.0, other_best - c_k));
                }
            }
            float* prow = o_path + static_cast<size_t>(gp) * kPathDim;
            prow[0] = static_cast<float>(static_cast<double>(hops) / 10.0);
            prow[1] = static_cast<float>(sc.p_dist[k] / 1e7);
            prow[2] = static_cast<float>(sc.p_lat[k]);
            prow[3] = static_cast<float>(sc.p_act_frac[k]);
            prow[4] = static_cast<float>(sc.p_pat_frac[k]);
            prow[5] = static_cast<float>(sc.p_off_frac[k]);
            prow[6] = static_cast<float>(sc.p_min_rem_cap[k]);
            prow[7] = static_cast<float>(sc.p_ready_prob[k]);
            prow[8] = static_cast<float>(std::log1p(sc.p_exp_ready[k]));
            prow[9] = static_cast<float>(std::log1p(sc.p_p90_ready[k]));
            prow[10] = static_cast<float>(sc.p_min_life[k]);
            prow[11] = sc.p_all_act[k] ? 1.0f : 0.0f;
            prow[12] = sc.p_share_srv[k] ? 1.0f : 0.0f;
            prow[13] = sc.p_share_tar[k] ? 1.0f : 0.0f;
            prow[14] = is_f ? 1.0f : 0.0f;
            prow[15] = static_cast<float>(delta_log);
            prow[16] = static_cast<float>(regret_log);
            prow[17] = static_cast<float>(sole);
        }

        // 受阻路径解锁等待统计
        double min_wait = std::numeric_limits<double>::infinity();
        double min_wait_total = std::numeric_limits<double>::infinity();
        bool any_wait = false;
        for (int k = 0; k < n_p; ++k) {
            if (sc.p_feas[k]) continue;
            const int gp = p_beg + k;
            const int eb = pe_off[gp], hops = pe_off[gp + 1] - eb;
            const double w = path_unblock_wait_int(
                ea, t_owner, is_ground, f_src[f], f_dst[f],
                srv_e + sb, slen, tar_e + tb, tlen, pe_ids + eb, hops,
                is_mbb, channel_slots, sc
            );
            if (w >= 0.0) {
                any_wait = true;
                if (w < min_wait) min_wait = w;
                const double tot = w + sc.p_local_cost[k];
                if (tot < min_wait_total) min_wait_total = tot;
            }
        }
        const double min_blocked_wait_log = any_wait ? std::log1p(min_wait) : 0.0;
        const double wait_adv_log = (any_wait && n_feas > 0)
            ? std::log1p(std::max(0.0, min_feas_cost - min_wait_total))
            : 0.0;

        // flow_features (20)
        double srv_life_norm = 0.0;
        if (slen > 0 && use_la) {
            double ml = std::numeric_limits<double>::infinity();
            for (int i = sb; i < se; ++i) {
                double lf = ea.life[srv_e[i]];
                if (lf < ml) ml = lf;
            }
            srv_life_norm = std::min(ml / horizon, 1.0);
        }
        double tar_life_norm = 0.0, tar_rp = 0.0, tar_er_log = 0.0, tar_pr_log = 0.0;
        if (tlen > 0) {
            const ReadinessResult tr = compute_path_readiness_edge_ids(
                ea, tar_e + tb, tlen, horizon, use_la, sc
            );
            tar_life_norm = std::min(tr.min_lifetime_s / horizon, 1.0);
            tar_rp = tr.ready_prob;
            tar_er_log = std::log1p(tr.expected_ready_s);
            tar_pr_log = std::log1p(tr.p90_ready_s);
        }
        float* frow = o_flow + static_cast<size_t>(f) * kFlowDim;
        frow[0] = static_cast<float>(f_rem[f] / f_tot[f]);
        frow[1] = static_cast<float>(std::log1p(f_rate[f]) / 20.0);
        frow[2] = static_cast<float>(std::log1p(std::max(f_rem[f] / f_rate[f], 0.0)));
        frow[3] = static_cast<float>(std::log1p(std::max(sim_time - f_arr[f], 0.0)));
        frow[4] = (slen == 0 && !f_ever[f]) ? 1.0f : 0.0f;
        frow[5] = (slen > 0) ? 1.0f : 0.0f;
        frow[6] = (slen == 0 && f_ever[f]) ? 1.0f : 0.0f;
        frow[7] = (tlen > 0) ? 1.0f : 0.0f;
        frow[8] = static_cast<float>(f_sr[f]);
        frow[9] = static_cast<float>(f_dr[f]);
        frow[10] = static_cast<float>(srv_life_norm);
        frow[11] = static_cast<float>(tar_life_norm);
        frow[12] = static_cast<float>(tar_rp);
        frow[13] = static_cast<float>(tar_er_log);
        frow[14] = static_cast<float>(tar_pr_log);
        frow[15] = static_cast<float>(static_cast<double>(n_feas) / 8.0);
        frow[16] = static_cast<float>(min_feas_ready_log);
        frow[17] = static_cast<float>(std::log1p(std::max(sh, th)));
        frow[18] = static_cast<float>(min_blocked_wait_log);
        frow[19] = static_cast<float>(wait_adv_log);

        // 收集候选边集合与流内避边绕行后悔 cand_edge_regrets
        sc.flow_cand_edges.clear();
        const int cst = sc.next_cand_stamp();
        for (int k = 0; k < n_p; ++k) {
            const int gp = p_beg + k;
            const int eb = pe_off[gp], ee = pe_off[gp + 1];
            for (int h = eb; h < ee; ++h) {
                int e = pe_ids[h];
                if (sc.cand_edge_marker[e] != cst) {
                    sc.cand_edge_marker[e] = cst;
                    sc.flow_cand_edges.push_back(e);
                }
            }
        }
        if (n_feas > 0) {
            // 复用 edge_regret_s 存储每个可行边上的 with/without 最优成本
            // 注意：cand 数量很小时（每流 <= 8 路径）用 stamp 判断比构造 Python set 快得多
            for (int idx : sc.feas_list) {
                const int gp = p_beg + idx;
                const int eb = pe_off[gp], ee = pe_off[gp + 1];
                for (int h = eb; h < ee; ++h) {
                    int e = pe_ids[h];
                    if (!sc.edge_has_cand[e]) {
                        sc.edge_has_cand[e] = 1;
                    }
                }
            }
            for (int e : sc.flow_cand_edges) {
                if (!sc.edge_has_cand[e]) continue;
                double best_with = std::numeric_limits<double>::infinity();
                double best_without = std::numeric_limits<double>::infinity();
                bool any_without = false;
                for (int idx : sc.feas_list) {
                    const int gp = p_beg + idx;
                    const int eb = pe_off[gp], ee = pe_off[gp + 1];
                    bool in_p = false;
                    for (int h = eb; h < ee; ++h) {
                        if (pe_ids[h] == e) { in_p = true; break; }
                    }
                    const double c = sc.p_local_cost[idx];
                    if (in_p) {
                        if (c < best_with) best_with = c;
                    } else {
                        any_without = true;
                        if (c < best_without) best_without = c;
                    }
                }
                if (any_without) {
                    sc.edge_regret_s[e] = std::max(0.0, best_without - best_with);
                    sc.edge_is_crit[e] = 0;
                } else {
                    sc.edge_regret_s[e] = stranded_s;
                    sc.edge_is_crit[e] = 1;
                }
            }
        }

        // 按升序 e_idx 归并 held_edges | flow_cand_edges，精确对齐 sorted(held_edges | cand_edges_all)
        sc.flow_all_edges.clear();
        for (int e : sc.flow_cand_edges) {
            sc.flow_all_edges.push_back(e);
            sc.is_held_edge[e] = 1;
        }
        for (int i = sb; i < se; ++i) {
            int e = srv_e[i];
            if (!sc.is_held_edge[e]) {
                sc.is_held_edge[e] = 1;
                sc.flow_all_edges.push_back(e);
            }
        }
        for (int i = tb; i < te; ++i) {
            int e = tar_e[i];
            if (!sc.is_held_edge[e]) {
                sc.is_held_edge[e] = 1;
                sc.flow_all_edges.push_back(e);
            }
        }
        for (int e : sc.flow_all_edges) sc.is_held_edge[e] = 0;
        std::sort(sc.flow_all_edges.begin(), sc.flow_all_edges.end());

        for (int e : sc.flow_all_edges) {
            const bool is_s = (sc.is_srv_edge[e] != 0);
            const bool is_t = (sc.is_tar_edge[e] != 0);
            const bool has_c = (sc.edge_has_cand[e] != 0);
            const bool is_act_d = is_s || is_t || has_c;
            const double hold_s = std::max(is_s ? sh : 0.0, is_t ? th : 0.0);
            const float f0 = is_s ? 1.0f : 0.0f;
            const float f1 = is_t ? 1.0f : 0.0f;
            const float f2 = has_c ? 1.0f : 0.0f;
            const float f3 = static_cast<float>(std::log1p(hold_s));
            const float f4 = has_c ? static_cast<float>(std::log1p(sc.edge_regret_s[e])) : 0.0f;
            const float f5 = (has_c && sc.edge_is_crit[e]) ? 1.0f : 0.0f;

            if (is_cache_init) {
                const int md_idx = static_cast<int>(sc.m_d_flow.size());
                sc.m_d_flow.push_back(f);
                sc.m_d_edge.push_back(e);
                sc.m_d_feat.push_back(f0); sc.m_d_feat.push_back(f1);
                sc.m_d_feat.push_back(f2); sc.m_d_feat.push_back(f3);
                sc.m_d_feat.push_back(f4); sc.m_d_feat.push_back(f5);
                sc.m_act_d.push_back(is_act_d ? 1 : 0);
                sc.edge_to_md[e] = md_idx;
            }
            if (is_act_d) {
                const int ad_idx = static_cast<int>(sc.a_d_flow.size());
                sc.a_d_flow.push_back(f);
                sc.a_d_edge.push_back(e);
                sc.a_d_feat.push_back(f0); sc.a_d_feat.push_back(f1);
                sc.a_d_feat.push_back(f2); sc.a_d_feat.push_back(f3);
                sc.a_d_feat.push_back(f4); sc.a_d_feat.push_back(f5);
                sc.edge_to_ad[e] = ad_idx;
            }
        }
        sc.master_fd_offsets.push_back(static_cast<int32_t>(sc.m_d_flow.size()));

        // pe_path_idx / pe_edge_idx / pe_demand_idx / pe_features（主表与活跃表）
        for (int k = 0; k < n_p; ++k) {
            const int gp = p_beg + k;
            const int eb = pe_off[gp], ee = pe_off[gp + 1], hops = ee - eb;
            const double denom = static_cast<double>(hops > 1 ? hops : 1);
            const bool is_f = (sc.p_feas[k] != 0);
            for (int hop_pos = 0; hop_pos < hops; ++hop_pos) {
                const int e = pe_ids[eb + hop_pos];
                const float pf0 = static_cast<float>(static_cast<double>(hop_pos) / denom);
                const float pf1 = static_cast<float>(static_cast<double>(hop_pos + 1) / denom);
                const float pf2 = static_cast<float>(1.0 / denom);
                const float pf3 = (hop_pos == 0 || hop_pos == hops - 1) ? 1.0f : 0.0f;
                if (is_cache_init) {
                    sc.m_pe_p.push_back(gp);
                    sc.m_pe_e.push_back(e);
                    sc.m_pe_d.push_back(sc.edge_to_md[e]);
                    sc.m_pe_feat.push_back(pf0); sc.m_pe_feat.push_back(pf1);
                    sc.m_pe_feat.push_back(pf2); sc.m_pe_feat.push_back(pf3);
                    sc.m_act_pe.push_back(is_f ? 1 : 0);
                }
                if (is_f) {
                    sc.a_pe_p.push_back(gp);
                    sc.a_pe_e.push_back(e);
                    sc.a_pe_d.push_back(sc.edge_to_ad[e]);
                    sc.a_pe_feat.push_back(pf0); sc.a_pe_feat.push_back(pf1);
                    sc.a_pe_feat.push_back(pf2); sc.a_pe_feat.push_back(pf3);
                }
            }
        }

        // 清零流内标记，供下一条流干净复用
        for (int i = sb; i < se; ++i) sc.is_srv_edge[srv_e[i]] = 0;
        for (int i = tb; i < te; ++i) sc.is_tar_edge[tar_e[i]] = 0;
        for (int e : sc.flow_all_edges) {
            sc.edge_has_cand[e] = 0;
            sc.edge_regret_s[e] = 0.0;
            sc.edge_is_crit[e] = 0;
            sc.edge_to_md[e] = -1;
            sc.edge_to_ad[e] = -1;
        }
    }

    // 4) 打包全部输出 bytearray
    auto make_copy_ba = [](const auto& vec, PyObject** out_obj) -> bool {
        using Elem = typename std::decay<decltype(vec)>::type::value_type;
        Elem* ptr = nullptr;
        *out_obj = alloc_bytearray(static_cast<Py_ssize_t>(vec.size()), &ptr);
        if (!*out_obj) return false;
        if (!vec.empty()) std::memcpy(ptr, vec.data(), vec.size() * sizeof(Elem));
        return true;
    };

    PyObject *ba_adf = nullptr, *ba_ade = nullptr, *ba_adfeat = nullptr;
    PyObject *ba_apep = nullptr, *ba_apee = nullptr, *ba_aped = nullptr, *ba_apef = nullptr;
    PyObject *ba_mdf = nullptr, *ba_mde = nullptr, *ba_mdfeat = nullptr, *ba_mactd = nullptr;
    PyObject *ba_mpep = nullptr, *ba_mpee = nullptr, *ba_mped = nullptr, *ba_mpef = nullptr, *ba_mactpe = nullptr;
    PyObject *ba_mfdoff = nullptr;

    bool ok =
        make_copy_ba(sc.a_d_flow, &ba_adf) && make_copy_ba(sc.a_d_edge, &ba_ade) && make_copy_ba(sc.a_d_feat, &ba_adfeat) &&
        make_copy_ba(sc.a_pe_p, &ba_apep) && make_copy_ba(sc.a_pe_e, &ba_apee) && make_copy_ba(sc.a_pe_d, &ba_aped) && make_copy_ba(sc.a_pe_feat, &ba_apef);
    if (ok && is_cache_init) {
        ok =
            make_copy_ba(sc.m_d_flow, &ba_mdf) && make_copy_ba(sc.m_d_edge, &ba_mde) &&
            make_copy_ba(sc.m_d_feat, &ba_mdfeat) && make_copy_ba(sc.m_act_d, &ba_mactd) &&
            make_copy_ba(sc.m_pe_p, &ba_mpep) && make_copy_ba(sc.m_pe_e, &ba_mpee) &&
            make_copy_ba(sc.m_pe_d, &ba_mped) && make_copy_ba(sc.m_pe_feat, &ba_mpef) &&
            make_copy_ba(sc.m_act_pe, &ba_mactpe) && make_copy_ba(sc.master_fd_offsets, &ba_mfdoff);
    }

    if (!ok) {
        Py_DECREF(ba_term); Py_DECREF(ba_edge); Py_DECREF(ba_et);
        Py_DECREF(ba_flow); Py_DECREF(ba_path); Py_DECREF(ba_pof);
        Py_DECREF(ba_pas); Py_DECREF(ba_pfeas); Py_DECREF(ba_fholds);
        Py_XDECREF(ba_adf); Py_XDECREF(ba_ade); Py_XDECREF(ba_adfeat);
        Py_XDECREF(ba_apep); Py_XDECREF(ba_apee); Py_XDECREF(ba_aped); Py_XDECREF(ba_apef);
        Py_XDECREF(ba_mdf); Py_XDECREF(ba_mde); Py_XDECREF(ba_mdfeat); Py_XDECREF(ba_mactd);
        Py_XDECREF(ba_mpep); Py_XDECREF(ba_mpee); Py_XDECREF(ba_mped); Py_XDECREF(ba_mpef);
        Py_XDECREF(ba_mactpe); Py_XDECREF(ba_mfdoff);
        return nullptr;
    }

    const int nAD = static_cast<int>(sc.a_d_flow.size());
    const int nAPE = static_cast<int>(sc.a_pe_p.size());
    const int nMD = static_cast<int>(sc.m_d_flow.size());
    const int nMPE = static_cast<int>(sc.m_pe_p.size());

    if (!is_cache_init) {
        Py_INCREF(Py_None);
        return Py_BuildValue(
            "(NNNNNNNNNNNNNNNNO(iiiiii))",
            ba_term, ba_edge, ba_et, ba_flow, ba_path, ba_pof, ba_pas, ba_pfeas, ba_fholds,
            ba_adf, ba_ade, ba_adfeat, ba_apep, ba_apee, ba_aped, ba_apef,
            Py_None,
            nAD, nAPE, 0, 0, P, T
        );
    }
    PyObject* master_tup = Py_BuildValue(
        "(NNNNNNNNNN)",
        ba_mdf, ba_mde, ba_mdfeat, ba_mactd,
        ba_mpep, ba_mpee, ba_mped, ba_mpef, ba_mactpe, ba_mfdoff
    );
    if (!master_tup) {
        Py_DECREF(ba_term); Py_DECREF(ba_edge); Py_DECREF(ba_et);
        Py_DECREF(ba_flow); Py_DECREF(ba_path); Py_DECREF(ba_pof);
        Py_DECREF(ba_pas); Py_DECREF(ba_pfeas); Py_DECREF(ba_fholds);
        Py_DECREF(ba_adf); Py_DECREF(ba_ade); Py_DECREF(ba_adfeat);
        Py_DECREF(ba_apep); Py_DECREF(ba_apee); Py_DECREF(ba_aped); Py_DECREF(ba_apef);
        return nullptr;
    }
    return Py_BuildValue(
        "(NNNNNNNNNNNNNNNNN(iiiiii))",
        ba_term, ba_edge, ba_et, ba_flow, ba_path, ba_pof, ba_pas, ba_pfeas, ba_fholds,
        ba_adf, ba_ade, ba_adfeat, ba_apep, ba_apee, ba_aped, ba_apef,
        master_tup,
        nAD, nAPE, nMD, nMPE, P, T
    );
}

PyMethodDef kMethods[] = {
    {"slice_local_substep_cpp", py_slice_local_substep, METH_VARARGS,
     "C++17 一步完成局部依赖子图筛选与特征/索引张量拷贝"},
    {"build_round_graph_cpp", py_build_round_graph, METH_VARARGS,
     "C++17 整数索引化整轮异构图构图与特征计算"},
    {nullptr, nullptr, 0, nullptr},
};

struct PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "graph_fast",
    "C++17 异构图局部切片与整轮构图加速扩展",
    -1,
    kMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit_graph_fast(void) {
    return PyModule_Create(&kModuleDef);
}

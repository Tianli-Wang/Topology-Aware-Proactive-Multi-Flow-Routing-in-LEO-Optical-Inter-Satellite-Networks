// C++17 FOU-PAT 路径条件就绪概率与联合最大时长积分/分位数引擎（FP64 严格等价）
//
// 对应 Python 模块 `pat.py:joint_max_mean_and_quantile` 与 `candidates.py:path_readiness_features`，
// 通过 C++ 连续寄存器循环消除每步上百万次 `joint_cdf` / `_memo_cdf` / `ConditionalRemCDF.__hash__`
// Python 函数调用与小对象分配开销。

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {

// 5 点高斯–勒让德求积节点与权重（与 pat.py 保持完全一致的双精度解析表达式）
struct GL5Constants {
    double nodes[5];
    double weights[5];
};

const GL5Constants& gl5_constants() noexcept {
    static const GL5Constants kConsts = []() {
        const double inner = std::sqrt(5.0 - 2.0 * std::sqrt(10.0 / 7.0)) / 3.0;
        const double outer = std::sqrt(5.0 + 2.0 * std::sqrt(10.0 / 7.0)) / 3.0;
        const double w_inner = (322.0 + 13.0 * std::sqrt(70.0)) / 900.0;
        const double w_outer = (322.0 - 13.0 * std::sqrt(70.0)) / 900.0;
        const double w_mid = 128.0 / 225.0;
        GL5Constants c{};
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

struct Segment {
    double prob;
    double left;
    double right;
};

struct HopCDF {
    std::vector<Segment> segments;
    double point_prob = 0.0;
    double point_rem = 0.0;
    double max_rem = 0.0;

    double cdf(double t) const noexcept {
        if (t < 0.0) {
            return 0.0;
        }
        if (t >= max_rem) {
            return 1.0;
        }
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

// 解析 Python tuple/list 形式的分段数组 [(prob, left, right), ...]
bool parse_segments(PyObject* seg_seq, std::vector<Segment>& out) {
    PyObject* fast = PySequence_Fast(seg_seq, "segments 必须为序列");
    if (!fast) return false;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    PyObject** items = PySequence_Fast_ITEMS(fast);
    out.resize(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* tup = items[i];
        if (!PyTuple_Check(tup) || PyTuple_GET_SIZE(tup) != 3) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_TypeError, "每个 segment 必须为三元组 (prob, left, right)");
            return false;
        }
        const double p = PyFloat_AsDouble(PyTuple_GET_ITEM(tup, 0));
        const double l = PyFloat_AsDouble(PyTuple_GET_ITEM(tup, 1));
        const double r = PyFloat_AsDouble(PyTuple_GET_ITEM(tup, 2));
        if ((p == -1.0 || l == -1.0 || r == -1.0) && PyErr_Occurred()) {
            Py_DECREF(fast);
            return false;
        }
        out[static_cast<size_t>(i)] = Segment{p, l, r};
    }
    Py_DECREF(fast);
    return true;
}

// 核心 FP64 联合最大分布期望与分位数求积（严格对齐 pat.py:joint_max_mean_and_quantile）
std::pair<double, double> compute_joint_max(
    const std::vector<HopCDF>& hops,
    const std::vector<double>& extra_bps,
    double quantile
) {
    const size_t n = hops.size();
    if (n == 0) {
        return {0.0, 0.0};
    }
    if (n == 1) {
        return {hops[0].mean(), hops[0].quantile(quantile)};
    }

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
    if (all_det) {
        return {max_det_rem, max_det_rem};
    }
    if (t_max <= 0.0) {
        return {0.0, 0.0};
    }

    // 收集并排序去重所有非负断点
    thread_local std::vector<double> bps;
    bps.clear();
    bps.push_back(0.0);
    bps.push_back(t_max);
    for (const double bp : extra_bps) {
        if (bp >= 0.0 && bp <= t_max) {
            bps.push_back(bp);
        }
    }
    for (const auto& h : hops) {
        if (h.point_rem >= 0.0 && h.point_rem <= t_max) {
            bps.push_back(h.point_rem);
        }
        for (const auto& s : h.segments) {
            if (s.left >= 0.0 && s.left <= t_max) bps.push_back(s.left);
            if (s.right >= 0.0 && s.right <= t_max) bps.push_back(s.right);
        }
    }
    std::sort(bps.begin(), bps.end());
    bps.erase(std::unique(bps.begin(), bps.end()), bps.end());

    // 抽取随机跳指针列表（与 pat.py `evaluators = [cdf for cdf in cdfs if cdf.segments]` 一致）
    thread_local std::vector<const HopCDF*> stoch_hops;
    stoch_hops.clear();
    for (const auto& h : hops) {
        if (!h.segments.empty()) {
            stoch_hops.push_back(&h);
        }
    }

    auto joint_cdf = [&](double t) noexcept -> double {
        if (t < max_det_rem) {
            return 0.0;
        }
        double prod = 1.0;
        for (const HopCDF* h : stoch_hops) {
            prod *= h->cdf(t);
        }
        return prod;
    };

    const GL5Constants& gl = gl5_constants();
    auto gl5_tail = [&](double a, double b) noexcept -> double {
        const double half = 0.5 * (b - a);
        const double mid = 0.5 * (a + b);
        double acc = 0.0;
        for (int k = 0; k < 5; ++k) {
            const double t_eval = mid + half * gl.nodes[k];
            acc += gl.weights[k] * (1.0 - joint_cdf(t_eval));
        }
        return half * acc;
    };

    const bool bisect_subinterval = (n > 9);
    double expected_ready = (max_det_rem < t_max) ? max_det_rem : t_max;
    const size_t n_bps = bps.size();
    for (size_t idx = 0; idx + 1 < n_bps; ++idx) {
        double a = bps[idx];
        const double b = bps[idx + 1];
        if (b <= max_det_rem || (b - a) <= 1e-15) {
            continue;
        }
        if (a < max_det_rem) {
            a = max_det_rem;
        }
        if (bisect_subinterval) {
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
        if (b < max_det_rem) {
            continue;
        }
        if (joint_cdf(b) >= quantile) {
            if (joint_cdf(a) >= quantile) {
                q_ready = a;
                break;
            }
            double lo = a;
            double hi = b;
            for (int iter = 0; iter < 50; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (joint_cdf(mid) >= quantile) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            q_ready = hi;
            break;
        }
    }
    return {expected_ready, q_ready};
}

// ---------------------------------------------------------------------------
// Python 导出函数 1：joint_max_mean_and_quantile_cpp(cdfs_specs, quantile)
// specs 每项为 (segments_tuple, point_prob, point_rem, max_rem, breakpoints_tuple)
// ---------------------------------------------------------------------------
PyObject* py_joint_max_mean_and_quantile(PyObject* /*self*/, PyObject* args) {
    PyObject* specs_obj = nullptr;
    double quantile = 0.9;
    if (!PyArg_ParseTuple(args, "Od", &specs_obj, &quantile)) {
        return nullptr;
    }

    PyObject* fast = PySequence_Fast(specs_obj, "cdfs_specs 必须为序列");
    if (!fast) return nullptr;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    PyObject** items = PySequence_Fast_ITEMS(fast);

    std::vector<HopCDF> hops(static_cast<size_t>(n));
    std::vector<double> extra_bps;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* spec = items[i];
        if (!PyTuple_Check(spec) || PyTuple_GET_SIZE(spec) != 5) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_TypeError, "cdf spec 必须为五元组");
            return nullptr;
        }
        HopCDF& h = hops[static_cast<size_t>(i)];
        if (!parse_segments(PyTuple_GET_ITEM(spec, 0), h.segments)) {
            Py_DECREF(fast);
            return nullptr;
        }
        h.point_prob = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 1));
        h.point_rem = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 2));
        h.max_rem = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 3));
        if ((h.point_prob == -1.0 || h.point_rem == -1.0 || h.max_rem == -1.0) && PyErr_Occurred()) {
            Py_DECREF(fast);
            return nullptr;
        }
        PyObject* bp_seq = PySequence_Fast(PyTuple_GET_ITEM(spec, 4), "breakpoints 必须为序列");
        if (!bp_seq) {
            Py_DECREF(fast);
            return nullptr;
        }
        const Py_ssize_t nb = PySequence_Fast_GET_SIZE(bp_seq);
        PyObject** bp_items = PySequence_Fast_ITEMS(bp_seq);
        for (Py_ssize_t j = 0; j < nb; ++j) {
            const double bv = PyFloat_AsDouble(bp_items[j]);
            if (bv == -1.0 && PyErr_Occurred()) {
                Py_DECREF(bp_seq);
                Py_DECREF(fast);
                return nullptr;
            }
            extra_bps.push_back(bv);
        }
        Py_DECREF(bp_seq);
    }
    Py_DECREF(fast);

    const auto res = compute_joint_max(hops, extra_bps, quantile);
    return Py_BuildValue("(dd)", res.first, res.second);
}

// ---------------------------------------------------------------------------
// Python 导出函数 2：path_readiness_from_hops_cpp(hops_specs, window_s, use_lookahead, quantile)
// 每跳 spec 为 (segments_tuple_or_empty, rem_or_point, is_stochastic_bool)
// 在一次 C++ 调用内完成 success_before 裁剪归一化 + 联合最大期望与分位数求积
// ---------------------------------------------------------------------------
PyObject* py_path_readiness_from_hops(PyObject* /*self*/, PyObject* args) {
    PyObject* specs_obj = nullptr;
    double window_s = 0.0;
    int use_lookahead = 1;
    double quantile = 0.9;
    if (!PyArg_ParseTuple(args, "Odpd", &specs_obj, &window_s, &use_lookahead, &quantile)) {
        return nullptr;
    }

    PyObject* fast = PySequence_Fast(specs_obj, "hops_specs 必须为序列");
    if (!fast) return nullptr;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    PyObject** items = PySequence_Fast_ITEMS(fast);

    std::vector<HopCDF> hops;
    hops.reserve(static_cast<size_t>(n));
    std::vector<double> extra_bps;
    double ready_prob = 1.0;
    std::vector<Segment> raw_segs;

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* spec = items[i];
        if (!PyTuple_Check(spec) || PyTuple_GET_SIZE(spec) != 3) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_TypeError, "hop spec 必须为三元组");
            return nullptr;
        }
        const int is_stoch = PyObject_IsTrue(PyTuple_GET_ITEM(spec, 2));
        if (is_stoch < 0) {
            Py_DECREF(fast);
            return nullptr;
        }
        if (is_stoch) {
            if (!parse_segments(PyTuple_GET_ITEM(spec, 0), raw_segs)) {
                Py_DECREF(fast);
                return nullptr;
            }
            HopCDF clipped;
            double total = 0.0;
            double max_end = 0.0;
            for (const auto& s : raw_segs) {
                const double end = (window_s < s.right) ? window_s : s.right;
                if (end > s.left) {
                    const double piece_mass = s.prob * (end - s.left) / (s.right - s.left);
                    clipped.segments.push_back(Segment{piece_mass, s.left, end});
                    total += piece_mass;
                    if (end > max_end) max_end = end;
                }
            }
            if (total == 0.0) {
                Py_DECREF(fast);
                const double fallback = std::isfinite(window_s) ? window_s : 0.0;
                return Py_BuildValue("(ddd)", 0.0, fallback, fallback);
            }
            const double inv_total = 1.0 / total;
            for (auto& s : clipped.segments) {
                s.prob *= inv_total;
            }
            clipped.point_prob = 0.0;
            clipped.point_rem = max_end;
            clipped.max_rem = max_end;
            const double prob_e = (total < 1.0) ? total : 1.0;
            ready_prob *= prob_e;
            hops.push_back(std::move(clipped));
        } else {
            double rem = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 1));
            if (rem == -1.0 && PyErr_Occurred()) {
                Py_DECREF(fast);
                return nullptr;
            }
            if (rem < 0.0) rem = 0.0;
            const bool ok = (!use_lookahead) || (rem < window_s);
            if (!ok) {
                Py_DECREF(fast);
                const double fallback = std::isfinite(window_s) ? window_s : 0.0;
                return Py_BuildValue("(ddd)", 0.0, fallback, fallback);
            }
            HopCDF det;
            det.point_prob = 1.0;
            det.point_rem = rem;
            det.max_rem = rem;
            hops.push_back(std::move(det));
        }
    }
    Py_DECREF(fast);

    const auto res = compute_joint_max(hops, extra_bps, quantile);
    const double out_ready = use_lookahead ? ready_prob : 0.0;
    return Py_BuildValue("(ddd)", out_ready, res.first, res.second);
}

PyMethodDef kMethods[] = {
    {"joint_max_mean_and_quantile_cpp", py_joint_max_mean_and_quantile, METH_VARARGS,
     "基于 C++17 FP64 求积的多跳条件最大就绪时长均值与分位数计算"},
    {"path_readiness_from_hops_cpp", py_path_readiness_from_hops, METH_VARARGS,
     "单次 C++17 调用完成整条候选路径窗口截断、归一化、联合期望与 P90 分位数计算"},
    {nullptr, nullptr, 0, nullptr},
};

struct PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "pat_fast",
    "C++17 FOU-PAT 路径条件就绪概率与联合分布加速扩展",
    -1,
    kMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit_pat_fast(void) {
    return PyModule_Create(&kModuleDef);
}

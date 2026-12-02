#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

namespace {

// 最小堆条目：对应 Python _ranked_routes(..., fast_dominance=True) 的比较与状态字段
struct HeapItem {
    double f_score;
    int32_t blocked;
    double neg_add;
    int64_t ticket;
    double additive;
    double bottleneck;
    int32_t node;
    int32_t incoming_port;
    int32_t label_idx;
    int32_t hop_count;
};

struct HeapGreater {
    bool operator()(const HeapItem& a, const HeapItem& b) const noexcept {
        if (a.f_score != b.f_score) return a.f_score > b.f_score;
        if (a.blocked != b.blocked) return a.blocked > b.blocked;
        if (a.neg_add != b.neg_add) return a.neg_add > b.neg_add;
        return a.ticket > b.ticket;
    }
};

struct DijkstraItem {
    double dist;
    int32_t node;
};

struct DijkstraGreater {
    bool operator()(const DijkstraItem& a, const DijkstraItem& b) const noexcept {
        return a.dist > b.dist;
    }
};

// 反向链式路径节点，避免在 A* 搜索过程中堆分配 std::vector / tuple
struct PathLabel {
    int32_t parent_idx;
    int32_t edge_id;
    int32_t node;
};

struct RankEntry {
    double metric;
    int32_t blocked;
    int64_t ticket;

    bool operator<(const RankEntry& other) const noexcept {
        if (metric != other.metric) return metric < other.metric;
        if (blocked != other.blocked) return blocked < other.blocked;
        return ticket < other.ticket;
    }
};

struct PortRanks {
    int32_t port;
    std::vector<RankEntry> best;
};

static std::vector<RankEntry>& get_or_create_ranks(
    std::vector<std::vector<PortRanks>>& table,
    int32_t node,
    int32_t port
) {
    auto& slots = table[static_cast<size_t>(node)];
    for (auto& slot : slots) {
        if (slot.port == port) return slot.best;
    }
    slots.push_back(PortRanks{port, {}});
    return slots.back().best;
}

static bool rank_still_active(
    const std::vector<std::vector<PortRanks>>& table,
    int32_t node,
    int32_t port,
    double metric,
    int32_t blocked,
    int64_t ticket
) {
    const auto& slots = table[static_cast<size_t>(node)];
    for (const auto& slot : slots) {
        if (slot.port == port) {
            for (const auto& e : slot.best) {
                if (e.metric == metric && e.blocked == blocked && e.ticket == ticket) {
                    return true;
                }
            }
            return false;
        }
    }
    return false;
}

static std::vector<int32_t> solve_single_query(
    int32_t num_nodes,
    const int32_t* indptr,
    const int32_t* neighbors,
    const int32_t* edge_ids,
    const int32_t* u_ports,
    const int32_t* v_ports,
    const double* additives,
    const double* setups,
    const int32_t* conflicts,
    const uint8_t* is_ground,
    int32_t source,
    int32_t destination,
    int32_t limit,
    int32_t max_hops,
    int32_t max_expansions,
    double setup_weight,
    std::vector<double>& lower_buf
) {
    std::vector<int32_t> out_edge_ids;
    if (source == destination || limit <= 0) {
        return out_edge_ids;
    }
    if (source < 0 || source >= num_nodes || destination < 0 || destination >= num_nodes) {
        return out_edge_ids;
    }

    const double kInf = std::numeric_limits<double>::infinity();
    std::fill(lower_buf.begin(), lower_buf.end(), kInf);
    lower_buf[static_cast<size_t>(destination)] = 0.0;

    std::priority_queue<DijkstraItem, std::vector<DijkstraItem>, DijkstraGreater> dijk;
    dijk.push(DijkstraItem{0.0, destination});
    while (!dijk.empty()) {
        const DijkstraItem top = dijk.top();
        dijk.pop();
        if (top.dist != lower_buf[static_cast<size_t>(top.node)]) {
            continue;
        }
        // 地面站不允许作为中继点向外反向传播
        if (is_ground[top.node] && top.node != destination) {
            continue;
        }
        const int32_t begin = indptr[top.node];
        const int32_t end = indptr[top.node + 1];
        for (int32_t idx = begin; idx < end; ++idx) {
            const int32_t nb = neighbors[idx];
            if (is_ground[nb] && nb != source) {
                continue;
            }
            const double trial = top.dist + additives[idx];
            if (trial < lower_buf[static_cast<size_t>(nb)]) {
                lower_buf[static_cast<size_t>(nb)] = trial;
                dijk.push(DijkstraItem{trial, nb});
            }
        }
    }

    if (!std::isfinite(lower_buf[static_cast<size_t>(source)])) {
        return out_edge_ids;
    }

    const size_t label_cap = static_cast<size_t>(std::max<int32_t>(limit, 8));
    std::vector<PathLabel> labels;
    labels.reserve(256);
    labels.push_back(PathLabel{-1, -1, source});

    std::vector<std::vector<PortRanks>> ranks(static_cast<size_t>(num_nodes));
    get_or_create_ranks(ranks, source, -1).push_back(RankEntry{0.0, 0, 0});

    std::priority_queue<HeapItem, std::vector<HeapItem>, HeapGreater> queue;
    int64_t serial = 1;
    queue.push(HeapItem{lower_buf[static_cast<size_t>(source)], 0, 0.0, 0, 0.0, 0.0, source, -1, 0, 0});

    int32_t found_paths = 0;
    int32_t expansions = 0;
    std::vector<int32_t> path_rev;
    path_rev.reserve(32);

    while (!queue.empty()) {
        const HeapItem cur = queue.top();
        queue.pop();

        const double rank_metric = cur.additive + setup_weight * cur.bottleneck;
        if (!rank_still_active(ranks, cur.node, cur.incoming_port, rank_metric, cur.blocked, cur.ticket)) {
            continue;
        }
        if (cur.node == destination) {
            path_rev.clear();
            int32_t lidx = cur.label_idx;
            while (lidx > 0) {
                path_rev.push_back(labels[static_cast<size_t>(lidx)].edge_id);
                lidx = labels[static_cast<size_t>(lidx)].parent_idx;
            }
            out_edge_ids.push_back(static_cast<int32_t>(path_rev.size()));
            for (auto it = path_rev.rbegin(); it != path_rev.rend(); ++it) {
                out_edge_ids.push_back(*it);
            }
            ++found_paths;
            if (found_paths >= limit) {
                break;
            }
            continue;
        }
        if (max_hops >= 0 && cur.hop_count >= max_hops) {
            continue;
        }
        ++expansions;
        if (max_expansions >= 0 && expansions > max_expansions) {
            break;
        }

        const int32_t begin = indptr[cur.node];
        const int32_t end = indptr[cur.node + 1];
        for (int32_t idx = begin; idx < end; ++idx) {
            const int32_t nb = neighbors[idx];
            if (is_ground[nb] && nb != destination) {
                continue;
            }
            if (!std::isfinite(lower_buf[static_cast<size_t>(nb)])) {
                continue;
            }
            // 对于简单路径，当前节点唯一已占用的端口即入边端口 incoming_port
            if (cur.incoming_port >= 0 && u_ports[idx] == cur.incoming_port) {
                continue;
            }
            // 沿父指针链校验 nb 未被访问（等价于 simple path 无环且 neighbor 终端未占用）
            bool visited_nb = false;
            int32_t walk = cur.label_idx;
            while (walk >= 0) {
                if (labels[static_cast<size_t>(walk)].node == nb) {
                    visited_nb = true;
                    break;
                }
                walk = labels[static_cast<size_t>(walk)].parent_idx;
            }
            if (visited_nb) {
                continue;
            }

            const double new_b = std::max(cur.bottleneck, setups[idx]);
            const double new_add = cur.additive + additives[idx];
            const int32_t new_conflicts = cur.blocked + conflicts[idx];
            const int32_t arr_port = v_ports[idx];
            const double cand_metric = new_add + setup_weight * new_b;

            auto& best = get_or_create_ranks(ranks, nb, arr_port);
            if (best.size() == label_cap) {
                const RankEntry& worst = best.back();
                if (cand_metric > worst.metric || (cand_metric == worst.metric && new_conflicts >= worst.blocked)) {
                    continue;
                }
            }

            const int64_t new_ticket = serial++;
            best.push_back(RankEntry{cand_metric, new_conflicts, new_ticket});
            std::sort(best.begin(), best.end());
            if (best.size() > label_cap) {
                best.resize(label_cap);
            }

            const int32_t new_label_idx = static_cast<int32_t>(labels.size());
            labels.push_back(PathLabel{cur.label_idx, edge_ids[idx], nb});
            queue.push(HeapItem{
                new_add + lower_buf[static_cast<size_t>(nb)] + setup_weight * new_b,
                new_conflicts,
                -new_add,
                new_ticket,
                new_add,
                new_b,
                nb,
                arr_port,
                new_label_idx,
                cur.hop_count + 1,
            });
        }
    }
    return out_edge_ids;
}

struct BufferGuard {
    Py_buffer view{};
    bool active{false};
    ~BufferGuard() {
        if (active) {
            PyBuffer_Release(&view);
        }
    }
    bool acquire(PyObject* obj, Py_ssize_t itemsize) {
        if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) != 0) {
            return false;
        }
        active = true;
        if (!PyBuffer_IsContiguous(&view, 'C') || (view.len % itemsize) != 0) {
            PyErr_SetString(PyExc_ValueError, "输入缓冲区必须为 C 连续一维数组");
            return false;
        }
        return true;
    }
};

static PyObject* py_ranked_routes_fast_batch(PyObject* /*self*/, PyObject* args) {
    int32_t num_nodes = 0;
    PyObject* indptr_obj = nullptr;
    PyObject* neighbors_obj = nullptr;
    PyObject* edge_ids_obj = nullptr;
    PyObject* u_ports_obj = nullptr;
    PyObject* v_ports_obj = nullptr;
    PyObject* additives_obj = nullptr;
    PyObject* setups_obj = nullptr;
    PyObject* conflicts_obj = nullptr;
    PyObject* is_ground_obj = nullptr;
    PyObject* queries_obj = nullptr;
    double setup_weight = 1.0;

    if (!PyArg_ParseTuple(
            args,
            "iOOOOOOOOOOd",
            &num_nodes,
            &indptr_obj,
            &neighbors_obj,
            &edge_ids_obj,
            &u_ports_obj,
            &v_ports_obj,
            &additives_obj,
            &setups_obj,
            &conflicts_obj,
            &is_ground_obj,
            &queries_obj,
            &setup_weight
        )) {
        return nullptr;
    }

    BufferGuard b_indptr, b_neighbors, b_edge_ids, b_u_ports, b_v_ports;
    BufferGuard b_additives, b_setups, b_conflicts, b_is_ground;
    if (!b_indptr.acquire(indptr_obj, sizeof(int32_t)) ||
        !b_neighbors.acquire(neighbors_obj, sizeof(int32_t)) ||
        !b_edge_ids.acquire(edge_ids_obj, sizeof(int32_t)) ||
        !b_u_ports.acquire(u_ports_obj, sizeof(int32_t)) ||
        !b_v_ports.acquire(v_ports_obj, sizeof(int32_t)) ||
        !b_additives.acquire(additives_obj, sizeof(double)) ||
        !b_setups.acquire(setups_obj, sizeof(double)) ||
        !b_conflicts.acquire(conflicts_obj, sizeof(int32_t)) ||
        !b_is_ground.acquire(is_ground_obj, sizeof(uint8_t))) {
        return nullptr;
    }

    if (num_nodes <= 0 ||
        b_indptr.view.len != static_cast<Py_ssize_t>(num_nodes + 1) * static_cast<Py_ssize_t>(sizeof(int32_t)) ||
        b_is_ground.view.len != static_cast<Py_ssize_t>(num_nodes)) {
        PyErr_SetString(PyExc_ValueError, "节点数与 CSR indptr / is_ground 长度不匹配");
        return nullptr;
    }

    const Py_ssize_t m_len = b_neighbors.view.len / static_cast<Py_ssize_t>(sizeof(int32_t));
    if (b_edge_ids.view.len / static_cast<Py_ssize_t>(sizeof(int32_t)) != m_len ||
        b_u_ports.view.len / static_cast<Py_ssize_t>(sizeof(int32_t)) != m_len ||
        b_v_ports.view.len / static_cast<Py_ssize_t>(sizeof(int32_t)) != m_len ||
        b_additives.view.len / static_cast<Py_ssize_t>(sizeof(double)) != m_len ||
        b_setups.view.len / static_cast<Py_ssize_t>(sizeof(double)) != m_len ||
        b_conflicts.view.len / static_cast<Py_ssize_t>(sizeof(int32_t)) != m_len) {
        PyErr_SetString(PyExc_ValueError, "CSR 边属性数组长度不一致");
        return nullptr;
    }

    PyObject* queries_seq = PySequence_Fast(queries_obj, "queries 必须是序列");
    if (!queries_seq) {
        return nullptr;
    }
    const Py_ssize_t num_queries = PySequence_Fast_GET_SIZE(queries_seq);
    PyObject** query_items = PySequence_Fast_ITEMS(queries_seq);

    struct QuerySpec {
        int32_t source;
        int32_t destination;
        int32_t limit;
        int32_t max_hops;
        int32_t max_expansions;
    };
    std::vector<QuerySpec> parsed_queries;
    parsed_queries.reserve(static_cast<size_t>(num_queries));
    for (Py_ssize_t qi = 0; qi < num_queries; ++qi) {
        int32_t src = 0, dst = 0, lim = 0, mh = -1, me = -1;
        if (!PyArg_ParseTuple(query_items[qi], "iiiii", &src, &dst, &lim, &mh, &me)) {
            Py_DECREF(queries_seq);
            return nullptr;
        }
        parsed_queries.push_back(QuerySpec{src, dst, lim, mh, me});
    }
    Py_DECREF(queries_seq);

    const auto* indptr = static_cast<const int32_t*>(b_indptr.view.buf);
    const auto* neighbors = static_cast<const int32_t*>(b_neighbors.view.buf);
    const auto* edge_ids = static_cast<const int32_t*>(b_edge_ids.view.buf);
    const auto* u_ports = static_cast<const int32_t*>(b_u_ports.view.buf);
    const auto* v_ports = static_cast<const int32_t*>(b_v_ports.view.buf);
    const auto* additives = static_cast<const double*>(b_additives.view.buf);
    const auto* setups = static_cast<const double*>(b_setups.view.buf);
    const auto* conflicts = static_cast<const int32_t*>(b_conflicts.view.buf);
    const auto* is_ground = static_cast<const uint8_t*>(b_is_ground.view.buf);

    // 释放 GIL 前校验 CSR 行偏移单调性、终点与邻居节点范围，防止错误输入引发越界崩溃
    if (indptr[0] != 0 || indptr[num_nodes] != static_cast<int32_t>(m_len)) {
        PyErr_SetString(
            PyExc_ValueError,
            "CSR indptr 首尾须满足 indptr[0]==0 且 indptr[num_nodes]==len(neighbors)"
        );
        return nullptr;
    }
    for (int32_t i = 0; i < num_nodes; ++i) {
        if (indptr[i] > indptr[i + 1]) {
            PyErr_SetString(PyExc_ValueError, "CSR indptr 必须单调非降");
            return nullptr;
        }
    }
    for (Py_ssize_t p = 0; p < m_len; ++p) {
        if (neighbors[p] < 0 || neighbors[p] >= num_nodes) {
            PyErr_SetString(PyExc_ValueError, "CSR neighbors 节点索引超出 num_nodes 范围");
            return nullptr;
        }
    }
    for (const auto& q : parsed_queries) {
        if (q.source < 0 || q.source >= num_nodes || q.destination < 0 || q.destination >= num_nodes) {
            PyErr_SetString(PyExc_ValueError, "查询起终点索引超出 num_nodes 范围");
            return nullptr;
        }
    }

    std::vector<std::vector<int32_t>> batch_raw;
    batch_raw.resize(static_cast<size_t>(num_queries));
    // 释放 GIL 执行整批反向 Dijkstra 与 A* 路径搜索
    Py_BEGIN_ALLOW_THREADS
    std::vector<double> lower_buf(static_cast<size_t>(num_nodes));
    for (Py_ssize_t qi = 0; qi < num_queries; ++qi) {
        const auto& q = parsed_queries[static_cast<size_t>(qi)];
        batch_raw[static_cast<size_t>(qi)] = solve_single_query(
            num_nodes,
            indptr,
            neighbors,
            edge_ids,
            u_ports,
            v_ports,
            additives,
            setups,
            conflicts,
            is_ground,
            q.source,
            q.destination,
            q.limit,
            q.max_hops,
            q.max_expansions,
            setup_weight,
            lower_buf
        );
    }
    Py_END_ALLOW_THREADS

    PyObject* outer = PyList_New(num_queries);
    if (!outer) {
        return nullptr;
    }
    for (Py_ssize_t qi = 0; qi < num_queries; ++qi) {
        const auto& flat = batch_raw[static_cast<size_t>(qi)];
        PyObject* q_paths = PyList_New(0);
        if (!q_paths) {
            Py_DECREF(outer);
            return nullptr;
        }
        size_t pos = 0;
        while (pos < flat.size()) {
            const int32_t plen = flat[pos++];
            PyObject* tup = PyTuple_New(plen);
            if (!tup) {
                Py_DECREF(q_paths);
                Py_DECREF(outer);
                return nullptr;
            }
            for (int32_t k = 0; k < plen; ++k) {
                PyTuple_SET_ITEM(tup, k, PyLong_FromLong(flat[pos++]));
            }
            if (PyList_Append(q_paths, tup) != 0) {
                Py_DECREF(tup);
                Py_DECREF(q_paths);
                Py_DECREF(outer);
                return nullptr;
            }
            Py_DECREF(tup);
        }
        PyList_SET_ITEM(outer, qi, q_paths);
    }
    return outer;
}

static PyObject* py_ranked_routes_fast_edges(PyObject* /*self*/, PyObject* args) {
    int32_t num_nodes = 0;
    PyObject* u_obj = nullptr;
    PyObject* v_obj = nullptr;
    PyObject* k_obj = nullptr;
    PyObject* m_obj = nullptr;
    PyObject* add_obj = nullptr;
    PyObject* set_obj = nullptr;
    PyObject* conf_obj = nullptr;
    PyObject* is_ground_obj = nullptr;
    PyObject* queries_obj = nullptr;
    double setup_weight = 1.0;

    if (!PyArg_ParseTuple(
            args,
            "iOOOOOOOOOd",
            &num_nodes,
            &u_obj,
            &v_obj,
            &k_obj,
            &m_obj,
            &add_obj,
            &set_obj,
            &conf_obj,
            &is_ground_obj,
            &queries_obj,
            &setup_weight
        )) {
        return nullptr;
    }

    BufferGuard b_u, b_v, b_k, b_m, b_add, b_set, b_conf, b_is_ground;
    if (!b_u.acquire(u_obj, sizeof(int32_t)) ||
        !b_v.acquire(v_obj, sizeof(int32_t)) ||
        !b_k.acquire(k_obj, sizeof(int32_t)) ||
        !b_m.acquire(m_obj, sizeof(int32_t)) ||
        !b_add.acquire(add_obj, sizeof(double)) ||
        !b_set.acquire(set_obj, sizeof(double)) ||
        !b_conf.acquire(conf_obj, sizeof(int32_t)) ||
        !b_is_ground.acquire(is_ground_obj, sizeof(uint8_t))) {
        return nullptr;
    }
    if (num_nodes <= 0 || b_is_ground.view.len != static_cast<Py_ssize_t>(num_nodes)) {
        PyErr_SetString(PyExc_ValueError, "节点数与 is_ground 长度不匹配");
        return nullptr;
    }
    const Py_ssize_t e_len = b_u.view.len / static_cast<Py_ssize_t>(sizeof(int32_t));
    if (b_v.view.len / static_cast<Py_ssize_t>(sizeof(int32_t)) != e_len ||
        b_k.view.len / static_cast<Py_ssize_t>(sizeof(int32_t)) != e_len ||
        b_m.view.len / static_cast<Py_ssize_t>(sizeof(int32_t)) != e_len ||
        b_add.view.len / static_cast<Py_ssize_t>(sizeof(double)) != e_len ||
        b_set.view.len / static_cast<Py_ssize_t>(sizeof(double)) != e_len ||
        b_conf.view.len / static_cast<Py_ssize_t>(sizeof(int32_t)) != e_len) {
        PyErr_SetString(PyExc_ValueError, "无向边属性数组长度不一致");
        return nullptr;
    }

    PyObject* queries_seq = PySequence_Fast(queries_obj, "queries 必须是序列");
    if (!queries_seq) {
        return nullptr;
    }
    const Py_ssize_t num_queries = PySequence_Fast_GET_SIZE(queries_seq);
    PyObject** query_items = PySequence_Fast_ITEMS(queries_seq);
    struct QuerySpec {
        int32_t source;
        int32_t destination;
        int32_t limit;
        int32_t max_hops;
        int32_t max_expansions;
    };
    std::vector<QuerySpec> parsed_queries;
    parsed_queries.reserve(static_cast<size_t>(num_queries));
    for (Py_ssize_t qi = 0; qi < num_queries; ++qi) {
        int32_t src = 0, dst = 0, lim = 0, mh = -1, me = -1;
        if (!PyArg_ParseTuple(query_items[qi], "iiiii", &src, &dst, &lim, &mh, &me)) {
            Py_DECREF(queries_seq);
            return nullptr;
        }
        parsed_queries.push_back(QuerySpec{src, dst, lim, mh, me});
    }
    Py_DECREF(queries_seq);

    const auto* u_arr = static_cast<const int32_t*>(b_u.view.buf);
    const auto* v_arr = static_cast<const int32_t*>(b_v.view.buf);
    const auto* k_arr = static_cast<const int32_t*>(b_k.view.buf);
    const auto* m_arr = static_cast<const int32_t*>(b_m.view.buf);
    const auto* add_arr = static_cast<const double*>(b_add.view.buf);
    const auto* set_arr = static_cast<const double*>(b_set.view.buf);
    const auto* conf_arr = static_cast<const int32_t*>(b_conf.view.buf);
    const auto* is_ground = static_cast<const uint8_t*>(b_is_ground.view.buf);

    // 释放 GIL 前校验每条无向边端点及查询节点范围，避免异常输入越界写入 indptr
    for (Py_ssize_t eid = 0; eid < e_len; ++eid) {
        const int32_t u = u_arr[eid];
        const int32_t v = v_arr[eid];
        if (u < 0 || u >= num_nodes || v < 0 || v >= num_nodes) {
            PyErr_SetString(PyExc_ValueError, "无向边端点索引超出 num_nodes 范围");
            return nullptr;
        }
    }
    for (const auto& q : parsed_queries) {
        if (q.source < 0 || q.source >= num_nodes || q.destination < 0 || q.destination >= num_nodes) {
            PyErr_SetString(PyExc_ValueError, "查询起终点索引超出 num_nodes 范围");
            return nullptr;
        }
    }

    std::vector<std::vector<int32_t>> batch_raw(static_cast<size_t>(num_queries));
    Py_BEGIN_ALLOW_THREADS
    // 在 C++ 内一次性组装无向 CSR，避免 Python 构造大量边表元组与列表
    std::vector<int32_t> indptr(static_cast<size_t>(num_nodes) + 1, 0);
    for (Py_ssize_t eid = 0; eid < e_len; ++eid) {
        ++indptr[static_cast<size_t>(u_arr[eid]) + 1];
        ++indptr[static_cast<size_t>(v_arr[eid]) + 1];
    }
    for (int32_t i = 0; i < num_nodes; ++i) {
        indptr[static_cast<size_t>(i) + 1] += indptr[static_cast<size_t>(i)];
    }
    const size_t total_dir = static_cast<size_t>(indptr[static_cast<size_t>(num_nodes)]);
    std::vector<int32_t> neighbors(total_dir);
    std::vector<int32_t> edge_ids(total_dir);
    std::vector<int32_t> u_ports(total_dir);
    std::vector<int32_t> v_ports(total_dir);
    std::vector<double> additives(total_dir);
    std::vector<double> setups(total_dir);
    std::vector<int32_t> conflicts(total_dir);
    std::vector<int32_t> cursor = indptr;

    for (Py_ssize_t eid = 0; eid < e_len; ++eid) {
        const int32_t u = u_arr[eid];
        const int32_t v = v_arr[eid];
        const int32_t k = k_arr[eid];
        const int32_t m = m_arr[eid];
        const double a = add_arr[eid];
        const double s = set_arr[eid];
        const int32_t c = conf_arr[eid];

        const size_t pu = static_cast<size_t>(cursor[static_cast<size_t>(u)]++);
        neighbors[pu] = v;
        edge_ids[pu] = static_cast<int32_t>(eid);
        u_ports[pu] = k;
        v_ports[pu] = m;
        additives[pu] = a;
        setups[pu] = s;
        conflicts[pu] = c;

        const size_t pv = static_cast<size_t>(cursor[static_cast<size_t>(v)]++);
        neighbors[pv] = u;
        edge_ids[pv] = static_cast<int32_t>(eid);
        u_ports[pv] = m;
        v_ports[pv] = k;
        additives[pv] = a;
        setups[pv] = s;
        conflicts[pv] = c;
    }

    std::vector<double> lower_buf(static_cast<size_t>(num_nodes));
    for (Py_ssize_t qi = 0; qi < num_queries; ++qi) {
        const auto& q = parsed_queries[static_cast<size_t>(qi)];
        batch_raw[static_cast<size_t>(qi)] = solve_single_query(
            num_nodes,
            indptr.data(),
            neighbors.data(),
            edge_ids.data(),
            u_ports.data(),
            v_ports.data(),
            additives.data(),
            setups.data(),
            conflicts.data(),
            is_ground,
            q.source,
            q.destination,
            q.limit,
            q.max_hops,
            q.max_expansions,
            setup_weight,
            lower_buf
        );
    }
    Py_END_ALLOW_THREADS

    PyObject* outer = PyList_New(num_queries);
    if (!outer) {
        return nullptr;
    }
    for (Py_ssize_t qi = 0; qi < num_queries; ++qi) {
        const auto& flat = batch_raw[static_cast<size_t>(qi)];
        PyObject* q_paths = PyList_New(0);
        if (!q_paths) {
            Py_DECREF(outer);
            return nullptr;
        }
        size_t pos = 0;
        while (pos < flat.size()) {
            const int32_t plen = flat[pos++];
            PyObject* tup = PyTuple_New(plen);
            if (!tup) {
                Py_DECREF(q_paths);
                Py_DECREF(outer);
                return nullptr;
            }
            for (int32_t k = 0; k < plen; ++k) {
                PyTuple_SET_ITEM(tup, k, PyLong_FromLong(flat[pos++]));
            }
            if (PyList_Append(q_paths, tup) != 0) {
                Py_DECREF(tup);
                Py_DECREF(q_paths);
                Py_DECREF(outer);
                return nullptr;
            }
            Py_DECREF(tup);
        }
        PyList_SET_ITEM(outer, qi, q_paths);
    }
    return outer;
}

static PyObject* py_ranked_routes_fast_frame(PyObject* /*self*/, PyObject* args) {
    int32_t num_nodes = 0;
    PyObject* u_obj = nullptr;
    PyObject* v_obj = nullptr;
    PyObject* k_obj = nullptr;
    PyObject* m_obj = nullptr;
    PyObject* base_add_obj = nullptr;
    PyObject* base_setup_obj = nullptr;
    PyObject* boundary_end_obj = nullptr;
    PyObject* is_ground_obj = nullptr;
    PyObject* overrides_obj = nullptr;
    PyObject* occ_terms_obj = nullptr;
    double cur_time = 0.0;
    double horizon = 0.0;
    int use_lookahead = 1;
    PyObject* queries_obj = nullptr;
    double setup_weight = 1.0;

    if (!PyArg_ParseTuple(
            args,
            "iOOOOOOOOOOddiOd",
            &num_nodes,
            &u_obj,
            &v_obj,
            &k_obj,
            &m_obj,
            &base_add_obj,
            &base_setup_obj,
            &boundary_end_obj,
            &is_ground_obj,
            &overrides_obj,
            &occ_terms_obj,
            &cur_time,
            &horizon,
            &use_lookahead,
            &queries_obj,
            &setup_weight
        )) {
        return nullptr;
    }

    BufferGuard b_u, b_v, b_k, b_m, b_add, b_set, b_bnd, b_is_ground;
    if (!b_u.acquire(u_obj, sizeof(int32_t)) ||
        !b_v.acquire(v_obj, sizeof(int32_t)) ||
        !b_k.acquire(k_obj, sizeof(int32_t)) ||
        !b_m.acquire(m_obj, sizeof(int32_t)) ||
        !b_add.acquire(base_add_obj, sizeof(double)) ||
        !b_set.acquire(base_setup_obj, sizeof(double)) ||
        !b_bnd.acquire(boundary_end_obj, sizeof(double)) ||
        !b_is_ground.acquire(is_ground_obj, sizeof(uint8_t))) {
        return nullptr;
    }
    if (num_nodes <= 0 || b_is_ground.view.len != static_cast<Py_ssize_t>(num_nodes)) {
        PyErr_SetString(PyExc_ValueError, "节点数与 is_ground 长度不匹配");
        return nullptr;
    }
    const Py_ssize_t e_len = b_u.view.len / static_cast<Py_ssize_t>(sizeof(int32_t));
    if (b_v.view.len / static_cast<Py_ssize_t>(sizeof(int32_t)) != e_len ||
        b_k.view.len / static_cast<Py_ssize_t>(sizeof(int32_t)) != e_len ||
        b_m.view.len / static_cast<Py_ssize_t>(sizeof(int32_t)) != e_len ||
        b_add.view.len / static_cast<Py_ssize_t>(sizeof(double)) != e_len ||
        b_set.view.len / static_cast<Py_ssize_t>(sizeof(double)) != e_len ||
        b_bnd.view.len / static_cast<Py_ssize_t>(sizeof(double)) != e_len) {
        PyErr_SetString(PyExc_ValueError, "帧级静态边属性数组长度不一致");
        return nullptr;
    }

    // 解析几十条被占用边的增量覆写列表与终端占用冲突列表
    struct EdgeOverride {
        int32_t idx;
        double add;
        double setup;
    };
    PyObject* overrides_seq = PySequence_Fast(overrides_obj, "overrides 必须是序列");
    if (!overrides_seq) {
        return nullptr;
    }
    const Py_ssize_t num_overrides = PySequence_Fast_GET_SIZE(overrides_seq);
    PyObject** override_items = PySequence_Fast_ITEMS(overrides_seq);
    std::vector<EdgeOverride> parsed_overrides;
    parsed_overrides.reserve(static_cast<size_t>(num_overrides));
    for (Py_ssize_t oi = 0; oi < num_overrides; ++oi) {
        int32_t idx = -1;
        double oa = 0.0, os = 0.0;
        if (!PyArg_ParseTuple(override_items[oi], "idd", &idx, &oa, &os)) {
            Py_DECREF(overrides_seq);
            return nullptr;
        }
        parsed_overrides.push_back(EdgeOverride{idx, oa, os});
    }
    Py_DECREF(overrides_seq);

    struct OccTerm {
        int32_t node;
        int32_t port;
        int32_t occ_eid;
    };
    PyObject* occ_seq = PySequence_Fast(occ_terms_obj, "occ_terms 必须是序列");
    if (!occ_seq) {
        return nullptr;
    }
    const Py_ssize_t num_occ = PySequence_Fast_GET_SIZE(occ_seq);
    PyObject** occ_items = PySequence_Fast_ITEMS(occ_seq);
    std::vector<OccTerm> parsed_occ_terms;
    parsed_occ_terms.reserve(static_cast<size_t>(num_occ));
    for (Py_ssize_t ti = 0; ti < num_occ; ++ti) {
        int32_t node = -1, port = -1, occ_eid = -1;
        if (!PyArg_ParseTuple(occ_items[ti], "iii", &node, &port, &occ_eid)) {
            Py_DECREF(occ_seq);
            return nullptr;
        }
        parsed_occ_terms.push_back(OccTerm{node, port, occ_eid});
    }
    Py_DECREF(occ_seq);

    PyObject* queries_seq = PySequence_Fast(queries_obj, "queries 必须是序列");
    if (!queries_seq) {
        return nullptr;
    }
    const Py_ssize_t num_queries = PySequence_Fast_GET_SIZE(queries_seq);
    PyObject** query_items = PySequence_Fast_ITEMS(queries_seq);
    struct QuerySpec {
        int32_t source;
        int32_t destination;
        int32_t limit;
        int32_t max_hops;
        int32_t max_expansions;
    };
    std::vector<QuerySpec> parsed_queries;
    parsed_queries.reserve(static_cast<size_t>(num_queries));
    for (Py_ssize_t qi = 0; qi < num_queries; ++qi) {
        int32_t src = 0, dst = 0, lim = 0, mh = -1, me = -1;
        if (!PyArg_ParseTuple(query_items[qi], "iiiii", &src, &dst, &lim, &mh, &me)) {
            Py_DECREF(queries_seq);
            return nullptr;
        }
        parsed_queries.push_back(QuerySpec{src, dst, lim, mh, me});
    }
    Py_DECREF(queries_seq);

    const auto* u_arr = static_cast<const int32_t*>(b_u.view.buf);
    const auto* v_arr = static_cast<const int32_t*>(b_v.view.buf);
    const auto* k_arr = static_cast<const int32_t*>(b_k.view.buf);
    const auto* m_arr = static_cast<const int32_t*>(b_m.view.buf);
    const auto* base_add_ptr = static_cast<const double*>(b_add.view.buf);
    const auto* base_setup_ptr = static_cast<const double*>(b_set.view.buf);
    const auto* boundary_end_ptr = static_cast<const double*>(b_bnd.view.buf);
    const auto* is_ground = static_cast<const uint8_t*>(b_is_ground.view.buf);

    std::vector<std::vector<int32_t>> batch_raw(static_cast<size_t>(num_queries));
    Py_BEGIN_ALLOW_THREADS
    // 拷贝底表静态权值并就地应用数十条增量覆写，随后在 C++ 内补足 1/life 与 CSR 构建
    std::vector<double> add(base_add_ptr, base_add_ptr + e_len);
    std::vector<double> set(base_setup_ptr, base_setup_ptr + e_len);
    for (const auto& ov : parsed_overrides) {
        if (ov.idx >= 0 && ov.idx < e_len) {
            add[static_cast<size_t>(ov.idx)] = ov.add;
            set[static_cast<size_t>(ov.idx)] = ov.setup;
        }
    }

    std::vector<uint8_t> keep(static_cast<size_t>(e_len), 0);
    std::vector<int32_t> indptr(static_cast<size_t>(num_nodes) + 1, 0);
    for (Py_ssize_t eid = 0; eid < e_len; ++eid) {
        const double a = add[static_cast<size_t>(eid)];
        double s = set[static_cast<size_t>(eid)];
        if (!std::isfinite(a) || !std::isfinite(s)) {
            continue;
        }
        if (use_lookahead != 0) {
            double life = boundary_end_ptr[eid] - cur_time;
            if (life < 0.0) {
                life = 0.0;
            }
            if (life > horizon) {
                life = horizon;
            }
            if (life <= 0.0) {
                continue;
            }
            s += 1.0 / life;
            set[static_cast<size_t>(eid)] = s;
        }
        const int32_t u = u_arr[eid];
        const int32_t v = v_arr[eid];
        if (u < 0 || u >= num_nodes || v < 0 || v >= num_nodes) {
            continue;
        }
        keep[static_cast<size_t>(eid)] = 1;
        ++indptr[static_cast<size_t>(u) + 1];
        ++indptr[static_cast<size_t>(v) + 1];
    }
    for (int32_t i = 0; i < num_nodes; ++i) {
        indptr[static_cast<size_t>(i) + 1] += indptr[static_cast<size_t>(i)];
    }

    const size_t total_dir = static_cast<size_t>(indptr[static_cast<size_t>(num_nodes)]);
    std::vector<int32_t> neighbors(total_dir);
    std::vector<int32_t> edge_ids(total_dir);
    std::vector<int32_t> u_ports(total_dir);
    std::vector<int32_t> v_ports(total_dir);
    std::vector<double> additives(total_dir);
    std::vector<double> setups(total_dir);
    std::vector<int32_t> conflicts(total_dir, 0);
    std::vector<int32_t> cursor = indptr;

    for (Py_ssize_t eid = 0; eid < e_len; ++eid) {
        if (!keep[static_cast<size_t>(eid)]) {
            continue;
        }
        const int32_t u = u_arr[eid];
        const int32_t v = v_arr[eid];
        const int32_t k = k_arr[eid];
        const int32_t m = m_arr[eid];
        const double a = add[static_cast<size_t>(eid)];
        const double s = set[static_cast<size_t>(eid)];

        const size_t pu = static_cast<size_t>(cursor[static_cast<size_t>(u)]++);
        neighbors[pu] = v;
        edge_ids[pu] = static_cast<int32_t>(eid);
        u_ports[pu] = k;
        v_ports[pu] = m;
        additives[pu] = a;
        setups[pu] = s;

        const size_t pv = static_cast<size_t>(cursor[static_cast<size_t>(v)]++);
        neighbors[pv] = u;
        edge_ids[pv] = static_cast<int32_t>(eid);
        u_ports[pv] = m;
        v_ports[pv] = k;
        additives[pv] = a;
        setups[pv] = s;
    }

    // 仅扫描被占用终端对应节点的邻接边（每节点 ~5 条边）累计精确端口冲突数
    if (!parsed_occ_terms.empty() && e_len > 0) {
        std::vector<int32_t> edge_conf(static_cast<size_t>(e_len), 0);
        for (const auto& ot : parsed_occ_terms) {
            if (ot.node < 0 || ot.node >= num_nodes) {
                continue;
            }
            const int32_t beg = indptr[static_cast<size_t>(ot.node)];
            const int32_t end = indptr[static_cast<size_t>(ot.node) + 1];
            for (int32_t pos = beg; pos < end; ++pos) {
                if (u_ports[static_cast<size_t>(pos)] == ot.port &&
                    edge_ids[static_cast<size_t>(pos)] != ot.occ_eid) {
                    ++edge_conf[static_cast<size_t>(edge_ids[static_cast<size_t>(pos)])];
                }
            }
        }
        for (size_t pos = 0; pos < total_dir; ++pos) {
            conflicts[pos] = edge_conf[static_cast<size_t>(edge_ids[pos])];
        }
    }

    std::vector<double> lower_buf(static_cast<size_t>(num_nodes));
    for (Py_ssize_t qi = 0; qi < num_queries; ++qi) {
        const auto& q = parsed_queries[static_cast<size_t>(qi)];
        batch_raw[static_cast<size_t>(qi)] = solve_single_query(
            num_nodes,
            indptr.data(),
            neighbors.data(),
            edge_ids.data(),
            u_ports.data(),
            v_ports.data(),
            additives.data(),
            setups.data(),
            conflicts.data(),
            is_ground,
            q.source,
            q.destination,
            q.limit,
            q.max_hops,
            q.max_expansions,
            setup_weight,
            lower_buf
        );
    }
    Py_END_ALLOW_THREADS

    PyObject* outer = PyList_New(num_queries);
    if (!outer) {
        return nullptr;
    }
    for (Py_ssize_t qi = 0; qi < num_queries; ++qi) {
        const auto& flat = batch_raw[static_cast<size_t>(qi)];
        PyObject* q_paths = PyList_New(0);
        if (!q_paths) {
            Py_DECREF(outer);
            return nullptr;
        }
        size_t pos = 0;
        while (pos < flat.size()) {
            const int32_t plen = flat[pos++];
            PyObject* tup = PyTuple_New(plen);
            if (!tup) {
                Py_DECREF(q_paths);
                Py_DECREF(outer);
                return nullptr;
            }
            for (int32_t k = 0; k < plen; ++k) {
                PyTuple_SET_ITEM(tup, k, PyLong_FromLong(flat[pos++]));
            }
            if (PyList_Append(q_paths, tup) != 0) {
                Py_DECREF(tup);
                Py_DECREF(q_paths);
                Py_DECREF(outer);
                return nullptr;
            }
            Py_DECREF(tup);
        }
        PyList_SET_ITEM(outer, qi, q_paths);
    }
    return outer;
}

static PyMethodDef BtrdrCppMethods[] = {
    {
        "ranked_routes_fast_batch",
        py_ranked_routes_fast_batch,
        METH_VARARGS,
        "批量求解 BTRDR fast_dominance 混合 max-sum Top-K 物理路径（释放 GIL）。",
    },
    {
        "ranked_routes_fast_edges",
        py_ranked_routes_fast_edges,
        METH_VARARGS,
        "直接从无向边缓冲在 C++ 内构造 CSR 并批量求解 Top-K 路径（释放 GIL）。",
    },
    {
        "ranked_routes_fast_frame",
        py_ranked_routes_fast_frame,
        METH_VARARGS,
        "从按帧静态缓存数组 + 占用边增量覆写直接构建 CSR 并批量求解 Top-K 路径（释放 GIL）。",
    },
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef btrdr_search_module = {
    PyModuleDef_HEAD_INIT,
    "btrdr_search",
    "C++17 加速的 BTRDR A* 批量候选路径搜索引擎。",
    -1,
    BtrdrCppMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit_btrdr_search(void) {
    return PyModule_Create(&btrdr_search_module);
}

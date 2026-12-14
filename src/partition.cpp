#include "common.h"

// Группа выдачи определяется по актуальному каталогу.
int main() {
    Input<int> u("history_user_id"), v("history_item_id"), t("history_event_time_offset_us");
    Input<int> m("history_microcat_id"), r("history_region_id"), l("history_location_id");
    Input<int8_t> e("history_event_type");
    assert(u.n == v.n && v.n == t.n && t.n == e.n && e.n == m.n && m.n == r.n && r.n == l.n);
    Input<int> id("catalog_item_id"), cm("catalog_microcat_id"), cr("catalog_region_id");
    Index catalog(id.n);
    for (size_t i = 0; i < id.n; i++) catalog[id[i]] = i;
    int threads = min(omp_get_max_threads(), 8);
    vector<unordered_map<long long, vector<Event>>> shards(threads);
#pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();
        auto& part = shards[tid];
#pragma omp for schedule(static)
        for (size_t i = 0; i < u.n; i++) {
            if (t[i] >= 0) continue;
            int k = catalog.get(v[i]);
            int mi = k < 0 ? m[i] : cm[k], ri = k < 0 ? r[i] : cr[k];
            if (ri == NIL) continue;
            long long key = (uint64_t(uint32_t(mi)) << 32) | uint32_t(ri);
            part[key].push_back({u[i], v[i], t[i], l[i], e[i]});
        }
    }
    // Крупные группы обрабатываем первыми, чтобы не простаивали потоки.
    map<long long, int> counts;
    for (auto& s : shards)
        for (auto& [k, a] : s) counts[k] += a.size();
    vector<pair<int, long long>> order;
    for (auto [k, n] : counts) order.push_back({n, k});
    sort(order.rbegin(), order.rend());
    ofstream meta("work/groups.txt");
    ofstream file("work/groups.bin", ios::binary);
    for (int a = 0; a < int(order.size()); a += threads) {
        int len = min(threads, int(order.size()) - a);
        vector<vector<Event>> block(len);
#pragma omp parallel for num_threads(threads)
        for (int i = 0; i < len; i++) {
            auto [n, k] = order[a + i];
            auto& b = block[i];
            b.reserve(n);
            for (auto& s : shards) {
                auto it = s.find(k);
                if (it == s.end()) continue;
                b.insert(b.end(), it->second.begin(), it->second.end());
                vector<Event>().swap(it->second);
            }
            sort(b.begin(), b.end(), [](const Event& x, const Event& y) {
                return tie(x.user, x.time, x.type, x.id) < tie(y.user, y.time, y.type, y.id);
            });
        }
        for (int i = 0; i < len; i++) {
            auto [n, k] = order[a + i];
            meta << int(k >> 32) << " " << int(k) << " " << n << "\n";
            file.write((char*)block[i].data(), n * sizeof(Event));
        }
        if (!file) throw runtime_error("Не удалось записать группы");
    }
}

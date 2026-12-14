#include "common.h"

// Предпочтения по локациям считаем по всем категориям покупателя.
int main() {
    constexpr int cut = 0;
    Input<int> u("history_user_id"), v("history_item_id"), t("history_event_time_offset_us");
    Input<int> l("history_location_id");
    Input<int8_t> e("history_event_type");
    const int ns = 256;
    vector<vector<Event>> shards(ns);
    for (size_t i = 0; i < u.n; i++)
        if (t[i] < cut) shards[hash32(u[i]) % ns].push_back({u[i], v[i], t[i], l[i], e[i]});
#pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < ns; s++) {
        sort(shards[s].begin(), shards[s].end(), [](const Event& a, const Event& b) {
            return tie(a.user, a.time, a.type, a.id) < tie(b.user, b.time, b.type, b.id);
        });
    }
    vector<vector<Profile>> rows(ns);
    vector<vector<Place>> places(ns);
#pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < ns; s++) {
        auto& h = shards[s];
        auto& out = places[s];
        unordered_set<int> viewed;
        for (int i = 0, j; i < int(h.size()); i = j) {
            j = i + 1;
            while (j < int(h.size()) && h[j].user == h[i].user) j++;
            int end = j;
            if (h[end - 1].time < cut - 21600) continue;
            Profile a = {h[i].user, end - i, 0, 0, 0, 0, 0, cut - h[end - 1].time, 0, (int)out.size()};
            int best = 0;
            viewed.clear();
            for (int k = i; k < end; k++) {
                auto x = h[k];
                int age = cut - x.time;
                a.recent += (age <= DAY);
                a.fav += (x.type == 1);
                a.msg += (x.type == 2);
                if (x.type == 2) a.revisits += viewed.count(x.id);
                if (x.type == 0) viewed.insert(x.id);
                int j = a.loc_start;
                while (j < (int)out.size() && out[j].loc != x.loc) j++;
                if (j == (int)out.size()) out.push_back({x.loc, 0, 0, 0, 0, age});
                auto& b = out[j];
                b.n++;
                b.recent += (age <= DAY);
                b.fav += (x.type == 1);
                b.msg += (x.type == 2);
                b.last = age;
                if (b.n > best) {
                    best = b.n;
                    a.mode = x.loc;
                }
            }
            a.locations = int(out.size()) - a.loc_start;
            rows[s].push_back(a);
        }
    }
    int offset = 0;
    ofstream fp("work/users.bin", ios::binary);
    ofstream fl("work/places.bin", ios::binary);
    for (int s = 0; s < ns; s++) {
        for (auto& a : rows[s]) a.loc_start += offset;
        fp.write((char*)rows[s].data(), rows[s].size() * sizeof(Profile));
        fl.write((char*)places[s].data(), places[s].size() * sizeof(Place));
        offset += places[s].size();
    }
    if (!fp || !fl) throw runtime_error("Не удалось записать профили покупателей");
}

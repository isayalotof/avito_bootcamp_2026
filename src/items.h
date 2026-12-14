#pragma once
#include "common.h"

struct Block {
    Key key;
    const Event* begin = nullptr;
    int n = 0;
    vector<Ad> ads;
    vector<Request> requests;
};

constexpr int NEVER = 30 * DAY;

struct Item {
    int id = 0, loc = 0, active = 0;
    int oldest = 0, last = NEVER, favage = NEVER, msgage = NEVER;
    int views = 0, fav = 0, msg = 0, viewers = 0, repeats = 0;
    int h1 = 0, h6 = 0, h24 = 0, h72 = 0, f24 = 0, f72 = 0, m24 = 0, m72 = 0;
    int start = 0, len = 0, rank = 0, localrank = 0, locsize = 0;
    float pop = 0, heat = 0;

    void update(int age, int type, int locid) {
        oldest = max(oldest, age);
        if (age < last) {
            last = age;
            if (!active) loc = locid;
        }
        if (type == 0) {
            views++;
            h1 += age <= 3600;
            h6 += age <= 21600;
            h24 += age <= DAY;
            h72 += age <= 3 * DAY;
        } else if (type == 1) {
            fav++;
            f24 += age <= DAY;
            f72 += age <= 3 * DAY;
            favage = min(favage, age);
        } else {
            msg++;
            m24 += age <= DAY;
            m72 += age <= 3 * DAY;
            msgage = min(msgage, age);
        }
    }

    void score() {
        float cr = (msg + 0.45f) / (viewers + 18.f);
        float recent = (m24 + 0.4f * f24 + 0.1f * h24 + 0.6f * h1 + 0.3f * h6);
        float trend = (m72 + 0.32f * f72 + 0.08f * h72);
        heat = (0.5f + recent + 0.3f * trend) / (1.f + last / 36000.f);
        pop = (recent + 0.36f * trend + 0.06f * (viewers + fav * 2 + msg * 8) + 0.22f) *
              (0.5f + sqrtf(cr * 35.f)) / (1.f + last / float(DAY));
    }
};

struct Touch {
    int item, user;
    int first = 0, last = NEVER, views = 0, viewage = NEVER, favage = NEVER, msgage = NEVER;
    int visits = 0, v24 = 0, dwell = 0, maxdwell = 0;

    void add(int age, int type, int gap) {
        visits += last - age > 1800;
        first = max(first, age);
        last = age;
        if (type == 0) {
            views++;
            v24 += age <= DAY;
            viewage = age;
            dwell = gap;
            maxdwell = max(maxdwell, gap);
        }
        if (type == 1) favage = age;
        if (type == 2) msgage = age;
    }

    bool wrote() const { return msgage < NEVER; }

    bool fav() const { return favage < NEVER; }
};

struct User {
    int id, start, len = 0;
    int views = 0, recent = 0, fav = 0, msg = 0;
    int anchor = -1, age = NEVER, row = -1;
};

struct Group {
    const Block& b;
    const Profiles& profiles;
    static constexpr int cut = 0;
    vector<Item> ads;
    vector<Touch> h;
    vector<User> users;
    vector<int> edges, queries, popular, hot;
    unordered_map<int, vector<int>> nearby;
    int active = 0;

    Group(const Block& b, const Profiles& p) : b(b), profiles(p) {}

    void build() {
        Index items(b.n + b.ads.size() + 1);
        auto code = [&](int id) {
            int& x = items[id];
            if (x < 0) {
                x = ads.size();
                ads.push_back(Item{id});
            }
            return x;
        };
        ads.reserve(b.ads.size() + b.n / 4);
        for (auto a : b.ads) {
            auto& it = ads[code(a.id)];
            it.active = 1;
            it.loc = a.loc;
        }
        h.reserve(b.n);
        users.reserve(b.n / 3);
        const Event* ev = b.begin;
        vector<int> slot;
        int rq = 0;
        for (int i = 0, j; i < b.n; i = j) {
            j = i + 1;
            while (j < b.n && ev[j].user == ev[i].user) j++;
            int end = j;
            while (end > i && ev[end - 1].time >= cut) end--;
            if (i == end) continue;
            int ui = users.size();
            users.push_back(User{ev[i].user, (int)h.size()});
            auto& u = users.back();
            for (int k = i; k < end; k++) {
                Event x = ev[k];
                int it = code(x.id);
                int age = cut - x.time;
                ads[it].update(age, x.type, x.loc);
                if (it >= (int)slot.size()) slot.resize(ads.size(), -1);
                if (slot[it] < u.start) {
                    slot[it] = h.size();
                    h.push_back(Touch{it, ui});
                }
                int gap = (k + 1 < end ? min(1800, ev[k + 1].time - x.time) : -1);
                h[slot[it]].add(age, x.type, gap);
                if (x.type == 0) {
                    u.views++;
                    u.anchor = it;
                    u.age = age;
                }
                u.recent += age <= DAY;
                u.fav += x.type == 1;
                u.msg += x.type == 2;
            }
            u.len = h.size() - u.start;
            // Если есть запрос, берём опорный просмотр из него. Иначе остаётся
            // последний просмотр из истории этой пары микрокатегории и региона.
            if (rq < (int)b.requests.size() && b.requests[rq].user == u.id) {
                const auto& q = b.requests[rq++];
                u.anchor = items.get(q.anchor);
                assert(u.anchor >= 0 && ads[u.anchor].active && q.time < cut);
                u.age = -q.time;
                u.row = q.row;
                queries.push_back(ui);
            }
            sort(h.begin() + u.start, h.end(),
                 [](const Touch& x, const Touch& y) { return tie(x.last, x.item) < tie(y.last, y.item); });
            for (int k = u.start; k < (int)h.size(); k++) {
                auto& it = ads[h[k].item];
                it.repeats += h[k].views >= 2;
                it.viewers++;
            }
        }
        assert(queries.size() == b.requests.size());
        if (queries.empty()) return;
        edges.resize(h.size());
        int cur = 0;
        for (int i = 0; i < (int)ads.size(); i++) {
            auto& it = ads[i];
            it.start = cur;
            cur += it.viewers;
            if (!it.active) continue;
            active++;
            it.score();
            popular.push_back(i);
            nearby[it.loc].push_back(i);
        }
        for (int k = 0; k < (int)h.size(); k++) {
            auto& it = ads[h[k].item];
            edges[it.start + it.len++] = k;
        }
        for (auto& it : ads)
            if (it.len > 450) {
                auto pos = edges.begin() + it.start;
                nth_element(pos, pos + 450, pos + it.len,
                            [&](int i, int j) { return tie(h[i].last, i) < tie(h[j].last, j); });
                it.len = 450;
            }
        auto bypop = [&](int x, int y) { return tie(ads[x].pop, x) > tie(ads[y].pop, y); };
        hot = popular;
        if (hot.size() > 90) {
            partial_sort(hot.begin(), hot.begin() + 90, hot.end(),
                         [&](int x, int y) { return tie(ads[x].heat, x) > tie(ads[y].heat, y); });
            hot.resize(90);
        }
        sort(popular.begin(), popular.end(), bypop);
        for (int i = 0; i < (int)popular.size(); i++) ads[popular[i]].rank = i + 1;
        for (auto& [loc, v] : nearby) {
            sort(v.begin(), v.end(), bypop);
            for (int i = 0; i < (int)v.size(); i++) {
                ads[v[i]].localrank = i + 1;
                ads[v[i]].locsize = v.size();
            }
            if (v.size() > 60) v.resize(60);
        }
    }
};

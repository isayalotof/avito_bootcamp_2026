#pragma once
#include "items.h"

struct Signal {
    int self = -1, position = 0;
    int overlap = 0, anchors = 0, users = 0, nearest = NEVER, age = NEVER;
    int msgs = 0, favs = 0, forward = 0, adjacent = 0, common = 0, contact_seed = 0;
    int last_user = -1;
    float mass = 0, shortgap = 0, messages = 0, strong = 0, match = 0;
    float best = 0, multi = 0, anchor_mass = 0, back = 0, seedweight = 0;
    float cf = 0, prior = 0, retrieval = 0;
};

struct Peer {
    int overlap = 0;
    float sum = 0, best = 0;
};

inline float frac(float a, float b) {
    return a / max(1.f, b);
}

struct Search {
    const Group& g;
    const vector<Touch>& h;
    const vector<Item>& ads;
    vector<Signal> signals;
    vector<Peer> peers;
    vector<int> seen, visitors, ids, seeds;
    vector<unsigned char> touched;
    vector<pair<int, int>> links;
    vector<float> weights;
    vector<int> local;
    int nseen = 0, nfav = 0, viewer_count = 0;

    Search(const Group& group)
        : g(group), h(g.h), ads(g.ads), signals(ads.size()), peers(g.users.size()), touched(ads.size()),
          local(ads.size()) {}

    Signal& add(int it) {
        if (!touched[it]) {
            touched[it] = 1;
            ids.push_back(it);
        }
        return signals[it];
    }

    void neighbors(int ui) {
        auto& u = g.users[ui];
        for (int i = 0; i < (int)seeds.size(); i++) {
            int k = seeds[i];
            const Touch& seed = h[k];
            auto& ad = ads[seed.item];
            float importance = 1.f / sqrtf(1.f + seed.last / float(3 * DAY)) / (1.f + 0.06f * i);
            if (seed.item == u.anchor) importance = 1.3f;
            if (seed.fav()) importance *= 1.45f;
            if (seed.wrote()) importance *= 1.8f;
            if (seed.views > 1) importance *= 1.2f;
            // У популярных объявлений больше случайных пересечений аудитории.
            float w = importance * sqrtf(10.f / (9 + ad.viewers));
            weights.push_back(w);
            for (int r = ad.start; r < ad.start + ad.len; r++) {
                int p = g.edges[r];
                const Touch& other = h[p];
                if (other.user == ui) continue;
                auto& peer = peers[other.user];
                if (!peer.overlap) visitors.push_back(other.user);
                float v = w * (1.f + 0.3f * other.fav() + 0.6f * other.wrote()) /
                          (1.f + other.last / float(14 * DAY));
                peer.overlap++;
                peer.sum += v;
                peer.best = max(peer.best, v);
                links.push_back({p, i});
            }
        }
        viewer_count = visitors.size();
        for (auto [p, i] : links) {
            const Touch& root = h[p];
            auto& peer = peers[root.user];
            const User& other = g.users[root.user];
            const Touch& seed = h[seeds[i]];
            bool anchor = seed.item == u.anchor;
            if (other.len < 2) continue;
            float ww = weights[i] * sqrtf(12.f / (10 + other.len));
            ww *= (1.f + 0.35f * root.fav() + 0.6f * root.wrote()) / (1.f + root.last / float(12 * DAY));
            float sim = ww * (1.f + min(4.f, peer.sum - peer.best));
            int radius = links.size() > 650 ? 12 : 25;
            for (int z = max(other.start, p - radius); z < min(other.start + other.len, p + radius + 1);
                 z++) {
                if (z == p) continue;
                const Touch& dest = h[z];
                int it = dest.item;
                if (!ads[it].active || it == u.anchor) continue;
                int gap = abs(dest.last - root.last);
                int step = abs(z - p);
                float proximity = (0.20f + 0.80f / (1.f + gap / 2400.f)) / (0.8f + 0.20f * step);
                float path = sim * proximity;
                auto& c = add(it);
                if (c.last_user != root.user) {
                    c.users++;
                    c.last_user = root.user;
                }
                c.overlap++;
                c.anchors += anchor;
                c.anchor_mass += path * anchor;
                c.age = min(c.age, dest.last);
                c.nearest = min(c.nearest, gap);
                c.common = max(c.common, peer.overlap);
                c.forward += dest.last < root.last;
                c.adjacent += step == 1;
                c.contact_seed += seed.wrote();
                c.msgs += dest.wrote();
                c.favs += dest.fav();
                c.mass += path;
                c.best = max(c.best, path);
                c.shortgap += path * (gap < 600);
                c.back += path * (dest.last > root.last);
                c.strong += path * (dest.fav() + 2.f * dest.wrote() + 0.25f * (dest.views > 1));
                c.messages += path * dest.wrote();
                c.match = max(c.match, peer.sum);
                c.multi += path * (peer.overlap > 1);
                c.seedweight += ww;
            }
        }
        for (int k : visitors) peers[k] = Peer{};
    }

    void run(int ui) {
        for (int i : ids) {
            signals[i] = Signal{};
            touched[i] = 0;
        }
        ids.clear();
        seen.clear();
        seeds.clear();
        visitors.clear();
        links.clear();
        weights.clear();
        nseen = nfav = 0;
        const auto& u = g.users[ui];
        const auto& pr = g.profiles.get(u.id);
        const auto& a = ads[u.anchor];
        // Начинаем поиск с последних действий, избранного и сообщений.
        int seed_anchor = -1;
        for (int k = u.start; k < u.start + u.len; k++) {
            auto& x = h[k];
            int it = x.item;
            if (it == u.anchor) seed_anchor = k;
            if (seeds.size() < 18 || ((x.wrote() || x.fav()) && seeds.size() < 25)) seeds.push_back(k);
            if (!ads[it].active || it == u.anchor) continue;
            auto& c = add(it);
            c.self = k;
            c.position = k - u.start + 1;
            if (!x.wrote()) {
                nseen++;
                nfav += x.fav();
            }
        }
        if (seed_anchor >= 0 && find(seeds.begin(), seeds.end(), seed_anchor) == seeds.end())
            seeds.push_back(seed_anchor);
        neighbors(ui);
        int reserve = min(int(g.popular.size()), 180 + u.msg);
        for (int j = 0; j < reserve; j++) add(g.popular[j]);
        for (int it : g.hot) add(it);
        auto locitems = [&](int loc, int cap) {
            auto it = g.nearby.find(loc);
            if (it == g.nearby.end()) return;
            for (int j = 0; j < min(cap, int(it->second.size())); j++) add(it->second[j]);
        };
        locitems(a.loc, 60);
        if (pr.mode != a.loc) locitems(pr.mode, 60);
        for (int k = u.start; k < min(u.start + 5, u.start + u.len); k++) locitems(ads[h[k].item].loc, 18);
        for (int it : ids) {
            auto& c = signals[it];
            auto& ad = ads[it];
            if (it == u.anchor || (c.self >= 0 && h[c.self].wrote())) {
                c.retrieval = -1;
                continue;
            }
            float geo = 1.f + 0.55f * (ad.loc == a.loc) + 0.80f * (ad.loc == pr.mode);
            float conv = (ad.msg + 0.45f) / (ad.viewers + 16.f);
            c.cf = (c.mass + 0.55f * c.strong + 0.25f * c.anchor_mass + 0.55f * c.multi) /
                   powf(6.f + ad.viewers, 0.33f);
            c.prior = (0.6f / (18 + ad.rank) +
                       0.4f / (13 + ad.localrank) * ((ad.loc == a.loc) + (ad.loc == pr.mode))) *
                      geo;
            c.retrieval = geo * c.cf * (0.6f + sqrtf(conv * 18.f)) + c.prior * 1.8f;
            if (c.self >= 0) {
                auto& x = h[c.self];
                c.retrieval += 10.f + (4.f + 3.f * x.fav() + log1pf(x.views)) / (1.f + x.last / float(DAY));
            }
        }
        auto cmp = [&](int i, int j) {
            return tie(signals[i].retrieval, ads[i].id) > tie(signals[j].retrieval, ads[j].id);
        };
        int cap = min(100, int(ids.size()));
        partial_sort(ids.begin(), ids.begin() + cap, ids.end(), cmp);
        for (int k = 0; k < cap && signals[ids[k]].retrieval >= 0; k++) seen.push_back(ids[k]);
    }
};

#pragma once
#include "blocks.h"

struct EventRef {
    int user, id, time;
    unsigned code;

    int type() const { return code & 3; }

    unsigned key() const { return code >> 2; }
};

// Индексы для двух направлений поиска: события покупателя и посетители объявления.
struct Timeline {
    static constexpr int mask = (1 << 24) - 1;
    vector<EventRef> rows;
    vector<int> offsets, links;
    Index users;

    static unsigned group(int m, int r) { return ((hash32(m) & 16383) << 16) | (hash32(r) & 65535); }

    Timeline() : users(0) {
        {
            Input<int> u("history_user_id"), it("history_item_id"), t("history_event_time_offset_us");
            Input<int> m("history_microcat_id"), r("history_region_id");
            Input<int8_t> e("history_event_type");
            vector<int> cnt(32768), end(32768);
            for (int j = 0; j < int(u.n); j++)
                if (t[j] < 0) cnt[hash32(u[j]) & 32767]++;
            for (int j = 1; j < int(cnt.size()); j++) end[j] = end[j - 1] + cnt[j - 1];
            rows.resize(end.back() + cnt.back());
            for (int j = 0; j < int(u.n); j++)
                if (t[j] < 0) {
                    int k = end[hash32(u[j]) & 32767]++;
                    rows[k] = {u[j], it[j], t[j], (group(m[j], r[j]) << 2) | unsigned(e[j])};
                }
#pragma omp parallel for schedule(dynamic, 32)
            for (int s = 0; s < int(cnt.size()); s++)
                sort(rows.begin() + end[s] - cnt[s], rows.begin() + end[s], [](auto& x, auto& y) {
                    return tie(x.user, x.time, x.code, x.id) < tie(y.user, y.time, y.code, y.id);
                });
        }
        size_t count = 0;
        for (size_t i = 0; i < rows.size(); ++i)
            if (i == 0 || rows[i - 1].user != rows[i].user) ++count;
        users = Index(count);
        offsets.resize(mask + 2);
        for (int i = 0; i < int(rows.size()); i++) {
            auto& a = rows[i];
            if (i + 1 == int(rows.size()) || rows[i + 1].user != a.user) users[a.user] = i;
            offsets[(hash32(a.id) & mask) + 1]++;
        }
        partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto pos = offsets;
        links.resize(rows.size());
        for (int i = 0; i < int(rows.size()); i++) links[pos[hash32(rows[i].id) & mask]++] = i;
#pragma omp parallel for schedule(dynamic, 8192)
        for (int i = 0; i <= mask; i++)
            sort(links.begin() + offsets[i], links.begin() + offsets[i + 1],
                 [&](int x, int y) { return tie(rows[x].time, x) > tie(rows[y].time, y); });
        cerr << "Событий в индексе: " << rows.size() << "\n";
    }

    int last(int uid, int cut) const {
        int i = users.get(uid);
        while (i >= 0 && rows[i].user == uid && rows[i].time >= cut) --i;
        assert(i >= 0 && rows[i].user == uid);
        return i;
    }
};

struct Demand {
    int active = 0, fresh = 0, interest = 0, late = 0, longview = 0, session = 0, week = 0;
    int m6 = 0, f6 = 0, quarter = 0, recent = 0;
    float exposure = 0, weight = 0, reach = 0, time = 0, prior = 0, saves = 0, sales = 0;
};

struct Area {
    int active = 0, visitors = 0, views = 0, contacts = 0, today = 0, favs = 0;
    float reach = 0;
};

struct Market {
    const Group& g;
    vector<Demand> demand;
    unordered_map<int, Area> geo;
    Area full;
    vector<int> top;
    Index codes;

    Market(const Group& g) : g(g), demand(g.ads.size()), codes(g.ads.size()) {
        for (auto& x : g.h) {
            auto& u = g.users[x.user];
            auto& b = demand[x.item];
            b.active += x.last <= DAY;
            b.fresh += x.first <= DAY;
            b.week += x.last <= 7 * DAY;
            b.longview += x.maxdwell >= 30 && x.maxdwell <= 600;
            b.interest += x.wrote() || x.fav() || x.visits > 1;
            b.late += x.wrote() && x.first - x.msgage > 1800;
            b.session += x.visits > 1;
            b.m6 += x.msgage <= 21600;
            b.f6 += x.favage <= 21600;
            b.quarter += x.last <= 900;
            b.recent += x.last <= 3600;
            b.weight += 1.f / sqrtf(1.f + u.len);
            b.time += log1pf(min(240, x.maxdwell));
            b.saves += (u.fav - x.fav() + .45f) / (u.len + 6.f);
            b.sales += (u.msg - x.wrote() + .3f) / (u.len + 8.f);
            b.exposure += 1 / (1.f + x.first / 43200.f);
            b.reach += (1.f + 2 * x.fav() + 4 * x.wrote()) / (2.f + u.len) / (1.f + x.last / 86400.f);
        }
        for (int i = 0; i < int(g.ads.size()); i++) {
            auto& a = g.ads[i];
            codes[a.id] = i;
            if (!a.active) continue;
            auto& area = geo[a.loc];
            if (!a.viewers) continue;
            auto& b = demand[i];
            for (Area* p : {&full, &area}) {
                p->active++;
                p->visitors += a.viewers;
                p->views += a.views;
                p->contacts += a.msg;
                p->today += a.h24;
                p->favs += a.fav;
                p->reach += b.reach;
            }
            b.prior = (b.exposure + 2 * b.quarter + 1.5f * b.recent + .45f * a.h6 + .2f * b.fresh +
                       .8f * b.reach + .15f) *
                      sqrtf((a.msg + .32f * a.fav + .2f) / (a.viewers + 5.f)) *
                      (1 + sqrtf((b.interest + .25f) / (a.viewers + 2.f))) / (1 + a.last / 86400.f);
            top.push_back(i);
        }
        int n = min(150, int(top.size()));
        partial_sort(top.begin(), top.begin() + n, top.end(), [&](int i, int j) {
            return tie(demand[i].prior, g.ads[i].id) > tie(demand[j].prior, g.ads[j].id);
        });
        top.resize(n);
    }
};

struct Geo {
    int n = 0, latest = NEVER, daily = 0, recent = 0, session = 0, saves = 0, msg = 0, near = 0;
    float mass = 0, vote = 0;
};

struct Behavior {
    int views = 0, msg = 0, fav = 0, immediate = 0, late = 0, delay = 0, fromfav = 0, repeat = 0;
    int hour = 0, mhour = 0, mday = 0, fday = 0, week = 0, last = NEVER, session = 0;
    int recent = 0, longview = 0, shortview = 0, returns = 0, events = 0, lastmsg = NEVER, lastfav = NEVER;
    float lag = 0, duration = 0;
};

struct Intent {
    int pos = 0, seq = 0, step = 0, prev = NEVER, next = NEVER, after = 0, saveafter = 0, ordinal = 0;
    int recent = 0, switches = 0, last = NEVER, old = NEVER, count = 0, fav = NEVER;
    int total = 0, peak = 0, hold = 0, sticky = 0, day = 0, hour = 0, session = 0, batch = 0, ends = 0;
    int savedelay = NEVER, beforefav = NEVER, afterfav = NEVER, fromsave = 0, firstdt = 0;
    float focus = 0;
    int n = 0, adj = 0, diverse = 0, support = 0, outside = 0, fast = 0, daily = 0, saves = 0, msg = 0,
        seeds = 0;
    int nearest = NEVER, latest = NEVER, lastseed = NEVER, similar = 0, savepath = 0, anchor = 0,
        lastseedid = -1;
    float mass = 0, cross = 0, forward = 0, past = 0, local = 0, quick = 0, contact = 0, interest = 0;
    float weight = 0, trans = 0, strongest = 0, distinct = 0, vote = 0;
    int paths = 0, rank = 0, via = 0;
    float direct = 0, best = 0, via_msg = 0, close = 0, mutual = 0;
    float nextmass = 0, nextmsg = 0, nextbest = 0, score = 0;
};

struct Bridge {
    int pos, seed, id, peer;
};

struct PeerInfo {
    float mass = 0, acts = 0;
    int count = 0, last = -1;
};

struct Context {
    const Timeline& all;
    const Market& m;
    const Group& g;
    Search search;
    unsigned key;
    vector<int> slot, raw, choices, pool;
    vector<Intent> records;
    unordered_map<int, Geo> areas;
    unordered_map<int, int> peerid;
    vector<PeerInfo> peers;
    vector<Bridge> matches;
    vector<float> weights;
    unordered_set<int> excluded;
    Behavior person, cat;
    int after = 0, anchorpos = 0, began = 0, previous = 0, session = 0, common = 0, latest = 0;
    int revisits = 0, repeated = 0, newly = 0, total = 0, maxtime = 0, maxview = 0, peak = 0;
    float maxfocus = 0, avg_age = 0, avg_pop = 0, avg_exp = 0, volume = 0;

    Context(const Timeline& all, const Market& m)
        : all(all), m(m), g(m.g), search(g), key(Timeline::group(g.b.key.first, g.b.key.second)),
          slot(g.ads.size(), -1) {
        records.reserve(4000);
        peerid.reserve(2000);
    }

    Intent& get(int i) {
        if (slot[i] < 0) {
            slot[i] = records.size();
            records.emplace_back();
            raw.push_back(i);
        }
        return records[slot[i]];
    }

    void history(int ui) {
        auto& u = g.users[ui];
        auto& a = all.rows;
        int end = all.last(u.id, g.cut), start = end, begin = end;
        while (start > 0 && a[start - 1].user == u.id) --start;
        while (begin > start && a[begin].time - a[begin - 1].time <= 1800) --begin;
        began = g.cut - a[begin].time;
        previous = begin > start ? g.cut - a[begin - 1].time : NEVER;
        person = cat = Behavior{};
        excluded.clear();
        unordered_map<int, pair<int, int>> first;
        for (int j = start; j <= end; j++) {
            auto& v = a[j];
            int age = g.cut - v.time, t = v.type();
            int gap = j < end ? a[j + 1].time - v.time : NEVER;
            int prev = j > start ? v.time - a[j - 1].time : NEVER;
            int duration = gap > 600 ? 0 : gap;
            bool same = (v.key() >> 16) == (key >> 16);
            auto& f = first[v.id];
            if (!f.first) f.first = age;
            if (t == 1) f.second = -abs(f.second) - 1;
            if (t == 0) f.second += f.second < 0 ? -1 : 1;
            // Исключаем контакты до фильтра по категории. Объявление могло
            // сменить категорию с момента отправки сообщения.
            if (t == 2) excluded.insert(v.id);
            for (Behavior* b : {&person, &cat}) {
                if (b == &cat && !same) break;
                b->events++;
                b->last = age;
                b->hour += age <= 3600;
                b->recent += age <= DAY;
                b->session += j >= begin;
                if (!t) {
                    b->views++;
                    b->longview += duration >= 30;
                    b->shortview += gap <= 6;
                    b->duration += log1pf(duration);
                    b->returns += f.first - age > 1800;
                } else if (t == 1) {
                    b->fav++;
                    b->fday += age <= DAY;
                    b->lastfav = age;
                } else {
                    b->msg++;
                    b->mday += age <= DAY;
                    b->mhour += age <= 3600;
                    b->week += age <= 7 * DAY;
                    b->lastmsg = age;
                    b->fromfav += f.second < 0;
                    b->repeat += abs(f.second) > 1;
                    b->immediate += f.first - age <= 90;
                    b->late += f.first - age >= 1800;
                    b->delay += f.first - age >= 21600;
                    b->lag += log1pf(f.first - age);
                }
            }
            if (!same) continue;
            int i = m.codes.get(v.id);
            if (i < 0 || search.signals[i].self < 0) continue;
            auto& x = get(i);
            x.old = x.last;
            x.last = age;
            x.day += age <= DAY;
            x.hour += age <= 3600;
            x.session += j >= begin;
            x.ends += gap > 1800;
            x.batch += j < end && a[j + 1].id == v.id;
            if (!t) {
                x.count++;
                if (x.count == 1) x.firstdt = duration;
                x.fromsave += x.fav < NEVER;
                if (j + 1 < end && a[j + 1].id == v.id && a[j + 1].type() == 1)
                    duration = min(600, a[j + 2].time - v.time);
                x.total += duration;
                x.hold = duration;
                x.peak = max(x.peak, duration);
                x.sticky += duration >= 30;
                x.focus += log1pf(duration) / (1.f + age / float(DAY));
            } else if (t == 1) {
                x.fav = age;
                x.savedelay = f.first - age;
                x.beforefav = prev;
                x.afterfav = gap;
            }
        }
        int seq = 0, step = 0, favrank = 0;
        unordered_set<int> used;
        choices.clear();
        anchorpos = after = 0;
        for (int j = end; j >= start && end - j < 5000; j--) {
            auto& v = a[j];
            int age = g.cut - v.time;
            if (j < end && a[j + 1].time - v.time > 1800) step++;
            after += age < u.age;
            if ((v.key() >> 16) != (key >> 16)) continue;
            seq++;
            int i = m.codes.get(v.id);
            if (i >= 0 && search.signals[i].self >= 0) {
                auto& x = get(i);
                if (!x.pos) {
                    x.pos = end - j + 1;
                    x.seq = seq;
                    x.step = step;
                    x.prev = j == start ? NEVER : v.time - a[j - 1].time;
                    x.next = j == end ? NEVER : a[j + 1].time - v.time;
                }
                x.recent += age <= 21600;
                x.after += age < u.age;
                if (v.type() == 1 && !x.ordinal) x.ordinal = ++favrank;
                if (j < end && a[j + 1].id != v.id) x.switches++;
                if (!v.type() && j < end && a[j + 1].id == v.id && a[j + 1].type() == 1) x.saveafter++;
            }
            if (i == u.anchor && !anchorpos) anchorpos = seq;
            if (choices.size() < 64 && (choices.size() < 42 || v.type()) && used.insert(v.id).second)
                choices.push_back(j);
        }
        session = revisits = repeated = newly = total = maxtime = maxview = peak = 0;
        volume = maxfocus = avg_age = avg_pop = avg_exp = 0;
        areas.clear();
        float best = -1;
        for (int j = u.start; j < u.start + u.len; j++) {
            auto& x = g.h[j];
            auto& ad = g.ads[x.item];
            auto& z = get(x.item);
            int i = j - u.start;
            float w = (1 + 2 * x.fav() + 4 * x.wrote()) / (1.f + x.last / 86400.f) / (1.f + i * .06f);
            auto& p = areas[ad.loc];
            p.n++;
            p.mass += w;
            p.recent += i < 12;
            p.near += i < 3;
            p.session += z.session > 0;
            p.saves += x.fav();
            p.msg += x.wrote();
            p.daily += x.last <= DAY;
            p.latest = min(p.latest, x.last);
            volume += w;
            if (!i) latest = ad.loc;
            if (p.mass > best) {
                common = ad.loc;
                best = p.mass;
            }
            session += z.session > 0;
            newly += ad.oldest - x.first <= 3600;
            if (i < 20) {
                avg_age += log1pf(max(0, ad.oldest - x.first));
                avg_pop += log1pf(ad.viewers);
                avg_exp += log1pf(m.demand[x.item].exposure);
            }
            if (x.item == u.anchor || x.wrote() || !ad.active) continue;
            total += z.total;
            maxtime = max(maxtime, z.total);
            peak = max(peak, z.peak);
            maxview = max(maxview, x.views);
            maxfocus = max(maxfocus, z.focus);
            repeated += x.views > 1;
            revisits += x.visits > 1;
        }
        avg_age /= min(20, u.len);
        avg_pop /= min(20, u.len);
        avg_exp /= min(20, u.len);
    }

    // Переходы других покупателей между объявлениями из разных групп.
    void cross(int ui) {
        auto& u = g.users[ui];
        auto& a = all.rows;
        matches.clear();
        weights.clear();
        peers.clear();
        peerid.clear();
        int i = 0;
        for (int j : choices) {
            auto& seed = a[j];
            int bin = hash32(seed.id) & Timeline::mask;
            int age = g.cut - seed.time;
            float w = 1.f / (1.f + age / (3.f * DAY)) / (1 + .04f * i);
            if (seed.id == g.ads[u.anchor].id) w = 1.4f;
            w *= 1.f + .5f * seed.type();
            int used = 0, old = matches.size();
            for (int k = all.offsets[bin]; k < all.offsets[bin + 1] && used < 170; k++) {
                int p = all.links[k];
                auto& e = a[p];
                if (e.time >= g.cut || e.id != seed.id || e.user == u.id) continue;
                if (g.cut - e.time > 17 * DAY) break;
                auto [it, ok] = peerid.emplace(e.user, int(peers.size()));
                if (ok) peers.emplace_back();
                auto& peer = peers[it->second];
                if (peer.last == i) continue;
                peer.last = i;
                used++;
                matches.push_back({p, j, i, it->second});
            }
            w /= sqrtf(3.f + used);
            weights.push_back(w);
            for (int k = old; k < int(matches.size()); k++) {
                auto& p = matches[k];
                auto& e = a[p.pos];
                auto& v = peers[p.peer];
                v.count++;
                v.mass += w / (1 + (g.cut - e.time) / (7.f * DAY));
                v.acts += w * (seed.type() + e.type());
            }
            i++;
        }
        int radius = matches.size() > 2200 ? 18 : 32;
        for (auto& p : matches) {
            auto& root = a[p.pos];
            auto& seed = a[p.seed];
            auto& v = peers[p.peer];
            bool other = seed.key() != key;
            int l = p.pos, r = p.pos;
            while (l > 0 && p.pos - l < radius && a[l - 1].user == root.user &&
                   root.time - a[l - 1].time <= 3 * DAY)
                --l;
            while (r + 1 < int(a.size()) && r - p.pos < radius && a[r + 1].user == root.user &&
                   a[r + 1].time < g.cut && a[r + 1].time - root.time <= 3 * DAY)
                ++r;
            float w = weights[p.id] * (1 + .4f * root.type()) / sqrtf(5 + r - l) /
                      (1.f + (g.cut - root.time) / (8.f * DAY));
            float boost = 1 + min(4.f, v.mass + .25f * v.acts);
            for (int j = l; j <= r; j++) {
                auto& e = a[j];
                if (e.key() != key || e.id == seed.id) continue;
                int it = m.codes.get(e.id);
                if (it < 0 || it == u.anchor || !g.ads[it].active) continue;
                auto& z = get(it);
                int diff = e.time - root.time, dt = abs(diff), delta = abs(j - p.pos);
                bool msg = e.type() == 2;
                float val = w * boost / (.9f + delta * .1f) / (1.f + dt / 5000.f);
                z.n++;
                z.adj += delta == 1;
                z.outside += other;
                z.msg += msg;
                z.saves += e.type() == 1;
                z.latest = min(z.latest, g.cut - e.time);
                z.lastseed = min(z.lastseed, g.cut - seed.time);
                z.nearest = min(z.nearest, dt);
                z.support = max(z.support, v.count);
                z.savepath += seed.type() == 1;
                z.seeds += seed.type() == 2;
                z.anchor += seed.id == g.ads[u.anchor].id;
                z.similar += v.count > 1;
                z.weight += w;
                z.mass += val;
                z.cross += val * other;
                z.quick += val * (dt < 180);
                z.strongest = max(z.strongest, val);
                z.local = max(z.local, boost);
                z.contact += val * msg;
                z.interest += val * e.type();
                z.forward += val * (diff > 0);
                z.past += val * (diff < 0);
                if (z.lastseedid != p.id) {
                    z.lastseedid = p.id;
                    z.diverse++;
                    z.distinct += weights[p.id];
                }
                if (msg && diff > 0 && diff <= DAY) {
                    z.daily++;
                    z.fast += diff <= 3600;
                    z.trans += val;
                }
            }
        }
    }

    void walk(int ui) {
        auto& u = g.users[ui];
        auto pass = [&](int id, float prior, bool first) {
            auto& a = g.ads[id];
            float p = prior / powf(a.len + 2.f, .76f);
            for (int k = a.start; k < a.start + min(a.len, first ? 60 : 32); k++) {
                auto& root = g.h[g.edges[k]];
                if (root.user == ui) continue;
                auto& v = g.users[root.user];
                float factor = p * (1 + .8f * root.fav() + 1.7f * root.wrote()) /
                               (1 + root.last / (7.f * DAY)) / powf(v.len + .5f, .75f);
                int limit = min(v.len, first ? 40 : 18);
                for (int h = v.start; h < v.start + limit; h++) {
                    auto& x = g.h[h];
                    if (x.item == id || x.item == u.anchor || !g.ads[x.item].active) continue;
                    int dt = abs(x.last - root.last);
                    float val = factor * (.2f + .8f / (1 + dt / 3600.f)) *
                                (1 + .8f * x.fav() + 1.75f * x.wrote() + .3f * (x.visits > 1));
                    auto& z = get(x.item);
                    if (first) {
                        z.paths++;
                        z.direct += val;
                        z.best = max(z.best, val);
                        z.via_msg += val * x.wrote();
                        z.mutual += val * (root.wrote() && x.wrote());
                        z.close += val * (dt < 300);
                    } else {
                        z.via++;
                        z.nextmass += val;
                        z.nextmsg += val * x.wrote();
                        z.nextbest = max(z.nextbest, val);
                    }
                }
            }
        };
        int j = 0;
        for (int k : search.seeds) {
            auto& x = g.h[k];
            float w = (1.f + x.fav() + 2.f * x.wrote()) / (1 + x.last / (2.f * DAY)) / (1 + .1f * j++);
            pass(x.item, w, true);
        }
        vector<pair<float, int>> mid;
        for (int it : raw)
            if (get(it).paths && search.signals[it].self < 0 && g.ads[it].len > 1)
                mid.emplace_back(get(it).direct, it);
        int cap = min(int(mid.size()), 30);
        partial_sort(mid.begin(), mid.begin() + cap, mid.end(), greater<pair<float, int>>());
        for (int i = 0; i < cap; i++) pass(mid[i].second, mid[i].first, false);
    }

    void run(int ui) {
        for (int it : raw) slot[it] = -1;
        raw.clear();
        records.clear();
        pool.clear();
        search.run(ui);
        auto& u = g.users[ui];
        auto& a = g.ads[u.anchor];
        auto& pr = g.profiles.get(u.id);
        for (int it : search.ids) get(it);
        for (int it : m.top) get(it);
        history(ui);
        cross(ui);
        walk(ui);
        vector<pair<float, int>> more;
        for (int it : raw) {
            auto& s = search.signals[it];
            auto& ad = g.ads[it];
            if (!ad.active || it == u.anchor || excluded.count(ad.id) || (s.self >= 0 && g.h[s.self].wrote()))
                continue;
            auto& z = get(it);
            auto& area = areas[ad.loc];
            float geo = 1.f + .35f * (ad.loc == a.loc) + .45f * (ad.loc == pr.mode);
            z.vote = geo * (z.mass + .48f * z.interest + z.trans + .3f * z.cross + .08f * z.distinct) /
                     powf(5.f + ad.viewers, .37f);
            z.score = s.retrieval + 2.5f * z.vote + (s.self >= 0);
            area.vote += z.mass;
            pool.push_back(it);
        }
        auto cmp = [&](int i, int j) {
            return tie(get(i).score, g.ads[i].id) > tie(get(j).score, g.ads[j].id);
        };
        // К основному списку добавляем кандидатов по спросу и географии.
        // Отдельно возвращаем пропущенные позиции из первого этапа поиска.
        int n = min(350, int(pool.size()));
        partial_sort(pool.begin(), pool.begin() + n, pool.end(), cmp);
        for (int j = 0; j < n; j++) get(pool[j]).rank = j + 1;
        for (int j = n; j < int(pool.size()); j++) {
            int it = pool[j];
            auto& z = get(it);
            auto& ad = g.ads[it];
            auto& b = m.demand[it];
            auto& p = areas[ad.loc];
            float geo = 1 + (ad.loc == a.loc) + 1.2f * (ad.loc == common) + 1.5f * p.mass / max(.01f, volume);
            float v = (b.prior + .04f) * (1 + 10 * z.direct + 15 * z.nextmass + .6f * z.vote);
            if (search.signals[it].self >= 0) v += 5;
            more.emplace_back(v * geo, it);
        }
        pool.resize(n);
        n = min(75, int(more.size()));
        partial_sort(more.begin(), more.begin() + n, more.end(), greater<pair<float, int>>());
        for (int j = 0; j < n; j++) {
            int it = more[j].second;
            get(it).rank = 351 + j;
            pool.push_back(it);
        }
        for (int it : search.seen)
            if (!get(it).rank && !excluded.count(g.ads[it].id)) {
                get(it).rank = 426;
                pool.push_back(it);
            }
    }
};

#define V(name, expr) #name,
const vector<string> added = {
#include "advanced.inc"
};
#undef V

int width() {
    return names.size() + added.size();
}

void emit(Context& c, int ui, int i, float* row) {
    auto& g = c.g;
    auto& u = g.users[ui];
    auto& ad = g.ads[i];
    auto& a = g.ads[u.anchor];
    auto& pr = g.profiles.get(u.id);
    auto& v = c.search.seen;
    features(g, c.search, ui, i, find(v.begin(), v.end(), i) - v.begin() + 1, row);
    auto& z = c.get(i);
    auto& b = c.m.demand[i];
    auto& l = c.m.geo.at(ad.loc);
    auto& f = c.m.full;
    auto& p = c.areas.at(ad.loc);
    auto& r = c.person;
    auto& h = c.cat;
    static const Touch empty{-1, -1};
    int pos = c.search.signals[i].self;
    auto& x = pos < 0 ? empty : g.h[pos];
    float mean = frac(r.duration, r.views);
    int j = names.size();
#define V(name, expr) row[j++] = float(expr);
#include "advanced.inc"
#undef V
}

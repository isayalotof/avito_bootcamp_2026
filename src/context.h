#pragma once
#include "intent.h"
#include "traffic.h"

struct Own {
    int last = NEVER, fav = NEVER, msg = NEVER, before = NEVER, after = NEVER;
    int pos = 0, step = 0, hits = 0, views = 0, dt = 0, study = 0, repeat = 0;
    int nsave = 0, nmsg = 0, nextSave = NEVER, nextMsg = NEVER, live = 0, afterSave = 0;
    int sessions = 0, series = 0, previous = NEVER, browse = 0;
    float weight = 0, rare = 0, mass = 0;
};

struct Evidence {
    int peers = 0, shared = 0, multiple = 0, matched = 0, count = 0, adjacent = 0, saves = 0, contact = 0;
    int recent = NEVER, dt = NEVER, closest = NEVER, active = 0, shortest = NEVER;
    float common = 0, rare = 0, first = 0, second = 0, anchor = 0, speed = 0, after = 0, before = 0;
    float acted = 0, message = 0, direct = 0, fav = 0, actions = 0, serial = 0, interest = 0, reverse = 0;
    float maxsecond = 0, top = 0, prior = 0, now = 0, latest = 0, wide = 0, scale = 0, sharedmass = 0;
    float loyalty = 0, trust = 0, depth = 0, buyer = 0, conversion = 0, seek = 0, large = 0, affinity = 0;
    float silent = 0, highest = 0, fee = 0;
};

struct Journey {
    Context& c;
    const Group& g;
    const Timeline& all;
    const Traffic& traffic;
    unordered_map<int, Own> own;
    int first, last, uid, ui, local, views, actions, latest, distinct, sessionstart, days;
    float volume, depth, readtime, peak, topweight, seenValue, seenExposure;

    Journey(Context& c, const Traffic& tr) : c(c), g(c.g), all(c.all), traffic(tr) { own.reserve(900); }

    void init(int ii) {
        ui = ii;
        uid = g.users[ii].id;
        auto& a = all.rows;
        last = all.last(uid, g.cut);
        first = last;
        while (first > 0 && a[first - 1].user == uid && last - first < 6000) first--;
        own.clear();
        int seq = 0, save = NEVER, msg = NEVER, ns = 0, nm = 0, lastday = -1, ordinal = 0;
        volume = depth = readtime = peak = topweight = seenValue = seenExposure = 0;
        views = actions = local = distinct = days = 0;
        latest = NEVER;
        for (int k = last; k >= first; --k) {
            auto& x = a[k];
            int age = g.cut - x.time;
            if (k < last && a[k + 1].time - x.time > 1500) seq++;
            if (!seq) sessionstart = age;
            bool same = x.key() >> 16 == c.key >> 16;
            if (!same && !x.type() && last - k > 50) continue;
            auto [p, ok] = own.try_emplace(x.id);
            auto& t = p->second;
            if (ok) {
                t.pos = last - k;
                t.step = seq;
                t.last = age;
                t.nsave = ns;
                t.nmsg = nm;
                t.before = k == first ? NEVER : x.time - a[k - 1].time;
                t.after = k == last ? NEVER : a[k + 1].time - x.time;
                t.nextSave = save;
                t.nextMsg = msg;
                t.series = ordinal++;
            }
            if (t.previous == NEVER || age - t.previous > 1500) t.sessions++;
            t.previous = age;
            t.hits++;
            if (!x.type()) {
                int e = k + 1;
                while (e <= last && a[e].id == x.id && e - k < 7) ++e;
                int dt = e > last ? min(age, 90) : a[e].time - x.time;
                if (dt > 420) dt = 0;
                t.views++;
                t.dt += dt;
                t.study += dt > 12;
                t.browse += dt <= 5;
                t.live += e > last;
                views += same;
            } else if (x.type() == 1) {
                t.afterSave += t.views;
                t.fav = min(t.fav, age);
                ns++;
                save = age;
                actions++;
            } else {
                t.msg = min(t.msg, age);
                nm++;
                msg = age;
                actions++;
            }
            if (same) {
                if (age / DAY != lastday) {
                    days++;
                    lastday = age / DAY;
                }
                distinct += ok;
                local += x.key() == c.key;
                latest = min(latest, age);
            }
        }
        for (auto& [id, t] : own) {
            int it = c.m.codes.get(id);
            float demand = 1.f + .4f * (t.views > 1) + .25f * log1pf(t.dt / 8.f) + 1.5f * (t.fav < NEVER) +
                           2.7f * (t.msg < NEVER);
            float w =
                demand * expf(-.024f * min(160, t.series)) / (1 + t.last / (4.f * DAY)) / (1 + .22f * t.step);
            if (it < 0) w *= .48f;
            t.weight = w;
            t.rare = 1 / sqrtf(3.f + (it >= 0 ? g.ads[it].viewers : 18));
            volume += w;
            depth += w * t.rare;
            if (it >= 0) {
                seenValue += w * traffic.forecast[it];
                seenExposure += w;
                if (it == g.users[ui].anchor || t.msg < NEVER) continue;
                readtime += t.dt;
                peak = max(peak, float(t.dt));
                topweight = max(topweight, w);
            }
        }
    }

    Evidence assess(int it) const {
        Evidence b;
        auto& a = all.rows;
        auto& u = g.users[ui];
        auto& ad = g.ads[it];
        int bin = hash32(ad.id) & Timeline::mask;
        int visited[64], n = 0;
        for (int j = all.offsets[bin]; j < all.offsets[bin + 1] && n < 64; j++) {
            int k = all.links[j];
            auto& v = a[k];
            if (v.time >= g.cut || v.id != ad.id || v.user == uid) continue;
            if (g.cut - v.time > 22 * DAY) break;
            if (find(visited, visited + n, v.user) != visited + n) continue;
            visited[n++] = v.user;
            int hits = 0, count = 0, actions = 0, repeats = 0, unseen = 0;
            float aff = 0, similar = 0, mass = 0, engage = 0, lift = 0, tid = 0, former = 0, later = 0;
            int age = g.cut - v.time;
            float wt = (1.f + .7f * v.type()) / (1.f + age / float(5 * DAY));
            for (int s : {-1, 1})
                for (int p = k + s; p >= 0 && p < int(a.size()) && abs(p - k) <= 24; p += s) {
                    auto& x = a[p];
                    int dt = abs(v.time - x.time), step = abs(p - k);
                    if (x.user != v.user || x.time >= g.cut || dt > DAY) break;
                    if (x.id == ad.id) {
                        repeats += x.type() == 0;
                        continue;
                    }
                    count++;
                    float w = (1.f + .8f * x.type()) / (1.f + dt / 1800.f);
                    auto member = own.find(x.id);
                    if (member != own.end()) {
                        auto& t = member->second;
                        float path = w * t.weight * t.rare;
                        float value = path * wt / (.7f + .3f * step);
                        hits++;
                        actions += x.type() > 0;
                        aff += path;
                        mass += t.weight;
                        engage += w * (t.fav < NEVER || t.msg < NEVER);
                        b.count++;
                        b.adjacent += step == 1;
                        b.dt = min(b.dt, dt);
                        b.closest = min(b.closest, step);
                        b.recent = min(b.recent, age);
                        b.shortest = min(b.shortest, t.last);
                        b.rare += value * t.rare;
                        b.direct += value * (step <= 3);
                        b.top = max(b.top, value);
                        b.speed += value / (1 + dt / 360.f);
                        b.anchor += value * (x.id == g.ads[u.anchor].id);
                        b.actions += value * (t.fav < NEVER || t.msg < NEVER);
                        b.after += value * (s < 0);
                        b.before += value * (s > 0);
                        b.wide += value * (x.key() != c.key);
                        b.message += value * (v.type() == 2);
                        b.now += value * (t.step == 0);
                        b.latest += value / (1.f + age / 86400.f);
                        b.interest += value * v.type();
                        b.fav += value * (v.type() == 1);
                        b.serial += value * (s < 0 && v.type() == 2);
                        b.sharedmass += value;
                        if (s < 0)
                            former += w * t.weight;
                        else
                            later += w * t.weight;
                    } else {
                        int ih = c.m.codes.get(x.id);
                        if (ih >= 0 && c.slot[ih] >= 0) {
                            auto& z = c.records[c.slot[ih]];
                            float factor = w / sqrtf(g.ads[ih].viewers + 3.f);
                            similar += factor * (z.mass + .12f * z.distinct);
                            lift += factor * (z.direct + z.nextmass * 12);
                            tid += factor * (z.vote + z.contact) * (s < 0);
                            unseen += z.n > 0;
                        }
                    }
                }
            float scale = wt / sqrtf(3.f + count);
            b.peers++;
            b.shared += hits > 0;
            b.multiple += hits > 1;
            b.contact += v.type() == 2;
            b.saves += v.type() == 1;
            b.common += scale * mass;
            b.first += scale * aff;
            b.trust += scale * aff * (1 + min(hits, 6));
            b.second += scale * similar;
            b.maxsecond = max(b.maxsecond, scale * similar);
            b.large += scale * lift;
            b.affinity += scale * tid;
            b.highest = max(b.highest, aff * scale);
            b.silent += scale * unseen;
            b.seek += scale * actions;
            b.acted += scale * engage;
            b.buyer += scale * min(hits, 10);
            b.prior += scale * former;
            b.reverse += scale * later;
            b.loyalty += scale * repeats;
            b.scale += scale;
            b.depth += scale * similar * (hits > 0);
            b.fee += scale * similar * v.type();
        }
        return b;
    }
};

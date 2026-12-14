#pragma once
#include "blocks.h"

struct Signals {
    int recent[6] = {}, starts[6] = {}, contacts[6] = {}, fav[6] = {};
    int days = 0, hours = 0, newmsg = 0, late = 0, fast = 0, saved = 0, high = 0, low = 0, last = 0, ret = 0;
    int last_new = NEVER, previous = NEVER, first_action = NEVER, most = 0, paid = 0;
    float reach = 0, ev = 0, et = 0, em = 0, ef = 0, ed = 0, pm = 0, pf = 0, rate = 0, quality = 0;

    void add(const Touch& x, const User& u) {
        int windows[] = {900, 7200, 21600, DAY, 2 * DAY, 7 * DAY};
        for (int i = 0; i < 6; i++) {
            recent[i] += x.last <= windows[i];
            starts[i] += x.first <= windows[i];
            contacts[i] += x.msgage <= windows[i];
            fav[i] += x.favage <= windows[i];
        }
        days |= 1 << min((x.first - 1) / DAY, 29);
        if (x.first <= DAY) hours |= 1 << ((x.first - 1) / 3600);
        if (x.first < last_new) {
            previous = last_new;
            last_new = x.first;
        } else
            previous = min(previous, x.first);
        newmsg += x.wrote() && x.first - x.msgage <= 300;
        late += x.wrote() && x.first - x.msgage > 3600;
        fast += x.wrote() && x.first - x.msgage <= 60;
        saved += x.fav() && x.first - x.favage <= 180;
        paid += x.fav() && x.wrote();
        high += x.maxdwell >= 30 && x.maxdwell <= 300;
        low += x.maxdwell > 0 && x.maxdwell <= 5;
        last += x.dwell < 0;
        ret += x.visits > 1;
        most = max(most, x.views);
        first_action = min(first_action, min(x.msgage, x.favage));
        float a = 1.f / sqrtf(u.len + 1.f);
        reach += a;
        ev += a / (1.f + x.first / 21600.f);
        et += 1.f / (1.f + x.first / float(DAY));
        em += (u.msg - x.wrote() + .3f) / (u.len + 8.f);
        ef += (u.fav - x.fav() + .45f) / (u.len + 6.f);
        ed += log1pf(min(240, x.maxdwell));
        pm += a * x.wrote();
        pf += a * x.fav();
        rate += a * (u.views - x.views < 4);
        quality += a * (1.f + x.fav() + 4.f * x.wrote()) / (1.f + x.last / 86400.f);
    }
};

struct AreaStat {
    int n = 0, v = 0, f = 0, m = 0, msg = 0, unique = 0;

    void add(const Item& ad) {
        n++;
        v += ad.viewers;
        f += ad.fav;
        m += ad.msg;
        msg += ad.m24;
        unique += ad.h24;
    }
};

// Прогноз спроса считаем один раз на объявление для всех запросов группы.
struct Traffic {
    const Group& g;
    vector<Signals> s;
    vector<float> forecast;
    unordered_map<int, AreaStat> local;
    AreaStat total;

    Traffic(const Group& g) : g(g), s(g.ads.size()), forecast(g.ads.size(), -11.f) {
        for (auto& x : g.h) s[x.item].add(x, g.users[x.user]);
        for (auto& ad : g.ads)
            if (ad.viewers) {
                total.add(ad);
                local[ad.loc].add(ad);
            }
    }

    int features(int index, float* a) const {
        auto& v = g.ads[index];
        auto& p = s[index];
        int n = v.viewers, m = v.msg, f = v.fav;
        int k = 0;
        auto put = [&](float z) { a[k++] = z; };
        put(hash32(g.b.key.first) % 100000);
        put(hash32(g.b.key.second) % 100000);
        put(v.oldest);
        put(v.last);
        put(p.last_new);
        put(p.previous);
        put(v.msgage);
        put(v.favage);
        put(v.oldest - v.last);
        put(n);
        put(v.views);
        put(f);
        put(m);
        put(v.repeats);
        put(v.h1);
        put(v.h6);
        put(v.h24);
        put(v.h72);
        put(v.m72);
        put(v.f72);
        put(p.newmsg);
        put(p.late);
        put(p.fast);
        put(p.paid);
        put(p.saved);
        put(p.high);
        put(p.low);
        put(p.last);
        put(p.ret);
        put(p.most);
        put(p.first_action);
        put(__builtin_popcount(p.days));
        put(__builtin_popcount(p.hours));
        put(p.reach);
        put(p.ev);
        put(p.et);
        put(p.em);
        put(p.ef);
        put(p.pm);
        put(p.pf);
        put(p.rate);
        put(p.quality);
        put(p.reach / n);
        put(p.ed / n);
        put(p.last / float(n));
        put(p.ret / float(n));
        put(p.high / (n + .5f));
        put(p.low / (n + .5f));
        put((m + .25f) / (n + 6.f));
        put((m + .3f) / (p.em + .35f));
        put((f + .5f) / (p.ef + .4f));
        put((f + .3f) / (n + 4.f));
        put((p.fast + .15f) / (m + .6f));
        put((p.late + .1f) / (m + .7f));
        put((v.m24 + .1f) / (p.starts[3] + 4.f));
        put((v.f24 + .3f) / (p.starts[3] + 4.f));
        put((n + .1f) / (v.oldest + 7200.f));
        put((p.starts[3] + .1f) / (min(v.oldest, DAY) + 600.f));
        put((v.last + 60.f) / (v.oldest + 90.f));
        put((p.last_new + 60.f) / (p.previous + 90.f));
        put(v.oldest % DAY);
        put(v.oldest / DAY);
        for (auto arr : {p.recent, p.starts, p.contacts, p.fav})
            for (int i = 0; i < 6; i++) put(arr[i]);
        for (int i = 0; i < 5; i++) {
            put((p.starts[i] + .1f) / (p.starts[i + 1] + 1.f));
            put(p.starts[i + 1] - p.starts[i]);
        }
        for (auto& b : {total, local.at(v.loc)}) {
            put(b.n);
            put(b.v);
            put(b.unique);
            put(b.v / (b.n + .1f));
            put((b.m + .3f) / (b.v + 3.f));
            put((b.f + .4f) / (b.v + 5.f));
            put((b.msg + .3f) / (b.unique + 10.f));
            put((n + .1f) / (b.v + 5.f));
            put((m + .4f) / (b.m + .8f));
            put((v.h24 + .5f) / (b.unique + 5.f));
        }
        return k;
    }

    void predict(const Model& model, int width) {
        vector<int> ix;
        vector<float> x(256 * width);
        double scores[256];
        auto flush = [&]() {
            model.predict_batch(x.data(), ix.size(), width, scores);
            for (int h = 0; h < int(ix.size()); h++) forecast[ix[h]] = scores[h];
            ix.clear();
        };
        for (int i = 0; i < int(g.ads.size()); i++) {
            if (!g.ads[i].viewers || !g.ads[i].active) continue;
            if (features(i, x.data() + ix.size() * width) != width)
                throw runtime_error("Неверное число признаков спроса");
            ix.push_back(i);
            if (ix.size() == 256) flush();
        }
        if (ix.size()) flush();
    }
};

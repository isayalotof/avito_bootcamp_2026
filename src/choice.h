#pragma once
#include "context.h"

struct Models {
    Model seen, fresh, fresh2, rank;

    Models(const string& path) {
        seen.read(path + "/seen.txt", width());
        fresh.read(path + "/fresh.txt", width());
        fresh2.read(path + "/fresh2.txt", width());
        rank.read(path + "/rank.txt", width());
    }
};

#define P(name, expr) #name,
const vector<string> extra = {
#include "follow.inc"
};
#undef P
constexpr int limit = 72;

struct Stage {
    Model seen, fresh, traffic;
    vector<int> ids;
    vector<string> vars;
    int dim;

    Stage(string dir, string root) {
        seen.read(dir + "/seen.txt", width());
        fresh.read(dir + "/fresh2.txt", width());
        int nt;
        ifstream f(dir + "/traffic.txt");
        f >> nt >> dim;
        if (!f || dim != 116) throw runtime_error("Не удалось прочитать модель спроса");
        traffic.read(dir + "/traffic.txt", dim);
        vector<string> orig = names;
        orig.insert(orig.end(), added.begin(), added.end());
        ifstream in(root + "/retain.txt");
        string k;
        while (in >> k) {
            auto it = find(orig.begin(), orig.end(), k);
            if (it == orig.end()) throw runtime_error("Неизвестный признак " + k);
            ids.push_back(it - orig.begin());
            vars.push_back(k);
        }
        if (ids.size() != 136) throw runtime_error("Неверный список признаков в src/retain.txt");
        vars.insert(vars.end(), extra.begin(), extra.end());
    }
};

struct Short {
    int it, id, loc, seen, order, source, row;
    float score;
};

struct Cascade {
    Context& c;
    const Group& g;
    const Market& m;
    Traffic tr;
    Journey s;
    const Stage& model;
    vector<float> x, rows;
    vector<Short> selected;
    vector<int> global, pos;
    unordered_map<int, vector<int>> local;
    int d;

    Cascade(Context& c, const Stage& model) : c(c), g(c.g), m(c.m), tr(g), s(c, tr), model(model) {
        d = model.vars.size();
        x.resize(660 * width());
        rows.resize(limit * d);
        tr.predict(model.traffic, model.dim);
        for (int it = 0; it < int(g.ads.size()); it++) {
            auto& ad = g.ads[it];
            if (ad.active && ad.viewers) {
                global.push_back(it);
                local[ad.loc].push_back(it);
            }
        }
        auto best = [&](vector<int>& v, int count) {
            count = min<int>(v.size(), count);
            partial_sort(v.begin(), v.begin() + count, v.end(), [&](int i, int j) {
                return tie(tr.forecast[i], g.ads[i].id) > tie(tr.forecast[j], g.ads[j].id);
            });
            v.resize(count);
        };
        best(global, 60);
        for (auto& [loc, v] : local) best(v, 40);
    }

    void run(int ui) {
        auto& u = g.users[ui];
        c.run(ui);
        s.init(ui);
        int orig = c.pool.size();
        auto append = [&](const vector<int>& v, int cap) {
            for (int it : v) {
                auto& ad = g.ads[it];
                if (it == u.anchor || c.excluded.count(ad.id) || c.get(it).rank) continue;
                c.pool.push_back(it);
                c.get(it).rank = 427 + c.pool.size() - orig;
                c.areas.try_emplace(ad.loc);
                if (--cap == 0) break;
            }
        };
        append(global, 30);
        append(local[g.ads[u.anchor].loc], 24);
        append(local[c.common], 20);
        int n = c.pool.size(), count = 0;
        assert(n <= 660);
        pos.clear();
        for (int seen : {1, 0})
            for (int j = 0; j < n; j++)
                if ((c.search.signals[c.pool[j]].self >= 0) == seen) pos.push_back(j);
        double values[660];
        for (int j = 0; j < n; j++) {
            emit(c, ui, c.pool[pos[j]], x.data() + j * width());
            count += int(x[j * width() + 2]);
        }
        // Для знакомых и новых объявлений обучены разные деревья.
        model.seen.predict_batch(x.data(), count, width(), values);
        model.fresh.predict_batch(x.data() + count * width(), n - count, width(), values + count);
        selected.clear();
        float top[2] = {-30, -30}, best = -30;
        for (int j = 0; j < n; j++) {
            int it = c.pool[pos[j]], seen = j < count;
            auto& a = g.ads[it];
            float value = values[j];
            top[seen] = max(top[seen], value);
            best = max(best, value);
            selected.push_back({it, a.id, a.loc, seen, 0, int(pos[j] >= orig), j, value});
        }
        int take = min(limit, n);
        partial_sort(selected.begin(), selected.begin() + take, selected.end(),
                     [](auto& a, auto& b) { return tie(a.score, a.id) > tie(b.score, b.id); });
        selected.resize(take);
        if (!take) return;
        float weight[2] = {}, sum = 0, three = 0, highest = -100;
        int counts[2] = {};
        unordered_map<int, float> locale;
        for (int j = 0; j < take; j++) {
            auto& q = selected[j];
            float w = expf(q.score - best);
            weight[q.seen] += w;
            sum += w;
            three += w * (j < 3);
            locale[q.loc] += w;
            q.order = ++counts[q.seen];
            highest = max(highest, tr.forecast[q.it]);
        }
        float market = 0;
        for (auto& q : selected) market += expf(tr.forecast[q.it] - highest);
        float floor = selected.back().score;
        static const Own empty{};
        for (int rank = 0; rank < take; rank++) {
            auto& q = selected[rank];
            auto& ad = g.ads[q.it];
            auto& z = c.get(q.it);
            auto t = s.assess(q.it);
            float nxt = rank + 1 < take ? selected[rank + 1].score : floor;
            auto ptr = s.own.find(q.id);
            const auto& own = ptr == s.own.end() ? empty : ptr->second;
            float v = tr.forecast[q.it];
            int marketRank = 1;
            for (auto& other : selected) marketRank += tr.forecast[other.it] > v;
            float* row = rows.data() + rank * d;
            int j = 0;
            for (int k : model.ids) row[j++] = x[q.row * width() + k];
#define P(name, expr) row[j++] = float(expr);
#include "follow.inc"
#undef P
            assert(j == d);
            for (int h = 0; h < d; h++) assert(isfinite(row[h]));
        }
    }

    void baseline(const Models& base, double* result) {
        int n = selected.size(), count = 0;
        vector<float> a(n * width());
        int p[limit];
        for (int t : {1, 0})
            for (int j = 0; j < n; j++)
                if (selected[j].seen == t) {
                    int it = selected[j].row;
                    copy_n(x.data() + it * width(), width(), a.data() + count * width());
                    p[count++] = j;
                }
        if (!n) return;
        count = 0;
        for (auto& q : selected) count += q.seen;
        double e[limit], r[limit], other[limit];
        base.seen.predict_batch(a.data(), count, width(), e);
        base.fresh.predict_batch(a.data() + count * width(), n - count, width(), e + count);
        base.fresh2.predict_batch(a.data() + count * width(), n - count, width(), other + count);
        base.rank.predict_batch(a.data(), n, width(), r);
        for (int j = 0; j < n; j++) {
            float m = float(e[j]);
            if (j >= count) m = .5 * (double(m) + double(float(other[j])));
            result[p[j]] = .75 * m + .25 * float(r[j]);
        }
    }
};

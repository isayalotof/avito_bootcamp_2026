#pragma once
#include "choice.h"

constexpr int maxk = 108, nf = 64;
using Features = array<_Float16, nf>;
using Row = array<float, maxk>;
using Matrix = array<Row, maxk>;

struct SignalRow {
    float obs = 0, interest = 0, contact = 0, agreement = 0, hour = 0, day = 0, active = 0, shortlist = 0;
    float last = 0, first = 0, after = 0, next = 0, selective = 0, anchor = 0, effective = 0;
    float lift = 0, activeLift = 0, maxLift = 0, best = 0, explain = 0, returns = 0, stop = 0;
};

struct GraphEdge {
    int item, edge, prev;
    float w;
};

struct Kernel {
    const Group& g;
    vector<int> head, selected;
    vector<GraphEdge> events;
    Matrix K, D, R;

    Kernel(const Group& g) : g(g), head(g.users.size(), -1), selected(g.ads.size(), -1) {}

    // Обратная матрица нужна для оценки связи с учётом остальных объявлений.
    void invert(int n) {
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) R[i][j] = float(i == j);
            D[i][i] += .4f;
        }
        for (int j = 0; j < n; j++) {
            float s = 1.f / D[j][j];
            for (int i = 0; i < n; i++) {
                D[j][i] *= s;
                R[j][i] *= s;
            }
            for (int h = 0; h < n; h++)
                if (h != j) {
                    float w = D[h][j];
                    if (w == 0) continue;
#pragma omp simd
                    for (int i = 0; i < n; i++) {
                        D[h][i] -= w * D[j][i];
                        R[h][i] -= w * R[j][i];
                    }
                }
        }
    }

    void build(int ui, int n, const vector<Short>& candidates, Features* out) {
        auto& u = g.users[ui];
        vector<int> items;
        auto add = [&](int i) {
            if (selected[i] < 0 && items.size() < maxk) {
                selected[i] = items.size();
                items.push_back(i);
            }
        };
        for (int j = 0; j < n; j++) {
            add(candidates[j].it);
        }
        assert(int(items.size()) == n);
        add(u.anchor);
        for (int j = 0; j < u.len && items.size() < maxk; j++) {
            auto& q = g.h[u.start + j];
            if (j < 18 || q.wrote() || q.fav() || q.visits > 1) add(q.item);
        }
        int l = items.size();
        for (int j = 0; j < l; j++) fill(K[j].begin(), K[j].begin() + l, 0.f);
        Row p{}, pay{}, recent{}, raw{}, mass{}, seed{};
        float total = 0;
        int anchor = selected[u.anchor];
        for (int j = 0; j < u.len; j++) {
            auto& q = g.h[u.start + j];
            int it = selected[q.item];
            if (it < 0) continue;
            float w = 1.f / (1 + j * .04f) / (1 + q.last / float(5 * DAY));
            pay[it] = w * (q.fav() + 2 * q.wrote() + .3f * (q.visits > 1));
            recent[it] = w * (j < 6);
            p[it] = w + .8f * pay[it];
            seed[it] = 1;
            total += p[it];
        }
        SignalRow sig[maxk];
        vector<int> touched;
        events.clear();
        for (int j = 0; j < l; j++) {
            auto& a = g.ads[items[j]];
            for (int k = 0; k < a.viewers; k++) {
                int pos = g.edges[a.start + k];
                auto& x = g.h[pos];
                int vi = x.user;
                // Собственные просмотры не должны усиливать связь через общую аудиторию.
                if (vi == ui) continue;
                auto& v = g.users[vi];
                float time = 1.f / (1 + x.last / float(10 * DAY));
                float scale = sqrtf(8.f / (10 + v.len));
                float w = (1 + .4f * x.fav() + .85f * x.wrote() + .2f * (x.visits > 1)) * time * scale;
                if (head[vi] < 0) touched.push_back(vi);
                int prev = head[vi];
                events.push_back({j, pos, prev, w});
                head[vi] = int(events.size()) - 1;
                mass[j] += w * w;
                raw[j]++;
            }
        }
        for (int vi : touched) {
            int start = head[vi];
            head[vi] = -1;
            auto& v = g.users[vi];
            float match = 0, known = 0, cont = 0, seen = 0, purchases = 0;
            for (int i = start; i >= 0; i = events[i].prev) {
                auto [j, t, prev, w] = events[i];
                match += w * p[j];
                known += p[j];
                cont += w * pay[j];
                seen += seed[j];
                purchases += g.h[t].wrote();
                for (int h = prev; h >= 0; h = events[h].prev) {
                    auto& z = events[h];
                    K[j][z.item] += z.w * w;
                }
            }
            for (int i = start; i >= 0; i = events[i].prev) {
                auto [j, t, prev, w] = events[i];
                if (j >= n) continue;
                auto& x = g.h[t];
                auto& s = sig[j];
                float sim = max(.0f, match - w * p[j]);
                float cover = (known - p[j]) / (.5f + total - p[j]);
                float vote = sim * cover * w;
                float high = (seen - seed[j]) / (v.len + 4.f);
                float recentWeight = (x.last < DAY ? 1.f : .0f);
                float lateWeight = (x.last < u.age ? 1.f : .0f);
                s.obs += vote;
                s.agreement += vote * vote;
                s.interest += vote * x.fav();
                s.contact += vote * x.wrote();
                s.activeLift += vote * lateWeight;
                s.hour += w * (x.last <= 3600);
                s.day += w * recentWeight;
                s.active += w * lateWeight;
                s.shortlist += w * high * (seen - seed[j]);
                s.last += w * (t == v.start);
                s.first += w * (t == v.start + v.len - 1);
                s.after += w * (t != v.start && x.last - g.h[t - 1].last < 600);
                s.next += w * (t != v.start + v.len - 1 && g.h[t + 1].last - x.last < 600);
                s.selective += w * x.wrote() / (.5f + purchases);
                s.anchor += w * (v.anchor == items[j]);
                s.effective += w;
                s.lift += w * (cont - w * pay[j]);
                s.maxLift = max(s.maxLift, high);
                s.best = max(s.best, vote);
                s.explain += vote * (v.len - seen);
                s.returns += vote * (x.visits > 1);
                s.stop += vote * (t == v.start);
            }
        }
        Row scale{};
        for (int j = 0; j < l; j++) scale[j] = 1.f / sqrtf(mass[j] + .45f);
        for (int j = 0; j < l; j++) {
            D[j][j] = K[j][j] = mass[j] * scale[j] * scale[j];
            for (int k = 0; k < j; k++) {
                float x = (K[j][k] + K[k][j]) * scale[j] * scale[k];
                D[j][k] = D[k][j] = K[j][k] = K[k][j] = x;
            }
        }
        invert(l);
        for (int j = 0; j < n; j++) {
            int nn = 0;
            auto f = [&](float v) {
                assert(isfinite(v) && nn < nf);
                out[j][nn++] = (_Float16)clamp(v, -65000.f, 65000.f);
            };
            const auto& s = sig[j];
            f(s.obs);
            f(s.agreement);
            f(s.interest);
            f(s.contact);
            f(s.activeLift);
            f(s.hour);
            f(s.day);
            f(s.active);
            f(s.shortlist);
            f(s.last);
            f(s.first);
            f(s.after);
            f(s.next);
            f(s.selective);
            f(s.anchor);
            f(s.effective);
            f(s.lift);
            f(s.maxLift);
            f(s.best);
            f(s.explain);
            f(s.returns);
            f(s.stop);
            float eff = s.effective + .15f;
            f(s.obs / eff);
            f(s.shortlist / eff);
            f(s.active / eff);
            f(s.last / eff);
            f(s.first / eff);
            f(s.after / eff);
            f(s.next / eff);
            f(s.selective / eff);
            f(s.anchor / eff);
            f(s.lift / eff);
            f(eff / (raw[j] + .5f));
            f(s.obs / (s.day + .2f));
            f(s.activeLift / (s.active + .1f));
            f(mass[j]);
            f(R[j][j]);
            f(K[j][j] + .4f - 1.f / R[j][j]);
            for (int t = 0; t < 2; t++) {
                float sum = 0, all = 0, hot = 0, peak = 0, liked = 0, cold = 0, norm = 0, largest = 0,
                      reach = 0;
                for (int i = 0; i < l; i++)
                    if (i != j) {
                        float v = t ? -R[j][i] / R[j][j] : K[j][i];
                        sum += p[i] * v;
                        all += v;
                        hot += recent[i] * v;
                        peak = max(peak, v * p[i]);
                        liked += pay[i] * v;
                        cold += v * (1 - seed[i]);
                        norm += v * v;
                        largest = max(largest, v);
                        reach += v * seed[i];
                    }
                f(sum);
                f(all);
                f(hot);
                f(peak);
                f(liked);
                f(cold);
                f(norm);
                f(largest);
                f(reach);
                f(t ? -R[j][anchor] / R[j][j] : K[j][anchor]);
                f(sum / (.1f + all));
                f(sum / (.1f + total - p[j]));
                f(sum * sqrtf(mass[j] + .01f));
            }
            assert(nn == nf);
        }
        for (int j : items) selected[j] = -1;
    }
};

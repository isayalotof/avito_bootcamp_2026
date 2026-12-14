#pragma once
#include "search.h"

// Один список задаёт и имена, и порядок признаков. Деревья хранят индексы
// столбцов, поэтому менять порядок в .inc без переобучения нельзя.
#define F(name, expr) #name,
static const vector<string> names = {
#include "variables.inc"
};
#undef F

inline void features(const Group& g, const Search& search, int ui, int it, int rank, float* row) {
    const auto& u = g.users[ui];
    const auto& ad = g.ads[it];
    const auto& a = g.ads[u.anchor];
    const auto& pr = g.profiles.get(u.id);
    const auto place = g.profiles.place(pr, ad.loc);
    const auto& s = search.signals[it];
    static const Touch empty{-1, -1};
    const auto& x = s.self < 0 ? empty : g.h[s.self];
    int i = 0;
#define F(name, expr) row[i++] = float(expr);
#include "variables.inc"
#undef F
}

struct Node {
    int col, left, right;
    double value;
};

struct Model {
    vector<vector<Node>> trees;
    double offset = 0;

    void read(string filename, int d) {
        ifstream file(filename);
        int nt, nf;
        if (!(file >> nt >> nf >> offset) || nf != d) throw runtime_error("Ошибка чтения модели " + filename);
        trees.resize(nt);
        for (auto& tree : trees) {
            int n;
            file >> n;
            tree.resize(n);
            for (Node& x : tree) file >> x.col >> x.left >> x.right >> x.value;
        }
        if (!file) throw runtime_error("Ошибка чтения модели " + filename);
    }

    void predict_batch(const float* x, int n, int stride, double* score) const {
        fill(score, score + n, offset);
        for (const auto& tree : trees) {
            for (int j = 0; j < n; j++) {
                const float* r = x + j * stride;
                int i = 0;
                while (tree[i].col >= 0) {
                    auto& t = tree[i];
                    i = (r[t.col] <= t.value) ? t.left : t.right;
                }
                score[j] += tree[i].value;
            }
        }
    }
};

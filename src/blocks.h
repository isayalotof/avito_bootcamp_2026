#pragma once
#include "model.h"

vector<Block> read_blocks(const Input<Event>& file) {
    map<Key, int> ix;
    vector<Block> blocks;
    ifstream f("work/groups.txt");
    int m, r, n;
    size_t cursor = 0;
    while (f >> m >> r >> n) {
        ix[{m, r}] = blocks.size();
        Block b;
        b.key = {m, r};
        b.begin = file.data + cursor;
        b.n = n;
        blocks.push_back(move(b));
        cursor += n;
    }
    assert(cursor == file.n);
    Input<int> id("catalog_item_id"), cm("catalog_microcat_id"), cr("catalog_region_id"),
        cl("catalog_location_id");
    string src = "query_";
    Input<int> u(src + "user_id"), v(src + "anchor_item_id"), t(src + "anchor_view_offset_us");
    Index q(v.n);
    for (size_t i = 0; i < v.n; i++) q[v[i]] = 0;
    for (size_t i = 0; i < id.n; i++) {
        if (cr[i] == NIL) continue;
        auto it = ix.find({cm[i], cr[i]});
        if (it == ix.end()) continue;
        int b = it->second;
        blocks[b].ads.push_back({id[i], cl[i]});
        if (q.get(id[i]) >= 0) q[id[i]] = b + 1;
    }
    for (size_t i = 0; i < v.n; i++) {
        int bi = q.get(v[i]) - 1;
        assert(bi >= 0);
        blocks[bi].requests.push_back({u[i], v[i], t[i], int(i)});
    }
    for (auto& b : blocks)
        sort(b.requests.begin(), b.requests.end(), [](auto& x, auto& y) { return x.user < y.user; });
    return blocks;
}

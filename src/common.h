#pragma once
#include <bits/stdc++.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <omp.h>
using namespace std;

const int DAY = 86400, NIL = INT_MIN;
using Key = pair<int, int>;

struct Event {
    int user, id, time, loc, type;
};

struct Ad {
    int id, loc;
};

struct Request {
    int user, anchor, time, row;
};

// Столбцы истории читаются через mmap, без полной копии в памяти.
template <class T> struct Input {
    size_t n;
    const T* data;

    Input(string name) {
        int fd = open(("work/" + name + ".bin").c_str(), O_RDONLY);
        if (fd < 0) throw runtime_error("Нет файла " + name);
        size_t bytes = lseek(fd, 0, SEEK_END);
        assert(bytes && bytes % sizeof(T) == 0);
        n = bytes / sizeof(T);
        data = (const T*)mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        assert(data != MAP_FAILED);
        close(fd);
    }

    const T& operator[](size_t i) const { return data[i]; }

    ~Input() { munmap((void*)data, n * sizeof(T)); }
};

inline uint32_t hash32(uint32_t v) {
    v ^= v >> 16;
    v *= 0x7feb352d;
    v ^= v >> 15;
    v *= 0x846ca68b;
    return v ^ (v >> 16);
}

struct Index {
    vector<pair<int, int>> table;
    size_t mask;

    Index(size_t n) {
        size_t cap = 128;
        while (cap < n * 1.5) cap *= 2;
        mask = cap - 1;
        table.resize(cap, {0, -1});
    }

    int& operator[](int x) {
        size_t i = hash32(x) & mask;
        while (table[i].second != -1 && table[i].first != x) i = (i + 1) & mask;
        table[i].first = x;
        return table[i].second;
    }

    int get(int x) const {
        size_t i = hash32(x) & mask;
        while (table[i].second != -1 && table[i].first != x) i = (i + 1) & mask;
        return table[i].second;
    }
};

struct Profile {
    int user, n, recent, fav, msg, revisits, locations, last, mode, loc_start;
};

struct Place {
    int loc, n, recent, fav, msg, last;
};

struct Profiles {
    Input<Profile> p;
    Input<Place> places;
    Index index;

    Profiles() : p("users"), places("places"), index(p.n) {
        for (size_t j = 0; j < p.n; j++) index[p[j].user] = j;
    }

    const Profile& get(int uid) const {
        int j = index.get(uid);
        assert(j >= 0);
        return p[j];
    }

    Place place(const Profile& a, int loc) const {
        for (int j = a.loc_start; j < a.loc_start + a.locations; j++)
            if (places[j].loc == loc) return places[j];
        return {loc, 0, 0, 0, 0, 30 * DAY};
    }
};

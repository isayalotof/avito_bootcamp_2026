#include "graph.h"

// Формат пакета читает batches() в predict.py. Потоки заканчивают работу
// в разном порядке, поэтому передаём номер исходной строки вместе с длиной списка.
struct Batch {
    vector<array<int, 2>> requests;
    vector<int> ids;
    vector<double> scores;
    vector<_Float16> values;
    vector<Features> graph;

    template <class T> void send(vector<T>& v) {
        cout.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
        v.clear();
    }

    void flush() {
        if (requests.empty()) return;
        array<int, 2> size = {int(requests.size()), int(ids.size())};
        // Заголовок и все массивы одного пакета должны идти подряд в stdout.
#pragma omp critical(output)
        {
            cout.write(reinterpret_cast<const char*>(size.data()), sizeof(size));
            send(requests);
            send(ids);
            send(scores);
            send(values);
            send(graph);
        }
    }

    void add(int ui, Cascade& c, Kernel& kernel, const Models& ranker) {
        c.run(ui);
        int n = c.selected.size();
        size_t offset = ids.size();
        requests.push_back({c.g.users[ui].row, n});
        if (n) {
            for (auto& x : c.selected) ids.push_back(x.id);
            scores.resize(offset + n);
            c.baseline(ranker, scores.data() + offset);
            graph.resize(offset + n);
            kernel.build(ui, n, c.selected, graph.data() + offset);
            for (int i = 0; i < c.d * n; ++i) {
                float x = c.rows[i];
                values.push_back((_Float16)copysignf(log1pf(abs(x)), x));
            }
        }
        if (requests.size() == 128) flush();
    }
};

int main() {
    ios::sync_with_stdio(false);
    Stage retrieval("models/retrieval", "src");
    Models ranker("models/rank");
    for (const auto& name : retrieval.vars) cout << name << ' ';
    cout << '\n';

    Timeline timeline;
    Input<Event> history("groups");
    auto blocks = read_blocks(history);
    Profiles profiles;
#pragma omp parallel
    {
        Batch batch;
#pragma omp for schedule(dynamic)
        for (int i = 0; i < int(blocks.size()); ++i) {
            auto& b = blocks[i];
            if (b.requests.empty()) continue;
            Group group(b, profiles);
            group.build();
            Market market(group);
            Context ctx(timeline, market);
            Cascade cascade(ctx, retrieval);
            Kernel kernel(group);
            for (int ui : group.queries) batch.add(ui, cascade, kernel, ranker);
        }
        batch.flush();
    }
    return cout.flush() ? 0 : 1;
}

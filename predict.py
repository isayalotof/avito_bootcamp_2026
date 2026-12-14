import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.special import expit

from prepare import encode

RELATIVE = """
saved viewed visits position last_seen favorite_age relative_views last_event
age pop_rank loc_share loc_rank global_rank cat_rank gap_before gap_next
self_total self_max self_sum_ratio self_focus_ratio self_session self_previous
adv_strength adv_relative adv_sessions adv_linger adv_study_rate adv_estimated
views cross_msg cross_match cross_distinct cross_support cross_total cross_step
seq_mass seq_share seq_adjacent seq_best seq_transition seq_interest seq_region
ctx_sim ctx_coverage ctx_distinct_fraction ctx_adjust ctx_norm ctx_peers ctx_shared
walk walk_two demand_forecast demand_grow demand_relative demand_recent demand_seeds
demand_trend demand_per_exp demand_user demand_prev demand_saved pre_score
""".split()
EXCLUDE = """
pre_family pre_order pre_count pre_own pre_other pre_to_floor pre_next pre_proportion
pre_gap pre_first pre_region pre_three pre_dominance cat_id_hash adv_rank adv_msg_gap
adv_save_gap adv_around adv_silence global_steps seq_time seq_latest adv_dt
""".split()


def softmax(z, start, group):
    p = np.exp(z - np.maximum.reduceat(z, start)[group])
    return p / np.add.reduceat(p, start)[group]


def load_model(name):
    with np.load(f"models/{name}.npz") as data:
        return [data[k] for k in data.files]


def forward(net, x, prior, start, group):
    w, b, g, c, out, skip, linear, median, scale, center, dev = net
    x = x - median
    x /= scale
    np.arcsinh(x, out=x)
    x -= center
    x /= dev
    np.clip(x, -4, 4, out=x)
    p = softmax(prior, start, group)
    z = x @ w + b
    h = z * expit(z)
    # Контекст запроса — взвешенное среднее по его кандидатам.
    ctx = np.add.reduceat(h * p[:, None], start, axis=0)[group]
    v = np.concatenate([h, h - ctx, h * ctx], axis=1) @ g + c
    scores = (v * expit(v)) @ out + h @ skip + x @ linear
    # Первый выход сети отвечает за сообщение. Сеть корректирует оценку отбора.
    return (scores[:, 0] + prior).astype("f8")


class Ranker:
    def __init__(self, names):
        self.width = len(names)
        self.keys = [names.index(name) for name in RELATIVE]
        self.base = [i for i, name in enumerate(names) if name not in EXCLUDE]
        self.score = names.index("pre_score")
        self.nets = load_model("net1"), load_model("net2")

    def rank(self, batch, result):
        meta, ids, scores, values, graph = batch
        rows, sizes = meta.T
        result[rows, 0] = np.minimum(10, sizes)
        if not len(ids):
            return
        rows, sizes = meta[sizes > 0].T
        start = sizes.cumsum() - sizes
        group = np.repeat(np.arange(len(sizes), dtype="i4"), sizes)
        a = values.astype("f4")
        z = a[:, self.score]
        # В C++ перед записью в float16 применили знаковый log1p.
        prior = np.copysign(np.expm1(np.abs(z)), z)
        p = softmax(prior * 0.75, start, group)
        u = a[:, self.keys].copy()
        mean = np.add.reduceat(u * p[:, None], start, axis=0)
        var = np.add.reduceat(u * u * p[:, None], start, axis=0) - mean * mean
        # Нормируем внутри запроса. Нижняя граница дисперсии ограничивает
        # влияние малых различий у почти одинаковых кандидатов.
        relative = (u - mean[group]) / np.sqrt(np.maximum(0.06, var[group]))
        x = np.concatenate([a[:, self.base], relative, np.arcsinh(graph.astype("f4"))], axis=1)

        final = 0.2 * scores
        for net in self.nets:
            final += 0.4 * forward(net, x, prior, start, group)
        if not np.isfinite(final).all():
            raise ValueError("Некорректная оценка модели")
        # В коротких списках заполняем пустые позиции фиктивным индексом.
        pos = np.arange(max(10, sizes.max()))
        grid = np.where(pos < sizes[:, None], start[:, None] + pos, len(ids))
        order = np.argsort(-np.r_[final, -np.inf][grid], axis=1, kind="stable")[:, :10]
        top = np.take_along_axis(grid, order, axis=1)
        result[rows, 1:] = np.r_[ids, 0][top]


def batches(stream, width):
    def read(count, dtype):
        return np.frombuffer(stream.read(count * np.dtype(dtype).itemsize), dtype, count)

    while header := stream.read(8):
        requests, n = np.frombuffer(header, "i4").tolist()
        meta = read(requests * 2, "i4").reshape(-1, 2)
        if meta[:, 1].sum() != n:
            raise ValueError("Неверный размер пакета")
        yield (
            meta,
            read(n, "i4"),
            read(n, "f8"),
            read(n * width, "f2").reshape(n, width),
            read(n * 64, "f2").reshape(n, 64),
        )


def predict(requests):
    start = time.monotonic()
    for name in ("user_id", "anchor_item_id", "anchor_view_offset_us"):
        encode(name, requests[name].combine_chunks()).tofile(f"work/query_{name}.bin")
    count = len(requests)
    result = np.zeros((count, 11), dtype="i4")
    result[:, 0] = -1
    done = 0
    pending = deque()
    with subprocess.Popen(["work/features"], stdout=subprocess.PIPE) as proc:
        names = proc.stdout.readline().decode().split()
        ranker = Ranker(names)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for batch in batches(proc.stdout, ranker.width):
                if len(pending) == 3:
                    pending.popleft().result()
                pending.append(pool.submit(ranker.rank, batch, result))
                done += len(batch[0])
                if done % 50000 < len(batch[0]):
                    print(
                        f"Обработано {done} из {count} за {time.monotonic() - start:.0f} с",
                        flush=True,
                    )
            for job in pending:
                job.result()
        if proc.wait() != 0 or done != count or (result[:, 0] < 0).any():
            raise RuntimeError("Получены не все прогнозы")
    print(f"Ранжирование заняло {time.monotonic() - start:.1f} с")
    return result

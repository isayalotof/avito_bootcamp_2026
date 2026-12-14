import argparse
import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from predict import predict


def read(name, dtype="i4"):
    return np.memmap(f"work/{name}.bin", mode="r", dtype=dtype)


def pairs(a, b):
    # Оба идентификатора знаковые. Сохраняем биты каждого в своей половине ключа.
    return (a.astype("u4").astype("u8") << 32) | b.astype("u4").astype("u8")


def check_items(pred, users, anchors):
    size = pred[:, 0]
    if np.any((size < 0) | (size > 10)):
        raise ValueError("В выдаче должно быть от 0 до 10 объявлений")
    valid = np.arange(10) < size[:, None]
    ids = pred[:, 1:]
    ordered = np.sort(np.where(valid, ids.astype("i8"), 2**32 + np.arange(10)), axis=1)
    if (np.diff(ordered, axis=1) == 0).any() or ((ids == anchors[:, None]) & valid).any():
        raise ValueError("В выдаче есть повтор или опорное объявление")

    catalog = read("catalog_item_id")
    idx = catalog.argsort()
    values = catalog[idx]

    def lookup(items):
        pos = values.searchsorted(items)
        if (pos == len(values)).any() or (values[pos] != items).any():
            raise ValueError("Объявление отсутствует в каталоге")
        return idx[pos]

    src, dst = lookup(anchors), lookup(ids[valid])
    for name in ["region_id", "microcat_id"]:
        attr = read("catalog_" + name)
        if not np.array_equal(np.repeat(attr[src], size), attr[dst]):
            raise ValueError(f"Несовпадение по полю {name}")

    sent = np.flatnonzero(read("history_event_type", "i1") == 2)
    history = pairs(read("history_user_id")[sent], read("history_item_id")[sent])
    history.sort()
    recs = pairs(np.repeat(users, size), ids[valid])
    pos = history.searchsorted(recs)
    if len(sent) and (history[np.minimum(pos, len(sent) - 1)] == recs).any():
        raise ValueError("Покупатель уже писал по рекомендованному объявлению")
    print(f"Проверено рекомендаций — {len(recs)}, сообщений — {len(sent)}")


def write(path, keys, predictions):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["request_id", "item_ids"])
        for key, row in zip(keys, predictions, strict=True):
            out.writerow([key, " ".join(map(str, row[1 : 1 + row[0]].tolist()))])


def load(path, keys):
    pred = np.zeros((len(keys), 11), dtype="i4")
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != ["request_id", "item_ids"]:
            raise ValueError(f"Неверный заголовок в {path}")
        for i, ((request, items), key) in enumerate(zip(reader, keys, strict=True)):
            ids = items.split()
            if request != key or len(ids) > 10:
                raise ValueError(f"Ошибка в {path}, строка {i + 2}")
            pred[i, 0] = len(ids)
            pred[i, 1 : 1 + len(ids)] = ids
    return pred


def save(path, keys, rows):
    write(path, keys, rows)
    if not np.array_equal(load(path, keys), rows):
        raise ValueError(f"Расхождение прогнозов в {path}")
    print(f"{path} — {len(keys)} запросов", flush=True)


def output(check, full):
    main = pq.read_table("data/requests.parquet")
    keys = main["request_id"].to_numpy()
    if len(set(keys)) != len(keys):
        raise ValueError("Повторяется идентификатор запроса")
    path = Path("answer.csv")
    pred = load(path, keys) if check else predict(main)
    check_items(pred, main["user_id"].to_numpy(), main["anchor_item_id"].to_numpy())
    if not check:
        save(path, keys, pred)
    if path.stat().st_size > 5_000_000:
        raise ValueError("Размер answer.csv больше 5 МБ")
    if not full:
        return

    # Повторные запросы получают ту же выдачу в обоих файлах.
    extra = pq.read_table("data/requests_extra.parquet")
    all_keys = extra["request_id"].to_numpy()
    index = {key: i for i, key in enumerate(all_keys)}
    if len(all_keys) != len(index):
        raise ValueError("Повторяется идентификатор запроса")
    selected = np.array([index[key] for key in keys])
    for col in ("user_id", "anchor_item_id", "anchor_view_offset_us"):
        if not np.array_equal(extra[col].to_numpy()[selected], main[col].to_numpy()):
            raise ValueError(f"Запросы расходятся по полю {col}")

    path = Path("answer_extra.csv")
    if check:
        rows = load(path, all_keys)
        if not np.array_equal(rows[selected], pred):
            raise ValueError("Выдача для одинаковых запросов различается")
    else:
        rows = np.zeros((len(extra), 11), dtype="i4")
        rows[selected] = pred
        remaining = np.ones(len(extra), dtype=bool)
        remaining[selected] = False
        if remaining.any():
            rows[remaining] = predict(extra.filter(remaining))
    check_items(rows, extra["user_id"].to_numpy(), extra["anchor_item_id"].to_numpy())
    if not check:
        save(path, all_keys, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Расчёт и проверка рекомендаций")
    parser.add_argument(
        "--check", action="store_true", help="Проверить готовые файлы без перезаписи"
    )
    parser.add_argument(
        "--extra", action="store_true", help="Обработать также дополнительные запросы"
    )
    args = parser.parse_args()
    output(args.check, args.extra)

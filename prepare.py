from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

INT_NULL = np.iinfo("i4").min
EVENTS = pa.array(["view", "favorite", "first_text_message"], type=pa.large_string())
COLUMNS = {
    "catalog": ["item_id", "microcat_id", "location_id", "region_id"],
    "history": [
        "user_id",
        "item_id",
        "event_type",
        "event_time_offset_us",
        "microcat_id",
        "location_id",
        "region_id",
    ],
}


def encode(name, column):
    if name == "event_type":
        codes = pc.index_in(column.cast(pa.large_string()), value_set=EVENTS)
        if codes.null_count:
            raise ValueError("Неизвестный тип события")
        return codes.to_numpy().astype("i1")
    if name.endswith("_offset_us"):
        if column.null_count:
            raise ValueError(f"Пропущено время в {name}")
        seconds = column.to_numpy() // 1_000_000
        if name == "anchor_view_offset_us" and ((seconds >= 0) | (seconds < -21600)).any():
            raise ValueError("Опорный просмотр должен попадать в последние 6 часов до среза")
        return seconds.astype("i4")
    return column.cast(pa.int32()).fill_null(INT_NULL).to_numpy()


def prepare(folder=Path("data")):
    Path("work").mkdir(exist_ok=True)
    for table, columns in COLUMNS.items():
        source = pq.ParquetFile(folder / f"{table}.parquet")
        with ExitStack() as stack:
            files = [
                stack.enter_context(open(f"work/{table}_{name}.bin", "wb")) for name in columns
            ]
            count = 0
            for batch in source.iter_batches(batch_size=524288, columns=columns):
                if table == "history":
                    # Оставляем только 28 суток перед общим моментом расчёта.
                    time = batch.column("event_time_offset_us")
                    valid = pc.and_(
                        pc.greater_equal(time, -28 * 86400 * 1_000_000), pc.less(time, 0)
                    )
                    batch = batch.filter(valid)
                for name, file in zip(columns, files, strict=True):
                    encode(name, batch.column(name)).tofile(file)
                count += len(batch)
            print(f"{table} — {count} строк", flush=True)


if __name__ == "__main__":
    prepare()

"""
Task B1: Event Replay Producer.

Reads the replay week (Parquet day folders copied out of HDFS from the cleaned
data written by Task A1), splits every trip into two events and sends them to
Kafka in event-time order:

    TRIP_START  at started_at, at the start station
    TRIP_END    at ended_at,   at the end station

Each message is JSON, keyed by station_id:
    {"ride_id": "...", "event_type": "TRIP_START", "station_id": "6876.04",
     "event_time": 1749456000000, "rideable_type": "electric_bike",
     "member_casual": "member"}

event_time is epoch milliseconds (UTC), which Flink uses directly for its
event-time watermarks.

A speed-up factor controls the replay pace: with --speedup 60, one hour of
trip data is sent in one minute of wall-clock time (the full week takes about
2.8 hours). --speedup 0 sends everything as fast as possible.

Prepare the input once (copies the 7 day folders of the chosen week):
    mkdir -p ~/bike-replay
    hdfs dfs -get 'trip-data-clean/trip_date=2025-06-09' \
                  'trip-data-clean/trip_date=2025-06-1[0-5]' ~/bike-replay/

Examples:
    python producer/replay_producer.py --dry-run           # print a few events, no Kafka
    python producer/replay_producer.py --speedup 0 --limit 1000
    python producer/replay_producer.py --speedup 60        # the real replay

Requires: pip install kafka-python pyarrow
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

NEW_YORK = ZoneInfo("America/New_York")

COLUMNS = [
    "ride_id",
    "started_at",
    "ended_at",
    "start_station_id",
    "end_station_id",
    "rideable_type",
    "member_casual",
]

# On equal timestamps, starts are sent before ends.
START, END = 0, 1
EVENT_NAMES = {START: "TRIP_START", END: "TRIP_END"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay bike trips into Kafka as events.")
    parser.add_argument(
        "--input",
        default=os.environ.get("REPLAY_INPUT_DIR", os.path.expanduser("~/bike-replay")),
        help="Folder holding the trip_date=YYYY-MM-DD Parquet folders of the replay week.",
    )
    parser.add_argument(
        "--bootstrap-servers",
        default=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        help="Kafka broker address(es), comma-separated.",
    )
    parser.add_argument(
        "--topic",
        default=os.environ.get("KAFKA_EVENTS_TOPIC", "bike_events"),
        help="Kafka topic to send the events to.",
    )
    parser.add_argument(
        "--speedup",
        type=float,
        default=float(os.environ.get("REPLAY_SPEEDUP", "60")),
        help="Replay speed: 60 = 1 hour of data per minute; 0 = no waiting.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=int(os.environ.get("REPLAY_LIMIT", "0")),
        help="Send only the first N events (0 = all). For quick tests.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100_000,
        help="Print a progress line every N events.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and print the first events without connecting to Kafka.",
    )
    return parser.parse_args()


def to_epoch_ms(column: pa.ChunkedArray) -> list:
    """Convert a Parquet timestamp column to a list of UTC epoch milliseconds.

    Spark stores timestamps as UTC instants, so the raw integer value is
    already UTC; we only rescale it from its stored unit to milliseconds.
    """
    unit = column.type.unit  # "s", "ms", "us" or "ns"
    raw = pc.cast(column, pa.int64()).to_pylist()
    if unit == "s":
        return [v * 1000 for v in raw]
    if unit == "ms":
        return raw
    divisor = 1_000 if unit == "us" else 1_000_000
    return [v // divisor for v in raw]


def load_events(input_dir: str) -> tuple[int, list]:
    """Read the trips and return (trip_count, events sorted by event time)."""
    dataset = ds.dataset(input_dir, format="parquet", partitioning="hive")
    table = dataset.to_table(columns=COLUMNS)

    ride_ids = table["ride_id"].to_pylist()
    start_ms = to_epoch_ms(table["started_at"])
    end_ms = to_epoch_ms(table["ended_at"])
    start_station = table["start_station_id"].to_pylist()
    end_station = table["end_station_id"].to_pylist()
    rideable = table["rideable_type"].to_pylist()
    member = table["member_casual"].to_pylist()

    events = []
    for i in range(table.num_rows):
        events.append((start_ms[i], START, ride_ids[i], start_station[i], rideable[i], member[i]))
        events.append((end_ms[i], END, ride_ids[i], end_station[i], rideable[i], member[i]))

    # Timestamp order; on ties, START before END, then by ride_id for a stable order.
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    return table.num_rows, events


def to_message(event: tuple) -> dict:
    event_ms, kind, ride_id, station_id, rideable_type, member_casual = event
    return {
        "ride_id": ride_id,
        "event_type": EVENT_NAMES[kind],
        "station_id": station_id,
        "event_time": event_ms,
        "rideable_type": rideable_type,
        "member_casual": member_casual,
    }


def ny_time(epoch_ms: int) -> str:
    """Human-readable New York time, for log lines only."""
    return datetime.fromtimestamp(epoch_ms / 1000, tz=timezone.utc).astimezone(NEW_YORK).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def main() -> None:
    args = parse_args()

    print(f"Reading trips from {args.input} ...")
    trip_count, events = load_events(args.input)
    if args.limit > 0:
        events = events[: args.limit]
    if not events:
        raise SystemExit("No events found: check --input.")

    print(f"Trips read: {trip_count}")
    print(f"Events to send: {len(events)}  (2 per trip = {2 * trip_count})")
    print(f"Data time range: {ny_time(events[0][0])} .. {ny_time(events[-1][0])} (New York)")

    if args.dry_run:
        for event in events[:10]:
            print(event[3], json.dumps(to_message(event)))
        print("Dry run: nothing was sent.")
        return

    # Imported here so --dry-run works without kafka-python installed.
    from kafka import KafkaProducer

    # Keys and values are encoded to bytes in the send loop below, so no
    # serializers are configured here.
    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap_servers.split(","),
        linger_ms=20,  # small batches: much faster than one request per event
    )

    print(f"Sending to topic '{args.topic}' at {args.bootstrap_servers}, speed-up {args.speedup:g}x")
    first_event_ms = events[0][0]
    wall_start = time.monotonic()
    sent = 0

    try:
        for event in events:
            if args.speedup > 0:
                # Wait until this event's place in the replay schedule. Using a
                # fixed schedule (not per-event sleeps) keeps the replay from drifting.
                due = wall_start + (event[0] - first_event_ms) / 1000.0 / args.speedup
                delay = due - time.monotonic()
                if delay > 0:
                    time.sleep(delay)

            # station_id as key: all events of one station go to the same partition.
            producer.send(
                args.topic,
                key=event[3].encode("utf-8"),
                value=json.dumps(to_message(event)).encode("utf-8"),
            )
            sent += 1

            if sent % args.progress_every == 0:
                elapsed = time.monotonic() - wall_start
                print(f"  sent {sent:>9,} events | data time {ny_time(event[0])} | {elapsed:,.0f}s elapsed")
    except KeyboardInterrupt:
        print("Interrupted: flushing what was already sent ...")
    finally:
        producer.flush()
        producer.close()

    elapsed = time.monotonic() - wall_start
    print(f"Done. Events sent to Kafka: {sent:,} in {elapsed:,.0f}s")


if __name__ == "__main__":
    main()

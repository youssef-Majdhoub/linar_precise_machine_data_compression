#!/usr/bin/env python3
"""Export the selected 1,000-sample event-dense window to CSV."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE_FILE = ROOT / "w35nf2fw5m-1" / "Part 1 HF-dataset" / "2kW.json"
OUTPUT_FILE = ROOT / "explore_out" / "2kW_events_1000_samples.csv"

SAMPLE_START = 31183
SAMPLE_END = 32182
SAMPLE_PERIOD_SECONDS = 0.002
VELOCITY_COLUMN = 57
POSITION_COLUMN = 36
POSITION_TO_MM = 1.0
# Column 57 is ControlDiff2; in this dataset it is reported in controller
# units that correspond to 190.9 mm/s per unit.
VELOCITY_TO_MM_S = 190.9


def main():
    with SOURCE_FILE.open("r", encoding="utf-8-sig") as source:
        data = json.load(source)

    if not isinstance(data, dict) or not isinstance(data.get("Payload"), list):
        raise ValueError(f"Expected a JSON object with a Payload list: {SOURCE_FILE}")

    samples = []
    for record in data["Payload"]:
        if not isinstance(record, dict):
            continue
        packet = record.get("HFData")
        if not isinstance(packet, list):
            continue

        for row in packet:
            if (
                not isinstance(row, list)
                or not row
                or not isinstance(row[0], (int, float))
                or isinstance(row[0], bool)
            ):
                continue

            counter = int(round(row[0]))
            if SAMPLE_START <= counter <= SAMPLE_END:
                if len(row) <= max(VELOCITY_COLUMN, POSITION_COLUMN):
                    raise ValueError(f"Sample {counter} is missing the selected channels.")
                velocity_mm_s = row[VELOCITY_COLUMN] * VELOCITY_TO_MM_S
                position_mm = row[POSITION_COLUMN] * POSITION_TO_MM
                if not isinstance(velocity_mm_s, (int, float)) or not isinstance(
                    position_mm, (int, float)
                ):
                    raise ValueError(f"Sample {counter} has a missing or invalid channel value.")
                samples.append((counter, velocity_mm_s, position_mm))

    samples.sort(key=lambda sample: sample[0])
    expected_counters = list(range(SAMPLE_START, SAMPLE_END + 1))
    actual_counters = [sample[0] for sample in samples]
    if actual_counters != expected_counters:
        raise ValueError(
            f"Expected exactly {len(expected_counters)} contiguous samples, "
            f"found {len(samples)}."
        )

    position_origin_mm = samples[0][2]
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            ["time_s", "velocity_mm_s", "position_relative_mm", "position_origin_mm"]
        )
        for counter, velocity_mm_s, position_mm in samples:
            time_seconds = (counter - SAMPLE_START) * SAMPLE_PERIOD_SECONDS
            position_relative_mm = position_mm - position_origin_mm
            writer.writerow(
                [
                    f"{time_seconds:.3f}",
                    velocity_mm_s,
                    position_relative_mm,
                    position_origin_mm,
                ]
            )

    print(f"Wrote {len(samples)} samples to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

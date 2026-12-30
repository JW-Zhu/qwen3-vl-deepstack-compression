#!/usr/bin/env python3
"""Fixed-K=16 DeepStack tap-budget design.

The four visual stages G1..G4 correspond to the cumulative DeepStack outputs
after teacher blocks 6, 12, 18 and 24.  The budget is the number of retained
student blocks per stage.  For K=16 the uniform allocation is (4,4,4,4).

The primary design is a complete directed one-block transfer around the
uniform allocation: for every ordered pair of stages (donor, receiver), one
block is moved from the donor to the receiver.  This yields 1 + 12 = 13
allocations, all with total K=16.  It estimates local donor/receiver
sensitivity without changing total visual compute.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product


STAGE_NAMES = ("G1", "G2", "G3", "G4")
TEACHER_BLOCKS_PER_STAGE = 6
TOTAL_K = 16
UNIFORM = (4, 4, 4, 4)


@dataclass(frozen=True)
class Allocation:
    name: str
    ks: tuple[int, int, int, int]
    donor: str | None = None
    receiver: str | None = None

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "ks": list(self.ks),
            "donor": self.donor,
            "receiver": self.receiver,
        }


def validate_allocation(ks: tuple[int, ...] | list[int], total_k: int = TOTAL_K) -> None:
    if len(ks) != 4:
        raise ValueError("exactly four stage counts are required")
    if sum(ks) != total_k:
        raise ValueError(f"stage counts must sum to {total_k}, got {sum(ks)}")
    for stage, k in zip(STAGE_NAMES, ks):
        if not 1 <= int(k) <= TEACHER_BLOCKS_PER_STAGE:
            raise ValueError(
                f"{stage}: k={k} outside 1..{TEACHER_BLOCKS_PER_STAGE}"
            )


def directed_one_block_transfers(
    base: tuple[int, int, int, int] = UNIFORM,
) -> list[Allocation]:
    """Return baseline plus all 12 one-block directed transfers."""
    validate_allocation(base)
    allocations = [Allocation("uniform", tuple(base))]
    for donor_idx, receiver_idx in product(range(4), repeat=2):
        if donor_idx == receiver_idx:
            continue
        ks = list(base)
        ks[donor_idx] -= 1
        ks[receiver_idx] += 1
        row = Allocation(
            name=f"{STAGE_NAMES[donor_idx]}_to_{STAGE_NAMES[receiver_idx]}",
            ks=tuple(ks),
            donor=STAGE_NAMES[donor_idx],
            receiver=STAGE_NAMES[receiver_idx],
        )
        validate_allocation(row.ks)
        allocations.append(row)
    return allocations


def format_markdown(allocations: list[Allocation]) -> str:
    lines = [
        "| ID | K=(G1,G2,G3,G4) | Donor | Receiver |",
        "|---|---|---|---|",
    ]
    for row in allocations:
        lines.append(
            f"| {row.name} | {row.ks} | {row.donor or '-'} | {row.receiver or '-'} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", choices=["table", "json"], default="table")
    parser.add_argument("--base", default="4,4,4,4")
    args = parser.parse_args()
    base = tuple(int(x) for x in args.base.split(","))
    allocations = directed_one_block_transfers(base)
    if args.format == "json":
        import json

        print(json.dumps([row.as_dict() for row in allocations], indent=2))
    else:
        print(format_markdown(allocations))


if __name__ == "__main__":
    main()

from __future__ import annotations

import unittest

from code.k16_budget_design import (
    TOTAL_K,
    UNIFORM,
    directed_one_block_transfers,
    validate_allocation,
)


class TestK16BudgetDesign(unittest.TestCase):
    def test_all_allocations_are_valid_and_fixed_k(self) -> None:
        allocations = directed_one_block_transfers()
        self.assertEqual(len(allocations), 13)
        self.assertEqual(allocations[0].ks, UNIFORM)
        for row in allocations:
            self.assertEqual(sum(row.ks), TOTAL_K)
            self.assertTrue(all(1 <= k <= 6 for k in row.ks))
            validate_allocation(row.ks)

    def test_transfers_are_unique_and_cover_every_directed_pair(self) -> None:
        allocations = directed_one_block_transfers()
        transfers = [row for row in allocations if row.donor is not None]
        self.assertEqual(len(transfers), 12)
        pairs = {(row.donor, row.receiver) for row in transfers}
        self.assertEqual(len(pairs), 12)
        self.assertEqual(
            pairs,
            {
                (donor, receiver)
                for donor in ("G1", "G2", "G3", "G4")
                for receiver in ("G1", "G2", "G3", "G4")
                if donor != receiver
            },
        )
        self.assertEqual(len({row.ks for row in allocations}), 13)


if __name__ == "__main__":
    unittest.main()

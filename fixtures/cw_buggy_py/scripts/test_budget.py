import unittest
from budget_calc import months_to_goal


class TestBudgetCalc(unittest.TestCase):
    def test_zero_goal_returns_zero(self):
        self.assertEqual(months_to_goal(0.0, 100.0, 4.0), 0)

    def test_zero_interest_exact(self):
        self.assertEqual(months_to_goal(500.0, 100.0, 0.0), 5)

    def test_zero_interest_partial_month_rounds_up(self):
        self.assertEqual(months_to_goal(550.0, 100.0, 0.0), 6)

    def test_with_annual_interest_rate(self):
        # At 6% APR ($50/mo -> $600 goal): takes 12 months (11 mo = ~$564.17, 12 mo = ~$616.99)
        self.assertEqual(months_to_goal(600.0, 50.0, 6.0), 12)


if __name__ == "__main__":
    unittest.main()

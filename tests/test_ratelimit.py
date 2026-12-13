import unittest

from ratelimit import RateLimiter


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class RateLimiterTests(unittest.TestCase):
    def test_blocks_after_the_limit_and_recovers(self):
        clock = Clock()
        limiter = RateLimiter(limit=3, window=10, clock=clock)
        self.assertEqual([limiter.allow("a") for _ in range(4)], [True, True, True, False])
        clock.now = 10
        self.assertTrue(limiter.allow("a"))

    def test_keys_are_independent(self):
        limiter = RateLimiter(limit=1, window=10, clock=Clock())
        self.assertTrue(limiter.allow("a"))
        self.assertTrue(limiter.allow("b"))
        self.assertFalse(limiter.allow("a"))

    def test_zero_limit_disables_limiting(self):
        limiter = RateLimiter(limit=0)
        self.assertTrue(all(limiter.allow("a") for _ in range(1000)))

    def test_stale_keys_are_evicted(self):
        clock = Clock()
        limiter = RateLimiter(limit=5, window=10, clock=clock, max_keys=3)
        for i in range(3):
            limiter.allow(f"k{i}")
        clock.now = 100
        limiter.allow("new")
        limiter.allow("new2")
        self.assertLessEqual(len(limiter._hits), 3)


if __name__ == "__main__":
    unittest.main()

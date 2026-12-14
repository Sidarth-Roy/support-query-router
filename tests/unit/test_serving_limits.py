from support_query_router.serving.limits import RateLimiter, TTLCache


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_cache_evicts_least_recently_used() -> None:
    cache = TTLCache[int](2, ttl_s=60)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # "b" is now the oldest
    cache.put("c", 3)
    assert cache.get("b") is None
    assert (cache.get("a"), cache.get("c")) == (1, 3)


def test_cache_entries_expire() -> None:
    clock = Clock()
    cache = TTLCache[int](10, ttl_s=60, clock=clock)
    cache.put("a", 1)
    clock.now = 60
    assert cache.get("a") == 1
    clock.now = 61
    assert cache.get("a") is None


def test_cache_of_size_zero_stores_nothing() -> None:
    cache = TTLCache[int](0, ttl_s=60)
    cache.put("a", 1)
    assert cache.get("a") is None


def test_rate_limiter_is_per_key_and_resets_each_minute() -> None:
    clock = Clock()
    limiter = RateLimiter(2, clock=clock)
    assert [limiter.hit("k") for _ in range(2)] == [0, 0]
    clock.now = 20
    assert limiter.hit("k") == 40
    assert limiter.hit("other") == 0
    clock.now = 60
    assert limiter.hit("k") == 0

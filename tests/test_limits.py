from datetime import date, timedelta

from app.limits import DailyLimiter


def test_per_user_and_total_limits():
    lim = DailyLimiter(per_ip=2, total=3)
    assert lim.take("a") is None and lim.take("a") is None
    assert lim.take("a") == "user"
    assert lim.take("b") is None
    assert lim.take("c") == "site"


def test_refund_and_new_day():
    lim = DailyLimiter(per_ip=1, total=10)
    lim.take("a")
    lim.refund("a")
    assert lim.take("a") is None
    lim.day = date.today() - timedelta(days=1)
    assert lim.take("a") is None  # a new day starts fresh
    assert lim.remaining("a") == 0

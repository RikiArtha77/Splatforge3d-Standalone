import re

from utils.logger import log


def test_log_adds_timestamp():
    assert re.fullmatch(r"\[\d{2}:\d{2}:\d{2}\] halo", log("halo"))

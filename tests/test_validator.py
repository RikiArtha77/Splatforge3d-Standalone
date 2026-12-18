import pytest

from utils.validator import validate_fps


def test_fps_valid():
    assert validate_fps(30) is True


def test_fps_minimum():
    assert validate_fps(1) is True


def test_fps_zero():
    with pytest.raises(ValueError):
        validate_fps(0)


def test_fps_above_maximum():
    with pytest.raises(ValueError):
        validate_fps(31)

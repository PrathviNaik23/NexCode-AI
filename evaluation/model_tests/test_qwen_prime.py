
import pytest
from qwen_prime import is_prime


@pytest.mark.parametrize(
    "number, expected",
    [
        (2, True),
        (17, True),
        (18, False),
        (0, False),
        (-7, False),
        (1, False),
        (25, False),
        (29, True),
    ],
)
def test_prime_cases(number, expected):
    assert is_prime(number) is expected


@pytest.mark.parametrize("value", [True, False, 3.5, "17", None])
def test_invalid_input(value):
    with pytest.raises(TypeError):
        is_prime(value)

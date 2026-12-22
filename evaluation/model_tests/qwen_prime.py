def is_prime(num: int) -> bool:
    """
    Check whether an integer is a prime number.

    Args:
        num: Integer to check.

    Returns:
        True if prime, otherwise False.

    Raises:
        TypeError: If input is not an integer or is a boolean.
    """
    if isinstance(num, bool) or not isinstance(num, int):
        raise TypeError("Input must be an integer.")

    if num <= 1:
        return False

    if num <= 3:
        return True

    if num % 2 == 0 or num % 3 == 0:
        return False

    divisor = 5

    while divisor * divisor <= num:
        if num % divisor == 0 or num % (divisor + 2) == 0:
            return False

        divisor += 6

    return True

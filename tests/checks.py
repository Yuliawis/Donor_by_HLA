"""Common mini-tester functional for printing test results."""

import sys

# if outputting directly to a terminal
if sys.stdout.isatty():
    GREEN, RED, GRAY, RESET, BOLD = (
        "\033[32m",
        "\033[31m",
        "\033[90m",
        "\033[0m",
        "\033[1m",
    )
else:
    GREEN = RED = GRAY = RESET = BOLD = ""


def check(name, got, expected) -> bool:
    """
    Compares got with expected.

    Prints OK, or ERROR with both values.
    Returns True if they match.
    """
    if got == expected:
        print(f"{BOLD}{GREEN}OK{RESET}\t{name}")
        return True
    print(
        f"{BOLD}{RED}ERROR{RESET}\t{name}\t{GRAY}got {got}, but expected {expected}{RESET}"
    )
    return False


def check_close(name, got, expected, eps=1e-9) -> bool:
    """
    Compares got with expected within a margin of eps.

    Prints OK, or ERROR with both values.
    Returns True if they match.
    """
    error = abs(got - expected)
    if error <= eps:
        print(f"{BOLD}{GREEN}OK{RESET}\t{name}")
        return True
    print(f"{BOLD}{RED}ERROR{RESET}\t{name}\t{GRAY}got {got}, \
but expected {expected}\tdiff {error:.4g}{RESET}")
    return False


def check_true(name, value) -> bool:
    """
    Checks that value is true.

    Prints OK, or ERROR with the value.
    Returns True if it is.
    """
    if value:
        print(f"{BOLD}{GREEN}OK{RESET}\t{name}")
        return True
    print(f"{BOLD}{RED}ERROR{RESET}\t{name}\t{GRAY}got {value} instead of True{RESET}")
    return False


def check_raises(name, exception_type, func, *args) -> bool:
    """
    Checks that func(*args) raises exception_type.

    Prints OK, or ERROR with what happened instead.
    Returns True if that error was raised.
    """
    try:
        func(*args)
    except exception_type:
        print(f"{BOLD}{GREEN}OK{RESET}\t{name}")
        return True
    except Exception as other:  # pylint: disable=broad-except
        print(f"{BOLD}{RED}ERROR{RESET}\t{name}\t{GRAY}\
got {type(other).__name__}: {other}, but expected {exception_type.__name__}{RESET}")
        return False

    print(f"{BOLD}{RED}ERROR{RESET}\t{name}\t{GRAY}\
nothing raised, but expected {exception_type.__name__}{RESET}")
    return False


def summary(results) -> int:
    """
    Prints how many checks passed.

    results: list of bools returned by the check functions.

    Returns 0 if every check passed and 1 otherwise, so it can be passed to sys.exit().
    An analogy to the pytest workflow.
    """
    n = len(results)
    n_passed = results.count(True)
    if all(results):
        print(f"{BOLD}{GREEN}Passed {n_passed} of {n}{RESET}")
        return 0
    print(f"{BOLD}{RED}Passed {n_passed} of {n}{RESET}")
    return 1

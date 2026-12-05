def to_roman(n):
    """Convert an integer in the range 1..3999 to a Roman numeral string."""
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 3999:
        raise ValueError("n must be an integer between 1 and 3999")

    values = [
        (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
        (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
        (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
    ]

    result = []
    for value, symbol in values:
        count, n = divmod(n, value)
        if count:
            result.append(symbol * count)
    return "".join(result)


assert to_roman(1994)=='MCMXCIV'
assert to_roman(3999)=='MMMCMXCIX'
assert to_roman(4)=='IV'
print('OK')

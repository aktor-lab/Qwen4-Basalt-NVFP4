def to_roman(n):
    val_to_rom = [
        (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
        (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
        (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")
    ]
    result = []
    for value, numeral in val_to_rom:
        count, n = divmod(n, value)
        result.append(numeral * count)
    return "".join(result)


assert to_roman(1994)=='MCMXCIV'
assert to_roman(3999)=='MMMCMXCIX'
assert to_roman(4)=='IV'
print('OK')

def to_roman(n):
    val = [1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1]
    syms = ["M", "CM", "D", "CD", "C", "XC", "L", "XL", "X", "IX", "V", "IV", "I"]
    result = []
    for i in range(len(val)):
        while n >= val[i]:
            result.append(syms[i])
            n -= val[i]
    return "".join(result)


assert to_roman(1994)=='MCMXCIV'
assert to_roman(3999)=='MMMCMXCIX'
assert to_roman(4)=='IV'
print('OK')

"""The rest of math's functions that go to the C library."""
import math

for x in [-2.5, -1.0, -0.3, 0.0, 0.3, 1.0, 2.5, 30.0]:
    print(x, round(math.sinh(x), 9), round(math.tanh(x), 12), round(math.asinh(x), 12), round(math.expm1(x), 9), round(math.erf(x), 12), round(math.erfc(x), 12),
          round(math.cbrt(x), 12), round(math.exp2(x), 6), round(math.hypot(x, 1.5), 12))
for x in [0.5, 1.0, 1.5, 4.0, 10.5]:
    print(x, round(math.cosh(x), 9), round(math.acosh(x + 0.5), 12), round(math.log1p(x), 12), round(math.atanh(x / 11.0), 12))
for what in range(4):
    try:
        if what == 0:
            print(math.acosh(0.5))
        elif what == 1:
            print(math.atanh(1.5))
        elif what == 2:
            print(math.sinh(1000.0))
        else:
            print(math.log1p(-2.0))
    except ValueError:
        print(what, "ValueError")
    except OverflowError:
        print(what, "OverflowError")

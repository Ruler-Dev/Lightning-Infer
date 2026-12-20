import math
import random
import struct
import unittest
from fractions import Fraction


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def from_bits(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def safe(value):
    magnitude = bits(value) & 0x7FFFFFFF
    return magnitude == 0 or 87 <= magnitude >> 23 <= 167


def split(value, mask=0xFFFFE000):
    first = from_bits(bits(value) & mask)
    residual = f32(value - first)
    second = from_bits(bits(residual) & mask)
    third = f32(residual - second)
    return first, second, third


def rational(value):
    return Fraction.from_float(value)


def dot_simulation(activation, weight):
    total = 0.0
    for start in range(0, len(weight), 8):
        tensor_sum = 0.0
        terms = [split(value) if safe(value) else (0.0, 0.0, 0.0)
                 for value in weight[start:start + 8]]
        for component in range(3):
            for offset, parts in enumerate(terms):
                input_value = activation[start + offset]
                if safe(input_value):
                    tensor_sum = f32(tensor_sum + input_value * parts[component])
        total = f32(total + tensor_sum)
        for offset, value in enumerate(weight[start:start + 8]):
            input_value = activation[start + offset]
            if not safe(input_value) or not safe(value):
                total = f32(float(rational(total) + rational(input_value) * rational(value)))
    return total


class ExactDecomposition(unittest.TestCase):
    def test_all_safe_exponents_and_mantissa_boundaries(self):
        random_values = random.Random(51401)
        mantissas = [0, 1, 7, 8, 8191, 8192, 8193, 0x7FE000, 0x7FFFFF]
        for exponent in range(87, 168):
            for sign in (0, 0x80000000):
                for mantissa in mantissas + [random_values.randrange(1 << 23) for _ in range(32)]:
                    value = from_bits(sign | (exponent << 23) | mantissa)
                    self.assertTrue(safe(value))
                    parts = split(value)
                    self.assertEqual(sum(map(rational, parts)), rational(value))
                    for part in parts:
                        self.assertEqual(bits(part) & 8191, 0)
                        self.assertTrue(part == 0 or abs(part) >= math.ldexp(1.0, -63))

    def test_two_terms_are_not_a_general_fp32_contract(self):
        for value, mask in ((from_bits(0x3F801002), 0xFFFFE000),
                            (from_bits(0x3F808080), 0xFFFF0000)):
            first, second, third = split(value, mask)
            self.assertNotEqual(third, 0)
            self.assertNotEqual(rational(first) + rational(second), rational(value))
            self.assertEqual(rational(first) + rational(second) + rational(third), rational(value))

    def test_bf16_activation_products_are_exact_fp32(self):
        random_values = random.Random(754)
        for _ in range(4096):
            input_value = from_bits((random_values.randint(87, 167) << 23) |
                                    (random_values.randrange(128) << 16))
            weight = from_bits((random_values.randint(87, 167) << 23) |
                               random_values.randrange(1 << 23))
            for part in split(weight):
                product = rational(input_value) * rational(part)
                self.assertEqual(rational(f32(float(product))), product)

    def test_extremes_never_enter_tensor_multiplicands(self):
        for value in (from_bits(1), from_bits(0x007F0000), math.ldexp(1.0, -41),
                      math.ldexp(1.0, 41), from_bits(0x7F7FFFFF), math.inf, math.nan):
            self.assertFalse(safe(value))
        self.assertTrue(safe(0.0))
        self.assertTrue(safe(-0.0))

    def test_scaled_half_and_integer_weights(self):
        for half_bits in (1, 1023, 1024, 0x2801, 0x3BFF, 0x7BFF, 0xA801):
            scale = struct.unpack("<e", struct.pack("<H", half_bits))[0]
            for coefficient in (0.125, -0.875, 1.125, 15.5 / 4, 31, 63 * 31):
                value = f32(scale * coefficient)
                if safe(value):
                    self.assertEqual(sum(map(rational, split(value))), rational(value))

    def test_dot_bound_cancellation_and_subnormal_corrections(self):
        random_values = random.Random(312)
        for length in (32, 256, 512):
            for extreme in (False, True):
                activation = [from_bits((random_values.randrange(2) << 31) |
                              (random_values.randint(120, 130) << 23) |
                              (random_values.randrange(128) << 16)) for _ in range(length)]
                weight = [f32(random_values.uniform(-2, 2)) for _ in range(length)]
                if extreme:
                    activation[0] = math.ldexp(1.0, -133)
                    weight[0] = math.ldexp(1.0, 60)
                    activation[1] = 1.0
                    weight[1] = from_bits(1)
                products = [rational(input_value) * rational(weight_value)
                            for input_value, weight_value in zip(activation, weight)]
                reference = sum(products)
                magnitude = sum(map(abs, products))
                roundoffs = (4 * length + 64) * math.ldexp(1.0, -23)
                bound = roundoffs / (1 - roundoffs) * float(magnitude)
                bound += (4 * length + 64) * math.ldexp(1.0, -149)
                actual = dot_simulation(activation, weight)
                self.assertLessEqual(float(abs(rational(actual) - reference)), bound)
        activation = [1.0] + [0.0] * 31
        weight = [from_bits(1)] + [1.0] * 31
        self.assertEqual(bits(dot_simulation(activation, weight)), 1)


if __name__ == "__main__":
    unittest.main()

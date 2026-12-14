"""What a template string, t"...", is made of (string.templatelib in CPython)."""


class Interpolation:
    def __init__(self, value, expression, conversion, format_spec):
        self.value = value
        self.expression = expression
        self.conversion = conversion
        self.format_spec = format_spec


class Template:
    def __init__(self, strings, interpolations):
        self.strings = strings
        self.interpolations = interpolations
        self.values = [part.value for part in interpolations]

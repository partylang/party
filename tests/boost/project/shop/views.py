"""A module Party can do nothing for: it prints, and uses a name from outside."""
import json


def render(value):
    print(json.dumps({"busiest": value}))

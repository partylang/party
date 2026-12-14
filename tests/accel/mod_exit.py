"""Must be rejected by --shared: it would end the host process."""
import sys


def stop(code):
    sys.exit(code)

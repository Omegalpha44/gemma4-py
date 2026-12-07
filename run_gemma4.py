#!/usr/bin/env python3
"""Zero-install CLI entry point for gemma4-py."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gemma4.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())

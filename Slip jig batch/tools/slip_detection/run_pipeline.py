#!/usr/bin/env python3
"""Compatibility entry point; use main.py for the configured workflow."""

from main import DEFAULT_CONFIG, load_config, main, run_pipeline


if __name__ == "__main__":
    main()

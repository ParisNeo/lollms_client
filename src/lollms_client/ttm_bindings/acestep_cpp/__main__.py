
"""Allow ``python -m lollms_client.ttm_bindings.acestep_cpp <command>``."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())

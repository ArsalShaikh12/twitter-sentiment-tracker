"""Allow `python -m sentiment_tracker` invocation."""
import sys
from .cli import main

sys.exit(main())

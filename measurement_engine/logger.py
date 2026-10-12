"""Logging for the package.

Every module gets its logger from ``get_logger(__name__)``. The package only
creates loggers; it never decides where messages go. The program entry point
(``__main__.py``) or the calling application sets that up with the standard
``logging`` module, for example ``logging.basicConfig(level=logging.INFO)``.
"""

import logging


def get_logger(name):
    """Return the standard Python logger for a module name."""
    return logging.getLogger(name)

from uuid import uuid4

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Avoid inaccessible system temp folders and reuse of another user's files."""
    if config.option.basetemp is None:
        config.option.basetemp = str(
            config.rootpath / f".pytest-tmp-{uuid4().hex}"
        )

import os

import pytest

os.environ["STOREBRIEF_NO_DOTENV"] = "1"   # tests never read your personal .env

from storebrief.data.generate import generate


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "retail.db"
    generate(path, seed=7)
    return path

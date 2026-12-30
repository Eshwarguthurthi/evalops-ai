"""Tests use a real PostgreSQL database whose name must contain 'test', because its tables are dropped."""
import os

os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://evalops:evalops@localhost:5432/evalops_test")
os.environ["GEMINI_API_KEY"] = ""
os.environ["GEMINI_RPM"] = "0"

import pytest
from fastapi.testclient import TestClient

from app import db
from app.config import settings


@pytest.fixture(scope="session", autouse=True)
def _mlflow(tmp_path_factory):
    settings.mlflow_tracking_uri = f"sqlite:///{(tmp_path_factory.mktemp('ml') / 'm.db').as_posix()}"


@pytest.fixture
def clean_db():
    assert "test" in (db.engine.url.database or ""), "refusing to drop tables in a non-test database"
    db.Base.metadata.drop_all(db.engine)
    db.init_db()


@pytest.fixture
def client(clean_db):
    from app.main import app
    with TestClient(app) as c:
        yield c

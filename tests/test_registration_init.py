from unittest import mock

from fastapi.testclient import TestClient

from app.main import app
from app.routers import registration

client = TestClient(app)
INIT = "/latest/registration/init"


def test_nobody_empties_the_database_unless_the_server_allows_it():
    with mock.patch.object(registration, "_initdb") as init:
        assert client.post(INIT, json={"confirm": True}).status_code == 403
        assert client.post(INIT, json={"confirm": False}).json() is None
        init.assert_not_called()


def test_allowed():
    with mock.patch.object(registration, "_initdb", return_value=True) as init, mock.patch.object(registration, "REGISTRATION_ALLOW_INIT", True):
        assert client.post(INIT, json={"confirm": True}).json() is True
        init.assert_called_once()

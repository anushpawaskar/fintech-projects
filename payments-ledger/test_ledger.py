"""Run against a throwaway database: the tables are emptied before each test."""
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import DSN, app


@pytest.fixture
def client():
    with TestClient(app) as c:
        with psycopg.connect(DSN) as db:
            db.execute("TRUNCATE entries, transfers, accounts CASCADE")
            db.execute("INSERT INTO accounts (id, allow_negative) VALUES ('bank', TRUE)")
        for name in ("alice", "bob"):
            c.post("/accounts", json={"id": name})
        send(c, "fund", "bank", "alice", 1000)
        yield c


def send(c, key, a, b, amount):
    return c.post("/transfers", headers={"Idempotency-Key": key},
                  json={"from_account": a, "to_account": b, "amount": amount})


def balance(c, name):
    return c.get(f"/accounts/{name}").json()["balance"]


def test_same_key_charges_once(client):
    first, second = send(client, "k", "alice", "bob", 250), send(client, "k", "alice", "bob", 250)
    assert (first.status_code, second.status_code) == (201, 200)
    assert first.json()["transfer_id"] == second.json()["transfer_id"]
    assert balance(client, "alice") == 750


def test_same_key_sent_at_once_charges_once(client):
    with ThreadPoolExecutor(10) as pool:
        codes = list(pool.map(lambda _: send(client, "k", "alice", "bob", 250).status_code, range(20)))
    assert sorted(codes) == [200] * 19 + [201]
    assert balance(client, "bob") == 250


def test_concurrent_spending_cannot_overdraw(client):
    with ThreadPoolExecutor(10) as pool:
        codes = list(pool.map(lambda i: send(client, f"k{i}", "alice", "bob", 300).status_code, range(10)))
    assert codes.count(201) == 3 and codes.count(422) == 7
    assert balance(client, "alice") == 100


def test_key_reused_for_other_amount_is_rejected(client):
    send(client, "k", "alice", "bob", 100)
    assert send(client, "k", "alice", "bob", 200).status_code == 409


def test_failed_transfer_does_not_use_up_the_key(client):
    assert send(client, "k", "bob", "alice", 50).status_code == 422
    send(client, "top-up", "alice", "bob", 50)
    assert send(client, "k", "bob", "alice", 50).status_code == 201


def test_debits_equal_credits(client):
    send(client, "k", "alice", "bob", 400)
    with psycopg.connect(DSN) as db:
        assert db.execute("SELECT SUM(amount) FROM entries").fetchone()[0] == 0


def test_database_refuses_unbalanced_entries(client):
    with pytest.raises(psycopg.errors.RaiseException):
        with psycopg.connect(DSN) as db:
            db.execute("INSERT INTO entries (transfer_id, account_id, amount) "
                       "SELECT id, 'bob', 5 FROM transfers LIMIT 1")

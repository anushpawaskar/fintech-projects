"""Small double-entry payments API. Learning project: it has no authentication."""
import os
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

DSN = os.getenv("DATABASE_URL", "postgresql://ledger:ledger@localhost:5432/ledger")


@asynccontextmanager
async def lifespan(_):
    with psycopg.connect(DSN) as db:
        db.execute((Path(__file__).parent / "schema.sql").read_text())
    yield


app = FastAPI(title="Payments ledger", lifespan=lifespan)


class Account(BaseModel):
    id: str = Field(min_length=1, max_length=50)


class Transfer(BaseModel):
    from_account: str
    to_account: str
    amount: int = Field(gt=0, le=10**12, strict=True, description="in paise")


@app.post("/accounts", status_code=201)
def create_account(account: Account):
    with psycopg.connect(DSN) as db:
        row = db.execute("INSERT INTO accounts (id) VALUES (%s) ON CONFLICT DO NOTHING RETURNING id",
                         [account.id]).fetchone()
    if not row:
        raise HTTPException(409, "account already exists")
    return {"id": account.id, "balance": 0}


@app.get("/accounts/{account_id}")
def get_account(account_id: str):
    with psycopg.connect(DSN) as db:
        row = db.execute("SELECT balance FROM accounts WHERE id = %s", [account_id]).fetchone()
    if not row:
        raise HTTPException(404, "no such account")
    return {"id": account_id, "balance": row[0]}


@app.post("/transfers", status_code=201)
def transfer(t: Transfer, response: Response,
             idempotency_key: str = Header(min_length=1, max_length=100)):
    if t.from_account == t.to_account:
        raise HTTPException(422, "accounts must differ")
    wanted = (t.from_account, t.to_account, t.amount)
    # One database transaction: everything below commits together or not at all.
    with psycopg.connect(DSN) as db:
        # Lock both accounts in a fixed order so opposite transfers cannot deadlock.
        rows = db.execute("SELECT id, balance, allow_negative FROM accounts "
                          "WHERE id = ANY(%s) ORDER BY id FOR UPDATE",
                          [[t.from_account, t.to_account]]).fetchall()
        accounts = {r[0]: r for r in rows}
        if len(accounts) != 2:
            raise HTTPException(404, "no such account")

        # A second request with the same key waits here, then gets no row back.
        new = db.execute("INSERT INTO transfers (idempotency_key, from_account, to_account, amount) "
                         "VALUES (%s, %s, %s, %s) ON CONFLICT (idempotency_key) DO NOTHING "
                         "RETURNING id", [idempotency_key, *wanted]).fetchone()
        if not new:
            old = db.execute("SELECT id, from_account, to_account, amount FROM transfers "
                             "WHERE idempotency_key = %s", [idempotency_key]).fetchone()
            if old[1:] != wanted:
                raise HTTPException(409, "key already used for a different transfer")
            response.status_code = 200
            return {"transfer_id": old[0], "replayed": True}

        _, balance, allow_negative = accounts[t.from_account]
        if balance < t.amount and not allow_negative:
            raise HTTPException(422, "insufficient funds")  # rolls back the insert above

        for account, amount in ((t.from_account, -t.amount), (t.to_account, t.amount)):
            db.execute("INSERT INTO entries (transfer_id, account_id, amount) VALUES (%s, %s, %s)",
                       [new[0], account, amount])
            db.execute("UPDATE accounts SET balance = balance + %s WHERE id = %s", [amount, account])
    return {"transfer_id": new[0], "replayed": False}

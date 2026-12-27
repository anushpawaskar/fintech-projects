CREATE TABLE IF NOT EXISTS accounts (
    id             TEXT PRIMARY KEY,
    balance        BIGINT NOT NULL DEFAULT 0,   -- paise
    allow_negative BOOLEAN NOT NULL DEFAULT FALSE,
    CHECK (allow_negative OR balance >= 0)
);

CREATE TABLE IF NOT EXISTS transfers (
    id              BIGSERIAL PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    from_account    TEXT NOT NULL REFERENCES accounts(id),
    to_account      TEXT NOT NULL REFERENCES accounts(id),
    amount          BIGINT NOT NULL CHECK (amount > 0),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (from_account <> to_account)
);

CREATE TABLE IF NOT EXISTS entries (
    id          BIGSERIAL PRIMARY KEY,
    transfer_id BIGINT NOT NULL REFERENCES transfers(id),
    account_id  TEXT NOT NULL REFERENCES accounts(id),
    amount      BIGINT NOT NULL              -- negative = debit, positive = credit
);

-- The database itself refuses a transfer whose entries do not sum to zero.
CREATE OR REPLACE FUNCTION check_balanced() RETURNS trigger AS $$
BEGIN
    IF (SELECT SUM(amount) FROM entries WHERE transfer_id = NEW.transfer_id) <> 0 THEN
        RAISE EXCEPTION 'transfer % is unbalanced', NEW.transfer_id;
    END IF;
    RETURN NULL;
END $$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS entries_balanced ON entries;
CREATE CONSTRAINT TRIGGER entries_balanced AFTER INSERT ON entries
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION check_balanced();

-- Money enters the system from here.
INSERT INTO accounts (id, allow_negative) VALUES ('bank', TRUE) ON CONFLICT DO NOTHING;

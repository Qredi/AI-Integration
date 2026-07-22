-- ============================================================
-- Provision the read-only role used by the Qredi agent service.
-- Run once against the target Postgres database (as superuser).
-- ============================================================

-- 1. Role. Rotate the password; never ship the default to prod.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'agent_readonly') THEN
        CREATE ROLE agent_readonly WITH LOGIN PASSWORD 'agent_ro';
    END IF;
END $$;

-- 2. Hard constraints at the role level: read-only + bounded statement timeout.
ALTER ROLE agent_readonly SET default_transaction_read_only = ON;
ALTER ROLE agent_readonly SET statement_timeout = '5s';

-- 3. Schema access (only the public schema, where our tables live).
GRANT USAGE ON SCHEMA public TO agent_readonly;

-- 4. Select ONLY on the two tables the agent may read.
--    Explicitly does NOT include: users, repayments, matches, audit_log.
GRANT SELECT ON qris_transactions TO agent_readonly;
GRANT SELECT ON scores TO agent_readonly;

-- 5. Verify (run manually after applying):
--    SELECT relname FROM pg_class
--    WHERE relkind='r' AND has_table_privilege('agent_readonly', oid, 'SELECT');
--    Expected: only `qris_transactions` and `scores`.
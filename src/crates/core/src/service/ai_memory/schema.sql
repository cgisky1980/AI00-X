PRAGMA foreign_keys = ON;
PRAGMA secure_delete = ON;
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS revoked(id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS deleted_topics(id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS cards(
    id TEXT PRIMARY KEY,
    body TEXT NOT NULL CHECK(json_valid(body) AND json_extract(body,'$.id')=id),
    kind TEXT GENERATED ALWAYS AS (json_extract(body,'$.kind')) STORED,
    scope TEXT GENERATED ALWAYS AS (json_extract(body,'$.scope')) STORED,
    version TEXT GENERATED ALWAYS AS (json_extract(body,'$.updated_at')) STORED
);
CREATE INDEX IF NOT EXISTS card_scope ON cards(scope,kind,version);
CREATE TABLE IF NOT EXISTS revisions(
    id TEXT PRIMARY KEY, card TEXT NOT NULL REFERENCES cards(id) ON DELETE CASCADE,
    body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS revision_card ON revisions(card);
CREATE TABLE IF NOT EXISTS evidence(
    card TEXT NOT NULL REFERENCES cards(id) ON DELETE CASCADE,
    ref TEXT NOT NULL, PRIMARY KEY(card,ref)
);
CREATE INDEX IF NOT EXISTS evidence_ref ON evidence(ref,card);
CREATE TABLE IF NOT EXISTS vectors(
    card TEXT PRIMARY KEY REFERENCES cards(id) ON DELETE CASCADE,
    space TEXT NOT NULL, vector BLOB NOT NULL CHECK(length(vector)=3072)
);
CREATE TABLE IF NOT EXISTS memory_relations(
    card TEXT PRIMARY KEY REFERENCES cards(id) ON DELETE CASCADE,
    version TEXT NOT NULL, extractor TEXT NOT NULL, triple TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS invalidate_relation AFTER UPDATE OF body ON cards BEGIN
    DELETE FROM memory_relations WHERE card=old.id;
END;
CREATE TRIGGER IF NOT EXISTS invalidate_vector AFTER UPDATE OF body ON cards BEGIN
    DELETE FROM vectors WHERE card=old.id;
END;
CREATE TRIGGER IF NOT EXISTS guard_card BEFORE INSERT ON cards BEGIN
    SELECT RAISE(ABORT,'revoked') WHERE EXISTS(SELECT 1 FROM revoked WHERE id=new.id);
END;
CREATE TRIGGER IF NOT EXISTS revoke_card AFTER DELETE ON cards BEGIN
    INSERT OR IGNORE INTO revoked(id) VALUES(old.id);
END;
CREATE TRIGGER IF NOT EXISTS guard_evidence BEFORE INSERT ON evidence BEGIN
    SELECT RAISE(ABORT,'deleted topic') WHERE new.ref LIKE 'topic:%'
        AND EXISTS(SELECT 1 FROM deleted_topics WHERE id=substr(new.ref,7));
END;
CREATE TRIGGER IF NOT EXISTS add_evidence AFTER INSERT ON cards BEGIN
    INSERT OR IGNORE INTO evidence SELECT new.id,value FROM json_each(new.body,'$.evidence');
END;
CREATE TRIGGER IF NOT EXISTS change_evidence AFTER UPDATE OF body ON cards BEGIN
    DELETE FROM evidence WHERE card=old.id;
    INSERT OR IGNORE INTO evidence SELECT new.id,value FROM json_each(new.body,'$.evidence');
END;

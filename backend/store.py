"""Small SQLite persistence layer for the local SafeWalk demonstration."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import base64
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(os.getenv("SAFEWALK_DB", "datasets/processed/safewalk.db"))
ENCRYPTION_ENV = "SAFEWALK_ENCRYPTION_KEY"


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=15)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def initialize() -> None:
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
          password_hash TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), created_at TEXT NOT NULL, expires_at TEXT);
        CREATE TABLE IF NOT EXISTS user_profiles(user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
          display_name TEXT NOT NULL DEFAULT '', preferred_language TEXT NOT NULL DEFAULT 'en', updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS user_preferences(user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
          location_mode TEXT NOT NULL DEFAULT 'ask', precise_location_consent INTEGER NOT NULL DEFAULT 0,
          share_location_consent INTEGER NOT NULL DEFAULT 0, manual_latitude REAL, manual_longitude REAL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS emergency_contacts(id INTEGER PRIMARY KEY AUTOINCREMENT,
          user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, name TEXT NOT NULL,
          phone_e164 TEXT NOT NULL, relationship TEXT NOT NULL DEFAULT '', consent_confirmed INTEGER NOT NULL,
          created_at TEXT NOT NULL, UNIQUE(user_id,phone_e164));
        CREATE TABLE IF NOT EXISTS user_roles(user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
          role TEXT NOT NULL DEFAULT 'user' CHECK(role IN ('user','admin')));
        CREATE TABLE IF NOT EXISTS assistant_sessions(id TEXT PRIMARY KEY, user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
          context_json TEXT NOT NULL DEFAULT '{}', updated_at TEXT NOT NULL, expires_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS reports(id TEXT PRIMARY KEY, user_id INTEGER REFERENCES users(id),
          category TEXT NOT NULL, description TEXT NOT NULL, latitude REAL NOT NULL, longitude REAL NOT NULL,
          severity INTEGER NOT NULL, observed_at TEXT NOT NULL, created_at TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'open', sync_status TEXT NOT NULL DEFAULT 'synced',
          observation_kind TEXT NOT NULL DEFAULT 'environmental', image_label TEXT);
        CREATE TABLE IF NOT EXISTS report_confirmations(report_id TEXT NOT NULL REFERENCES reports(id) ON DELETE CASCADE,
          user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, confirmation TEXT NOT NULL CHECK(confirmation IN ('present','resolved')),
          created_at TEXT NOT NULL, PRIMARY KEY(report_id,user_id));
        CREATE TABLE IF NOT EXISTS ratings(id TEXT PRIMARY KEY, user_id INTEGER REFERENCES users(id),
          latitude REAL NOT NULL, longitude REAL NOT NULL, rating INTEGER NOT NULL, note TEXT NOT NULL DEFAULT '',
          observed_at TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sos_queue(id TEXT PRIMARY KEY, user_id INTEGER REFERENCES users(id),
          latitude REAL, longitude REAL, created_at TEXT NOT NULL, delivery_status TEXT NOT NULL,
          detail TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS stream_events(report_id TEXT PRIMARY KEY, processed_at TEXT NOT NULL, event_json TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS idx_reports_location ON reports(latitude, longitude);
        CREATE INDEX IF NOT EXISTS idx_reports_created ON reports(created_at);
        """)
        db.execute("INSERT OR IGNORE INTO user_roles(user_id,role) SELECT id,'user' FROM users")
        session_columns={row[1] for row in db.execute("PRAGMA table_info(sessions)")}
        if "expires_at" not in session_columns:
            db.execute("ALTER TABLE sessions ADD COLUMN expires_at TEXT")
        migration_expiry=(datetime.now(timezone.utc)+timedelta(days=30)).isoformat()
        db.execute("UPDATE sessions SET expires_at=? WHERE expires_at IS NULL",(migration_expiry,))
        report_columns={row[1] for row in db.execute("PRAGMA table_info(reports)")}
        for column,definition in (("verification_status","TEXT NOT NULL DEFAULT 'unverified'"),
                                  ("verified_by","INTEGER"),("tracking_token_hash","TEXT")):
            if column not in report_columns:
                db.execute(f"ALTER TABLE reports ADD COLUMN {column} {definition}")
        _migrate_account_data(db)
        _migrate_legacy_sessions(db)
        if os.getenv(ENCRYPTION_ENV):
            _encrypt_legacy_private_fields(db)
        elif _has_legacy_plaintext_private_data(db):
            raise RuntimeError(f"Set {ENCRYPTION_ENV} before startup to migrate existing sensitive SQLite fields safely.")


def _add_column(db: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    if column not in {row[1] for row in db.execute(f"PRAGMA table_info({table})")}:
        db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _migrate_account_data(db: sqlite3.Connection) -> None:
    """Apply additive schema changes; keep existing account/report rows intact."""
    db.execute("CREATE TABLE IF NOT EXISTS schema_migrations(version INTEGER PRIMARY KEY,name TEXT NOT NULL,applied_at TEXT NOT NULL)")
    migrations = {
        "users": ("full_name_ciphertext TEXT", "email_ciphertext TEXT", "email_lookup TEXT", "phone_ciphertext TEXT", "phone_lookup TEXT"),
        "user_preferences": ("preferred_travel_modes TEXT NOT NULL DEFAULT '[\"walking\"]'", "accessibility_preferences TEXT NOT NULL DEFAULT '{}'", "route_preferences TEXT NOT NULL DEFAULT '{}'", "manual_location_ciphertext TEXT"),
        "emergency_contacts": ("name_ciphertext TEXT", "phone_ciphertext TEXT", "phone_lookup TEXT", "relationship_ciphertext TEXT"),
        "reports": ("description_ciphertext TEXT", "private_location_ciphertext TEXT"),
        "ratings": ("note_ciphertext TEXT",),
        "sos_queue": ("location_ciphertext TEXT",),
    }
    for table, definitions in migrations.items():
        for definition in definitions:
            column = definition.split()[0]
            _add_column(db, table, column, definition[len(column):].strip())
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_lookup ON users(email_lookup) WHERE email_lookup IS NOT NULL")
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username_nocase ON users(username COLLATE NOCASE)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user_expiry ON sessions(user_id,expires_at)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_contacts_user ON emergency_contacts(user_id,id)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_sos_user_created ON sos_queue(user_id,created_at DESC)")
    db.execute("CREATE TABLE IF NOT EXISTS private_records(id TEXT PRIMARY KEY,user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,record_type TEXT NOT NULL CHECK(record_type IN ('period','symptom','mood')),payload_ciphertext TEXT NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_private_records_user_created ON private_records(user_id,created_at DESC)")
    db.execute("INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(1,'encrypted profiles and private records',?)", (now(),))


def _has_legacy_plaintext_private_data(db: sqlite3.Connection) -> bool:
    checks=("SELECT 1 FROM user_profiles p LEFT JOIN users u ON u.id=p.user_id WHERE p.display_name!='' AND u.full_name_ciphertext IS NULL LIMIT 1",
            "SELECT 1 FROM emergency_contacts WHERE phone_ciphertext IS NULL LIMIT 1",
            "SELECT 1 FROM reports WHERE description!='' AND description_ciphertext IS NULL LIMIT 1",
            "SELECT 1 FROM ratings WHERE note!='' AND note_ciphertext IS NULL LIMIT 1",
            "SELECT 1 FROM user_preferences WHERE manual_latitude IS NOT NULL OR manual_longitude IS NOT NULL LIMIT 1",
            "SELECT 1 FROM sos_queue WHERE latitude IS NOT NULL AND longitude IS NOT NULL AND location_ciphertext IS NULL LIMIT 1",
            "SELECT 1 FROM reports WHERE observation_kind='crime_report' AND (latitude!=0 OR longitude!=0) AND private_location_ciphertext IS NULL LIMIT 1")
    return any(db.execute(query).fetchone() for query in checks)


def _migrate_legacy_sessions(db: sqlite3.Connection) -> None:
    """Replace persisted bearer tokens with SHA-256 digests without invalidating clients."""
    for row in db.execute("SELECT token FROM sessions").fetchall():
        token = row["token"]
        if len(token) != 64 or any(char not in "0123456789abcdef" for char in token.lower()):
            db.execute("UPDATE sessions SET token=? WHERE token=?", (hashlib.sha256(token.encode()).hexdigest(), token))


def _fernet():
    key = os.getenv(ENCRYPTION_ENV, "").strip()
    if not key:
        raise RuntimeError(f"Set {ENCRYPTION_ENV} to a stable Fernet key before storing sensitive account data.")
    try:
        from cryptography.fernet import Fernet
        return Fernet(key.encode()), base64.urlsafe_b64decode(key.encode())
    except Exception as exc:
        raise RuntimeError(f"{ENCRYPTION_ENV} is not a valid Fernet key.") from exc


def encrypt_sensitive(value: str) -> str:
    cipher, _ = _fernet()
    return cipher.encrypt(value.encode("utf-8")).decode("ascii")


def decrypt_sensitive(value: str) -> str:
    cipher, _ = _fernet()
    try:
        return cipher.decrypt(value.encode("ascii")).decode("utf-8")
    except Exception as exc:
        raise RuntimeError("Sensitive data could not be decrypted. Verify SAFEWALK_ENCRYPTION_KEY.") from exc


def sensitive_lookup(kind: str, value: str) -> str:
    _, key = _fernet()
    return hmac.new(key, f"{kind}:{value.strip().casefold()}".encode("utf-8"), hashlib.sha256).hexdigest()


def _encrypt_legacy_private_fields(db: sqlite3.Connection) -> None:
    """Encrypt legacy plaintext values in place while retaining compatibility columns."""
    for row in db.execute("SELECT u.id,p.display_name,u.full_name_ciphertext FROM users u JOIN user_profiles p ON p.user_id=u.id WHERE p.display_name!=''").fetchall():
        if not row["full_name_ciphertext"]:
            db.execute("UPDATE users SET full_name_ciphertext=? WHERE id=?", (encrypt_sensitive(row["display_name"]), row["id"]))
            db.execute("UPDATE user_profiles SET display_name='' WHERE user_id=?", (row["id"],))
    for row in db.execute("SELECT id,user_id,name,phone_e164,relationship,name_ciphertext FROM emergency_contacts WHERE phone_ciphertext IS NULL").fetchall():
        digest=sensitive_lookup("contact-phone", row["phone_e164"])
        db.execute("UPDATE emergency_contacts SET name_ciphertext=?,phone_ciphertext=?,phone_lookup=?,relationship_ciphertext=?,name='Encrypted contact',phone_e164=?,relationship='' WHERE id=?",
                   (encrypt_sensitive(row["name"]),encrypt_sensitive(row["phone_e164"]),digest,
                    encrypt_sensitive(row["relationship"]),f"enc:{row['user_id']}:{digest}",row["id"]))
    for row in db.execute("SELECT id,description FROM reports WHERE description_ciphertext IS NULL AND description!=''").fetchall():
        db.execute("UPDATE reports SET description_ciphertext=?,description='' WHERE id=?", (encrypt_sensitive(row["description"]), row["id"]))
    for row in db.execute("SELECT id,note FROM ratings WHERE note_ciphertext IS NULL AND note!=''").fetchall():
        db.execute("UPDATE ratings SET note_ciphertext=?,note='' WHERE id=?", (encrypt_sensitive(row["note"]), row["id"]))
    for row in db.execute("SELECT user_id,manual_latitude,manual_longitude,manual_location_ciphertext FROM user_preferences WHERE manual_latitude IS NOT NULL OR manual_longitude IS NOT NULL").fetchall():
        if not row["manual_location_ciphertext"]:
            payload=json.dumps({"latitude":row["manual_latitude"],"longitude":row["manual_longitude"]},separators=(",",":"))
            db.execute("UPDATE user_preferences SET manual_location_ciphertext=?,manual_latitude=NULL,manual_longitude=NULL WHERE user_id=?",(encrypt_sensitive(payload),row["user_id"]))
    for row in db.execute("SELECT id,latitude,longitude,private_location_ciphertext FROM reports WHERE observation_kind='crime_report' AND private_location_ciphertext IS NULL AND (latitude!=0 OR longitude!=0)").fetchall():
        payload=json.dumps({"latitude":row["latitude"],"longitude":row["longitude"]},separators=(",",":"))
        db.execute("UPDATE reports SET private_location_ciphertext=?,latitude=0,longitude=0 WHERE id=?",(encrypt_sensitive(payload),row["id"]))
    for row in db.execute("SELECT id,latitude,longitude,location_ciphertext FROM sos_queue WHERE latitude IS NOT NULL AND longitude IS NOT NULL").fetchall():
        if not row["location_ciphertext"]:
            payload=json.dumps({"latitude":row["latitude"],"longitude":row["longitude"]},separators=(",",":"))
            db.execute("UPDATE sos_queue SET location_ciphertext=?,latitude=NULL,longitude=NULL WHERE id=?",(encrypt_sensitive(payload),row["id"]))


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 240_000)
    return f"{salt.hex()}:{digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    salt_hex, digest_hex = encoded.split(":", 1)
    return secrets.compare_digest(hash_password(password, bytes.fromhex(salt_hex)), f"{salt_hex}:{digest_hex}")


def as_dict(row: sqlite3.Row) -> dict[str, Any]:
    value = dict(row)
    for key in ("latitude", "longitude"):
        if key in value and value[key] is not None:
            value[key] = float(value[key])
    return value

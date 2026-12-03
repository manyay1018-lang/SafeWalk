"""FastAPI application for the offline-first SafeWalk AI demonstrator."""
from __future__ import annotations

import json
import hashlib
import math
import os
import re
import secrets
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import Cookie, Depends, FastAPI, File, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from backend import assistant as assistant_rules, store
from backend.road_detection import detect_road_damage
from deep_learning.infer import infer_image_bytes
from deep_learning.pune_experimental_inference import (
    EXPERIMENTAL_WARNING as FOOTPATH_EXPERIMENTAL_WARNING,
    experimental_footpath_status,
    infer_footpath_experimental,
)

app = FastAPI(title="SafeWalk AI", version="0.1.0", description="Offline-first Bengaluru mobility conditions demonstrator")
ROADS_PATH = Path(os.getenv("SAFEWALK_ROADS", "datasets/raw/bengaluru_roads.geojson"))
ROAD_DB_PATH = Path(os.getenv("SAFEWALK_ROAD_DB", "datasets/processed/roads.sqlite"))


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=48, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)


class LoginInput(BaseModel):
    username: Optional[str] = Field(default=None, min_length=3, max_length=48, pattern=r"^[A-Za-z0-9_.-]+$")
    email: Optional[str] = Field(default=None, min_length=6, max_length=254)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value):
        if value is None:
            return value
        value=value.strip().casefold()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            raise ValueError("Enter a valid email address.")
        return value

    @model_validator(mode="after")
    def require_login_name(self):
        if not self.username and not self.email:
            raise ValueError("Enter your username or email address.")
        return self


class RegistrationInput(BaseModel):
    full_name: str = Field(min_length=1, max_length=120)
    username: str = Field(min_length=3, max_length=48, pattern=r"^[A-Za-z0-9_.-]+$")
    email: str = Field(min_length=6, max_length=254)
    phone_e164: str = Field(pattern=r"^\+[1-9]\d{7,14}$")
    password: str = Field(min_length=10, max_length=128)
    confirm_password: str = Field(min_length=10, max_length=128)

    @field_validator("full_name")
    @classmethod
    def normalize_name(cls, value):
        value=" ".join(value.split())
        if not value:
            raise ValueError("Enter your full name.")
        return value

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value):
        value=value.strip().casefold()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            raise ValueError("Enter a valid email address.")
        return value

    @model_validator(mode="after")
    def passwords_match(self):
        if self.password != self.confirm_password:
            raise ValueError("Password and confirmation do not match.")
        return self


class ReportInput(BaseModel):
    category: str = Field(min_length=2, max_length=64)
    description: str = Field(default="", max_length=1000)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    severity: int = Field(default=2, ge=1, le=5)
    observed_at: Optional[str] = Field(default=None,max_length=64)
    observation_kind: str = Field(default="environmental", pattern="^(environmental|crime_report)$")
    image_label: Optional[str] = Field(default=None,max_length=120)
    anonymous: bool = False

    @field_validator("category")
    @classmethod
    def normalize_category(cls,value):
        value=" ".join(value.split())
        if not value: raise ValueError("Choose a report category.")
        return value

    @field_validator("observed_at")
    @classmethod
    def validate_observed_at(cls,value):
        if value is None:return value
        try: datetime.fromisoformat(value.replace("Z","+00:00"))
        except ValueError as exc: raise ValueError("Incident time must be a valid ISO date/time.") from exc
        return value


class PrivateRecordInput(BaseModel):
    record_type: Literal["period","symptom","mood"]
    data: dict[str, Any]

    @model_validator(mode="after")
    def validate_private_payload(self):
        if len(json.dumps(self.data,ensure_ascii=False))>2000:
            raise ValueError("Private record is too large.")
        if self.record_type=="period":
            try: datetime.strptime(str(self.data.get("last_period_start","")),"%Y-%m-%d")
            except ValueError:
                raise ValueError("Enter a valid period start date.")
            days=self.data.get("cycle_days")
            if not isinstance(days,int) or not 21<=days<=35:
                raise ValueError("Cycle length must be between 21 and 35 days.")
        elif self.record_type=="symptom":
            note=self.data.get("note")
            if not isinstance(note,str) or not note.strip() or len(note)>500:
                raise ValueError("Symptom note must contain 1 to 500 characters.")
        elif self.record_type=="mood":
            mood=self.data.get("mood")
            if not isinstance(mood,str) or mood not in {"Calm","Okay","Anxious","Lonely","Overwhelmed","Unsafe"}:
                raise ValueError("Choose a supported wellbeing check-in.")
        return self


class WellnessJournalInput(BaseModel):
    mood: Literal["Happy","Calm","Okay","Lonely","Anxious","Sad","Stressed","Overwhelmed","Unsafe"]
    entry_date: Optional[str] = None
    text: str = Field(default="",max_length=2000)
    tags: list[str] = Field(default_factory=list,max_length=5)
    consent_confirmed: bool

    @field_validator("text")
    @classmethod
    def normalize_journal_text(cls,value):
        return value.strip()

    @field_validator("entry_date")
    @classmethod
    def validate_entry_date(cls,value):
        if value is not None:
            try: datetime.strptime(value,"%Y-%m-%d")
            except ValueError as exc: raise ValueError("Journal date must use YYYY-MM-DD.") from exc
        return value

    @field_validator("tags")
    @classmethod
    def validate_journal_tags(cls,value):
        allowed={"stress","loneliness","happiness","anxiety","gratitude"}
        if any(tag not in allowed for tag in value):
            raise ValueError("Choose tags from the provided list.")
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def require_journal_consent(self):
        if self.consent_confirmed is not True:
            raise ValueError("Confirm consent before saving a private journal entry.")
        return self


class RatingInput(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    rating: int = Field(ge=1, le=5)
    note: str = Field(default="", max_length=500)
    observed_at: Optional[str] = None
    location_label: str = Field(default="Selected area", max_length=100)
    lighting: Optional[Literal["good","poor","not_sure"]] = None
    footpath: Optional[Literal["good","poor","not_available","not_sure"]] = None
    crowd: Optional[Literal["busy","moderate","isolated","not_sure"]] = None
    visibility: Optional[Literal["good","poor","not_sure"]] = None
    transit: Optional[Literal["convenient","limited","not_sure"]] = None
    travel_context: Optional[Literal["walking","bus","metro","auto_cab"]] = None


class SOSInput(BaseModel):
    latitude: Optional[float] = Field(default=None, ge=-90, le=90)
    longitude: Optional[float] = Field(default=None, ge=-180, le=180)
    share_location_consent: bool = False


class ProfileUpdate(BaseModel):
    display_name: str = Field(default="", max_length=80)
    full_name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    preferred_language: str = Field(default="en", min_length=2, max_length=12)


class PreferenceUpdate(BaseModel):
    location_mode: Literal["ask","manual","current","disabled"] = "ask"
    precise_location_consent: bool = False
    share_location_consent: bool = False
    manual_latitude: Optional[float] = Field(default=None,ge=-90,le=90)
    manual_longitude: Optional[float] = Field(default=None,ge=-180,le=180)
    preferred_travel_modes: list[Literal["walking","bus","metro","mixed"]] = Field(default_factory=lambda:["walking"],max_length=4)
    accessibility_preferences: dict[str, bool] = Field(default_factory=dict)
    route_preferences: dict[str, str | bool | int] = Field(default_factory=dict)


class EmergencyContactInput(BaseModel):
    name: str = Field(min_length=1,max_length=80)
    phone_e164: str = Field(pattern=r"^\+[1-9]\d{7,14}$")
    relationship: str = Field(default="",max_length=40)
    consent_confirmed: bool


_COMPANION_WINDOWS = {
    "morning": "any_morning", "any morning": "any_morning", "any_morning": "any_morning",
    "weekday morning": "weekday_morning", "weekday mornings": "weekday_morning", "weekday_morning": "weekday_morning",
    "weekend morning": "weekend_morning", "weekend mornings": "weekend_morning", "weekend_morning": "weekend_morning",
    "afternoon": "any_afternoon", "any afternoon": "any_afternoon", "any_afternoon": "any_afternoon",
    "weekday afternoon": "weekday_afternoon", "weekday afternoons": "weekday_afternoon", "weekday_afternoon": "weekday_afternoon",
    "weekend afternoon": "weekend_afternoon", "weekend afternoons": "weekend_afternoon", "weekend_afternoon": "weekend_afternoon",
    "evening": "any_evening", "any evening": "any_evening", "any_evening": "any_evening",
    "weekday evening": "weekday_evening", "weekday evenings": "weekday_evening", "weekday_evening": "weekday_evening",
    "after work": "weekday_evening", "weekend evening": "weekend_evening", "weekend evenings": "weekend_evening", "weekend_evening": "weekend_evening",
}


def _clean_public_alias(value: str) -> str:
    value=" ".join(value.split())
    if (re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+",value)
            or re.search(r"(?:\+?\d[\d ()-]{7,}\d)",value)
            or re.search(r"\b-?\d{1,2}\.\d{4,}\s*,\s*-?\d{1,3}\.\d{4,}\b",value)
            or re.match(r"^\s*#?\d+[/-]?\w*\s+.+\b(?:street|st|road|rd|lane|ln|avenue|ave|apartment|apt|flat|house|plot)\b",value,re.I)):
        raise ValueError("Use a non-identifying alias. Do not include contact details, an address, or coordinates.")
    return value


def normalize_companion_window(value: str) -> str:
    normalized=" ".join(value.casefold().replace("_", " ").split())
    if re.search(r"(?:\b\d{1,2}:\d{2}\b|\b\d{1,2}\s*(?:am|pm)\b)", normalized):
        raise ValueError("Use a broad departure window, not an exact time.")
    try:
        return _COMPANION_WINDOWS[normalized].replace("_", " ")
    except KeyError as exc:
        raise ValueError("Choose a broad morning, afternoon, or evening window, optionally on weekdays or weekends.") from exc


def _companion_window_parts(value: str) -> tuple[set[str], str]:
    canonical=normalize_companion_window(value)
    parts=canonical.split()
    if parts[0]=="any":
        return {"weekday", "weekend"}, parts[1]
    return {parts[0]}, parts[1]


class CompanionProfileInput(BaseModel):
    opted_in: bool
    alias: str = Field(default="", max_length=40)
    women_only_confirmed: bool = False

    @field_validator("alias")
    @classmethod
    def clean_alias(cls, value):
        return _clean_public_alias(value)

    @model_validator(mode="after")
    def require_women_only_confirmation(self):
        if self.opted_in:
            if len(self.alias)<2: raise ValueError("Enter a display alias with at least two characters.")
            if not self.women_only_confirmed:
                raise ValueError("Confirm that you self-identify as a woman to join women-only companion discovery.")
        return self


class CompanionTripInput(BaseModel):
    destination_area: str = Field(min_length=3, max_length=80)
    departure_window: str = Field(min_length=2, max_length=40)

    @field_validator("destination_area", "departure_window")
    @classmethod
    def clean_text(cls, value):
        value=" ".join(value.split())
        if len(value)<2:raise ValueError("Enter at least two non-space characters.")
        return value

    @field_validator("destination_area")
    @classmethod
    def require_broad_area(cls, value):
        if (re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+",value) or re.search(r"(?:\+?\d[\d ()-]{7,}\d)",value)
                or re.search(r"\b\d{5,6}\b",value) or re.search(r"\b-?\d{1,2}\.\d{4,}\s*,\s*-?\d{1,3}\.\d{4,}\b",value)
                or re.match(r"^\s*#?\d+[/-]?\w*\s+.+\b(?:street|st|road|rd|lane|ln|avenue|ave|apartment|apt|flat|house|plot)\b",value,re.I)):
            raise ValueError("Enter a broad neighborhood or area only; do not include an address, phone number, email, postal code, or coordinates.")
        return value

    @field_validator("departure_window")
    @classmethod
    def require_broad_window(cls, value):
        return normalize_companion_window(value)


class CompanionRequestDecision(BaseModel):
    status: Literal["accepted", "rejected"]


class CompanionMessageInput(BaseModel):
    message: str = Field(min_length=1, max_length=500)

    @field_validator("message")
    @classmethod
    def clean_message(cls,value):
        value=value.strip()
        if not value: raise ValueError("Message cannot be empty.")
        return value


class CompanionModerationInput(BaseModel):
    reason: str = Field(min_length=5, max_length=500)

    @field_validator("reason")
    @classmethod
    def clean_reason(cls, value):
        return value.strip()


class KindnessPreferenceInput(BaseModel):
    opted_in: bool
    alias: str = Field(default="", max_length=40)

    @field_validator("alias")
    @classmethod
    def clean_alias(cls,value):
        return _clean_public_alias(value)


class KindnessRequestInput(BaseModel):
    category: Literal["lonely","anxious","stressed","difficult_day","listen","encouragement"]
    use_alias: bool = False


class KindnessOfferDecision(BaseModel):
    status: Literal["accepted","rejected"]


class KindnessReportInput(BaseModel):
    reason: str = Field(min_length=5,max_length=500)

    @field_validator("reason")
    @classmethod
    def clean_reason(cls,value):
        return value.strip()


class HealthSupportInput(BaseModel):
    topic: Literal["cycle_tracking", "sexual_health", "wellbeing", "crisis"]


class ReportStatusUpdate(BaseModel):
    status: Literal["open", "under_review", "resolved"]
    note: str = Field(default="", max_length=1000)
    safe_for_reporter: bool = False


class ReportVerificationUpdate(BaseModel):
    verification_status: Literal["unverified","verified","rejected"]
    note: str = Field(default="", max_length=1000)
    safe_for_reporter: bool = False


class ReportConfirmationInput(BaseModel):
    confirmation: Literal["present","resolved"]


class AssistantChatInput(BaseModel):
    message: str = Field(min_length=1,max_length=1000)
    session_id: Optional[str] = Field(default=None,max_length=64)
    origin_latitude: Optional[float] = Field(default=None,ge=-90,le=90)
    origin_longitude: Optional[float] = Field(default=None,ge=-180,le=180)
    destination_latitude: Optional[float] = Field(default=None,ge=-90,le=90)
    destination_longitude: Optional[float] = Field(default=None,ge=-180,le=180)
    location_source: Literal["none","manual","current"] = "none"
    location_consent: bool = False
    preference: Optional[Literal["balanced","shortest","main_roads","condition","reported_conditions"]] = None


@app.on_event("startup")
def startup() -> None:
    store.initialize()
    bootstrap_owner_account()


def bootstrap_owner_account() -> None:
    """Provision the sole owner from private environment configuration."""
    email=os.getenv("SAFEWALK_ADMIN_EMAIL","").strip().casefold()
    password=os.getenv("SAFEWALK_ADMIN_PASSWORD","")
    # Revoke manually inserted/legacy admin roles before granting the configured owner.
    with store.connect() as db:
        db.execute("UPDATE user_roles SET role='user' WHERE role='admin'")
    if not email and not password:
        return
    if not email or not password:
        raise RuntimeError("Owner setup needs both SAFEWALK_ADMIN_EMAIL and SAFEWALK_ADMIN_PASSWORD. Set both in the private .env file.")
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+",email):
        raise RuntimeError("SAFEWALK_ADMIN_EMAIL must be a valid email address.")
    if len(password)<12 or len(password)>128:
        raise RuntimeError("SAFEWALK_ADMIN_PASSWORD must contain 12 to 128 characters.")
    try:
        email_lookup=store.sensitive_lookup("email",email)
        email_ciphertext=store.encrypt_sensitive(email)
    except RuntimeError as exc:
        raise RuntimeError(f"Owner setup cannot encrypt the owner account: {exc}") from exc
    with store.connect() as db:
        row=db.execute("SELECT id FROM users WHERE email_lookup=?",(email_lookup,)).fetchone()
        if row:
            owner_id=int(row["id"])
            db.execute("UPDATE users SET password_hash=?,email_ciphertext=? WHERE id=?",
                       (store.hash_password(password),email_ciphertext,owner_id))
        else:
            username="safewalk-owner"
            if db.execute("SELECT 1 FROM users WHERE lower(username)=lower(?)",(username,)).fetchone():
                username=f"safewalk-owner-{email_lookup[:8]}"
            cur=db.execute("INSERT INTO users(username,password_hash,created_at,email_ciphertext,email_lookup) VALUES(?,?,?,?,?)",
                           (username,store.hash_password(password),store.now(),email_ciphertext,email_lookup))
            owner_id=int(cur.lastrowid)
            stamp=store.now()
            db.execute("INSERT INTO user_profiles(user_id,display_name,updated_at) VALUES(?,?,?)",(owner_id,"Project owner",stamp))
            db.execute("INSERT INTO user_preferences(user_id,updated_at) VALUES(?,?)",(owner_id,stamp))
        db.execute("INSERT INTO user_roles(user_id,role) VALUES(?,'admin') ON CONFLICT(user_id) DO UPDATE SET role='admin'",(owner_id,))


def _session_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def current_user(authorization: Optional[str] = Header(default=None),
                 safewalk_session: Optional[str] = Cookie(default=None)) -> Optional[int]:
    token=safewalk_session if isinstance(safewalk_session,str) else None
    if not token and authorization and authorization.lower().startswith("bearer "):
        token=authorization.split(" ",1)[1].strip()
    if not token:
        return None
    with store.connect() as db:
        row = db.execute("SELECT user_id,expires_at FROM sessions WHERE token=?", (_session_digest(token),)).fetchone()
        if row and row["expires_at"] and row["expires_at"]<=store.now():
            db.execute("DELETE FROM sessions WHERE token=?",(_session_digest(token),))
            return None
    return int(row["user_id"]) if row else None


def require_user(user_id: Optional[int] = Depends(current_user)) -> int:
    if user_id is None:
        raise HTTPException(401, "Register or log in to use this action")
    return user_id


def require_admin(user_id: int = Depends(require_user)) -> int:
    with store.connect() as db:
        row=db.execute("SELECT role FROM user_roles WHERE user_id=?",(user_id,)).fetchone()
    if not row or row["role"]!="admin":
        raise HTTPException(403,"Administrator access is required")
    return user_id


def ensure_user_settings(user_id: int) -> None:
    with store.connect() as db:
        stamp=store.now()
        db.execute("INSERT OR IGNORE INTO user_profiles(user_id,display_name,updated_at) VALUES(?,?,?)",(user_id,"",stamp))
        db.execute("INSERT OR IGNORE INTO user_preferences(user_id,updated_at) VALUES(?,?)",(user_id,stamp))


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    path = Path("web/index.html")
    if path.exists():
        return path.read_text(encoding="utf-8")
    return "<h1>SafeWalk AI</h1><p>Dashboard files are missing.</p>"


@app.get("/service-worker.js")
def service_worker():
    path=Path("web/service-worker.js")
    if not path.exists(): raise HTTPException(404,"Offline app shell is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/travel-places.js")
def travel_places_script():
    path=Path("web/travel_places.js")
    if not path.exists(): raise HTTPException(404,"Travel search client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/location-picker.js")
def location_picker_script():
    path=Path("web/location_picker.js")
    if not path.exists(): raise HTTPException(404,"Map picker client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/nearby-places.js")
def nearby_places_script():
    path=Path("web/nearby_places.js")
    if not path.exists(): raise HTTPException(404,"Nearby places client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/nearby_app.js")
def nearby_app_script():
    path=Path("web/nearby_app.js")
    if not path.exists(): raise HTTPException(404,"Nearby search client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/companion_app.js")
def companion_app_script():
    path=Path("web/companion_app.js")
    if not path.exists(): raise HTTPException(404,"Companion client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/report_app.js")
def report_app_script():
    path=Path("web/report_app.js")
    if not path.exists(): raise HTTPException(404,"Report client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/offline_reports.js")
def offline_reports_script():
    path=Path("web/offline_reports.js")
    if not path.exists(): raise HTTPException(404,"Offline report queue client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/health_support.js")
def health_support_script():
    path=Path("web/health_support.js")
    if not path.exists(): raise HTTPException(404,"Health information client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/admin_controls.js")
def admin_controls_script():
    path=Path("web/admin_controls.js")
    if not path.exists(): raise HTTPException(404,"Admin client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/map_repair.js")
def map_repair_script():
    path=Path("web/map_repair.js")
    if not path.exists(): raise HTTPException(404,"Map repair client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/wellness_calendar.js")
def wellness_calendar_script():
    path=Path("web/wellness_calendar.js")
    if not path.exists(): raise HTTPException(404,"Wellness calendar client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/my_reports_app.js")
def my_reports_app_script():
    path=Path("web/my_reports_app.js")
    if not path.exists(): raise HTTPException(404,"My Reports client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/community_feedback.js")
def community_feedback_script():
    path=Path("web/community_feedback.js")
    if not path.exists(): raise HTTPException(404,"Community feedback client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/kindness_app.js")
def kindness_app_script():
    path=Path("web/kindness_app.js")
    if not path.exists(): raise HTTPException(404,"Kindness Corner client is unavailable")
    return FileResponse(path,media_type="application/javascript",headers={"Cache-Control":"no-cache"})


@app.get("/api/map/config")
def map_config() -> dict:
    return {"tile_url": os.getenv("SAFEWALK_MAP_TILE_URL", "https://tile.openstreetmap.org/{z}/{x}/{y}.png"),
            "attribution": '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'}


@app.get("/api/status")
def status() -> dict:
    owner_configured=bool(os.getenv("SAFEWALK_ADMIN_EMAIL","").strip() and os.getenv("SAFEWALK_ADMIN_PASSWORD",""))
    return {"service": "online", "database": str(store.DB_PATH), "road_data": "available" if ROADS_PATH.exists() else "missing",
            "road_graph_imported": ROAD_DB_PATH.exists(),
            "owner_setup": "configured" if owner_configured else "required: set SAFEWALK_ADMIN_EMAIL and SAFEWALK_ADMIN_PASSWORD in .env, then restart",
            "sos_delivery": "No remote channel configured; SOS events are stored locally only."}


@app.get("/api/dashboard")
def dashboard(user_id: Optional[int] = Depends(current_user)) -> dict:
    """Return public environmental totals and only the signed-in user's private totals."""
    with store.connect() as db:
        environmental_count = db.execute(
            "SELECT COUNT(*) FROM reports WHERE observation_kind='environmental'"
        ).fetchone()[0]
        if user_id is None:
            personal = {"reports": 0, "ratings": 0, "sos_events": 0}
            rows = db.execute(
                "SELECT id,category,latitude,longitude,severity,observed_at,status,verification_status "
                "FROM reports WHERE observation_kind='environmental' AND verification_status!='rejected' "
                "ORDER BY created_at DESC LIMIT 5"
            ).fetchall()
        else:
            personal = {
                "reports": db.execute("SELECT COUNT(*) FROM reports WHERE user_id=?", (user_id,)).fetchone()[0],
                "ratings": db.execute("SELECT COUNT(*) FROM ratings WHERE user_id=?", (user_id,)).fetchone()[0],
                "sos_events": db.execute("SELECT COUNT(*) FROM sos_queue WHERE user_id=?", (user_id,)).fetchone()[0],
            }
            rows = db.execute(
                "SELECT id,category,latitude,longitude,severity,observed_at,status,verification_status "
                "FROM reports WHERE (observation_kind='environmental' AND verification_status!='rejected') "
                "OR user_id=? ORDER BY created_at DESC LIMIT 5", (user_id,)
            ).fetchall()
    return {
        "service": "online",
        "authenticated": user_id is not None,
        "community_environmental_reports": environmental_count,
        "personal": personal,
        "recent_reports": [store.as_dict(row) for row in rows],
        "limitations": ["Report totals are community observations, not confirmed incident rates.",
                       "Missing reports do not imply that an area is safe."],
    }


def register(body: RegistrationInput | Credentials) -> dict:
    full_name=""
    email_ciphertext=email_lookup=phone_ciphertext=phone_lookup=None
    if isinstance(body,RegistrationInput):
        full_name=body.full_name
        try:
            email_ciphertext=store.encrypt_sensitive(body.email)
            email_lookup=store.sensitive_lookup("email",body.email)
            phone_ciphertext=store.encrypt_sensitive(body.phone_e164)
            phone_lookup=store.sensitive_lookup("user-phone",body.phone_e164)
        except RuntimeError as exc:
            raise HTTPException(503,str(exc)) from exc
    with store.connect() as db:
        if db.execute("SELECT 1 FROM users WHERE lower(username)=lower(?)",(body.username,)).fetchone():
            raise HTTPException(409,"Username is already registered")
        if email_lookup and db.execute("SELECT 1 FROM users WHERE email_lookup=?",(email_lookup,)).fetchone():
            raise HTTPException(409,"Email address is already registered")
        try:
            cur=db.execute("INSERT INTO users(username,password_hash,created_at,full_name_ciphertext,email_ciphertext,email_lookup,phone_ciphertext,phone_lookup) VALUES(?,?,?,?,?,?,?,?)",
                           (body.username,store.hash_password(body.password),store.now(),
                            store.encrypt_sensitive(full_name) if full_name else None,email_ciphertext,email_lookup,phone_ciphertext,phone_lookup))
            # Public registration can never assign an owner or administrator role.
            role="user"
            db.execute("INSERT INTO user_roles(user_id,role) VALUES(?,?)",(cur.lastrowid,role))
            db.execute("INSERT INTO user_profiles(user_id,display_name,updated_at) VALUES(?,?,?)",(cur.lastrowid,"",store.now()))
            db.execute("INSERT INTO user_preferences(user_id,updated_at) VALUES(?,?)",(cur.lastrowid,store.now()))
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409,"Username or email address is already registered") from exc
    return {"user_id":cur.lastrowid,"username":body.username}


@app.post("/api/register",status_code=201)
def register_endpoint(body: RegistrationInput) -> dict:
    return register(body)


def login(body: Credentials | LoginInput) -> dict:
    with store.connect() as db:
        email=getattr(body,"email",None)
        if email:
            try: lookup=store.sensitive_lookup("email",email)
            except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
            row=db.execute("SELECT id,password_hash FROM users WHERE email_lookup=?",(lookup,)).fetchone()
        else:
            row=db.execute("SELECT id,password_hash FROM users WHERE lower(username)=lower(?)",(body.username,)).fetchone()
        if not row or not store.verify_password(body.password,row["password_hash"]):
            raise HTTPException(401,"Invalid username/email or password")
        token=secrets.token_urlsafe(32)
        created=store.now();expires=(datetime.now(timezone.utc)+timedelta(days=30)).isoformat()
        db.execute("INSERT INTO sessions(token,user_id,created_at,expires_at) VALUES(?,?,?,?)",(_session_digest(token),row["id"],created,expires))
    return {"access_token":token,"token_type":"bearer"}


@app.post("/api/login")
def login_endpoint(body: LoginInput,request: Request,response: Response) -> dict:
    result=login(body)
    response.set_cookie("safewalk_session",result["access_token"],max_age=30*24*60*60,
                        httponly=True,secure=request.url.scheme=="https",samesite="strict",path="/")
    return {"status":"authenticated","token_type":"cookie"}


@app.post("/api/session/upgrade")
def upgrade_legacy_session(request: Request,response: Response,user_id: int=Depends(require_user),
                           authorization: Optional[str]=Header(default=None),safewalk_session: Optional[str]=Cookie(default=None)) -> dict:
    token=safewalk_session or (authorization.split(" ",1)[1].strip() if authorization else "")
    response.set_cookie("safewalk_session",token,max_age=30*24*60*60,httponly=True,
                        secure=request.url.scheme=="https",samesite="strict",path="/")
    return {"status":"upgraded","user_id":user_id}


@app.post("/api/logout")
def logout(response: Response,user_id: int = Depends(require_user),authorization: Optional[str] = Header(default=None),
           safewalk_session: Optional[str] = Cookie(default=None)) -> dict:
    token=safewalk_session or (authorization.split(" ",1)[1].strip() if authorization else "")
    with store.connect() as db:
        db.execute("DELETE FROM sessions WHERE token=? AND user_id=?",(_session_digest(token),user_id))
    response.delete_cookie("safewalk_session",path="/",httponly=True,samesite="strict")
    return {"status":"logged_out"}


@app.get("/api/me")
def get_me(user_id: int = Depends(require_user)) -> dict:
    ensure_user_settings(user_id)
    with store.connect() as db:
        row=db.execute("SELECT u.id,u.username,u.full_name_ciphertext,u.email_ciphertext,u.phone_ciphertext,p.display_name,p.preferred_language,p.updated_at FROM users u JOIN user_profiles p ON p.user_id=u.id WHERE u.id=?",(user_id,)).fetchone()
        role=db.execute("SELECT role FROM user_roles WHERE user_id=?",(user_id,)).fetchone()
    result=dict(row)
    for field in ("full_name","email","phone_e164"):
        ciphertext=result.pop({"full_name":"full_name_ciphertext","email":"email_ciphertext","phone_e164":"phone_ciphertext"}[field])
        try: result[field]=store.decrypt_sensitive(ciphertext) if ciphertext else None
        except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    if not result["full_name"]: result["full_name"]=result["display_name"]
    result["display_name"]=result["full_name"] or ""
    return {**result,"role":role[0] if role else "user"}


@app.patch("/api/profile")
def update_profile(body: ProfileUpdate, user_id: int = Depends(require_user)) -> dict:
    ensure_user_settings(user_id)
    name=(body.full_name if body.full_name is not None else body.display_name).strip()
    try: encrypted_name=store.encrypt_sensitive(name) if name else None
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    with store.connect() as db:
        db.execute("UPDATE user_profiles SET display_name='',preferred_language=?,updated_at=? WHERE user_id=?",
                   (body.preferred_language,store.now(),user_id))
        db.execute("UPDATE users SET full_name_ciphertext=? WHERE id=?",(encrypted_name,user_id))
    return get_me(user_id)


@app.get("/api/preferences")
def get_preferences(user_id: int = Depends(require_user)) -> dict:
    ensure_user_settings(user_id)
    with store.connect() as db:
        row=db.execute("SELECT location_mode,precise_location_consent,share_location_consent,manual_latitude,manual_longitude,manual_location_ciphertext,preferred_travel_modes,accessibility_preferences,route_preferences FROM user_preferences WHERE user_id=?",(user_id,)).fetchone()
    result=dict(row)
    ciphertext=result.pop("manual_location_ciphertext")
    if ciphertext:
        try: location=json.loads(store.decrypt_sensitive(ciphertext))
        except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
        result["manual_latitude"]=location["latitude"]
        result["manual_longitude"]=location["longitude"]
    result["precise_location_consent"]=bool(result["precise_location_consent"])
    result["share_location_consent"]=bool(result["share_location_consent"])
    for field in ("preferred_travel_modes","accessibility_preferences","route_preferences"):
        result[field]=json.loads(result[field])
    return result


@app.put("/api/preferences")
def update_preferences(body: PreferenceUpdate, user_id: int = Depends(require_user)) -> dict:
    if body.location_mode=="current" and not body.precise_location_consent:
        raise HTTPException(422,"Explicit location permission is required before selecting current location.")
    if body.location_mode=="manual" and (body.manual_latitude is None or body.manual_longitude is None):
        raise HTTPException(422,"Manual latitude and longitude are required for manual location mode.")
    if body.location_mode=="disabled":
        body.precise_location_consent=False
        body.share_location_consent=False
        body.manual_latitude=None; body.manual_longitude=None
    ensure_user_settings(user_id)
    try:
        location_cipher=store.encrypt_sensitive(json.dumps({"latitude":body.manual_latitude,"longitude":body.manual_longitude},separators=(",",":"))) if body.location_mode=="manual" else None
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    with store.connect() as db:
        db.execute("UPDATE user_preferences SET location_mode=?,precise_location_consent=?,share_location_consent=?,manual_latitude=NULL,manual_longitude=NULL,manual_location_ciphertext=?,preferred_travel_modes=?,accessibility_preferences=?,route_preferences=?,updated_at=? WHERE user_id=?",
                   (body.location_mode,int(body.precise_location_consent),int(body.share_location_consent),location_cipher,
                    json.dumps(body.preferred_travel_modes),json.dumps(body.accessibility_preferences),json.dumps(body.route_preferences),store.now(),user_id))
    return get_preferences(user_id)


@app.get("/api/emergency-contacts")
def list_emergency_contacts(user_id: int = Depends(require_user)) -> list[dict]:
    with store.connect() as db:
        rows=db.execute("SELECT id,name,phone_e164,relationship,name_ciphertext,phone_ciphertext,relationship_ciphertext,consent_confirmed,created_at FROM emergency_contacts WHERE user_id=? ORDER BY id",(user_id,)).fetchall()
    result=[]
    for row in rows:
        item=dict(row)
        for target,cipher,legacy in (("name","name_ciphertext","name"),("phone_e164","phone_ciphertext","phone_e164"),("relationship","relationship_ciphertext","relationship")):
            encrypted=item.pop(cipher)
            try: item[target]=store.decrypt_sensitive(encrypted) if encrypted else item[legacy]
            except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
        item["consent_confirmed"]=bool(item["consent_confirmed"])
        result.append(item)
    return result


@app.post("/api/emergency-contacts",status_code=201)
def add_emergency_contact(body: EmergencyContactInput,user_id: int = Depends(require_user)) -> dict:
    if not body.consent_confirmed:
        raise HTTPException(422,"Confirm that you have permission to store and use this contact number.")
    try:
        name_cipher=store.encrypt_sensitive(body.name.strip())
        phone_cipher=store.encrypt_sensitive(body.phone_e164)
        relationship_cipher=store.encrypt_sensitive(body.relationship.strip())
        phone_hash=store.sensitive_lookup("contact-phone",body.phone_e164)
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    with store.connect() as db:
        count=db.execute("SELECT COUNT(*) FROM emergency_contacts WHERE user_id=?",(user_id,)).fetchone()[0]
        if count>=5: raise HTTPException(409,"You can store up to five emergency contacts.")
        try:
            cur=db.execute("INSERT INTO emergency_contacts(user_id,name,phone_e164,relationship,consent_confirmed,created_at,name_ciphertext,phone_ciphertext,phone_lookup,relationship_ciphertext) VALUES(?,?,?,?,1,?,?,?,?,?)",
                           (user_id,"Encrypted contact",f"enc:{user_id}:{phone_hash}","",store.now(),name_cipher,phone_cipher,phone_hash,relationship_cipher))
        except sqlite3.IntegrityError:
            raise HTTPException(409,"That contact number is already saved.")
    return {"id":cur.lastrowid,"name":body.name.strip(),"phone_e164":body.phone_e164,"relationship":body.relationship.strip()}


@app.delete("/api/emergency-contacts/{contact_id}")
def delete_emergency_contact(contact_id: int,user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        cur=db.execute("DELETE FROM emergency_contacts WHERE id=? AND user_id=?",(contact_id,user_id))
    if not cur.rowcount: raise HTTPException(404,"Emergency contact not found.")
    return {"status":"deleted"}


@app.get("/api/private-records")
def list_private_records(limit: int = 100,user_id: int = Depends(require_user)) -> list[dict]:
    with store.connect() as db:
        rows=db.execute("SELECT id,record_type,payload_ciphertext,created_at,updated_at FROM private_records WHERE user_id=? ORDER BY created_at DESC LIMIT ?",(user_id,max(1,min(limit,200)))).fetchall()
    try:
        entries=[{"id":row["id"],"record_type":row["record_type"],"data":json.loads(store.decrypt_sensitive(row["payload_ciphertext"])),
                  "created_at":row["created_at"],"updated_at":row["updated_at"]} for row in rows]
        with store.connect() as db:
            journal=db.execute("SELECT id,payload_ciphertext,created_at,updated_at FROM wellness_journal_entries WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
                               (user_id,max(1,min(limit,200)))).fetchall()
        entries.extend({"id":row["id"],"record_type":"mood","data":{"mood":json.loads(store.decrypt_sensitive(row["payload_ciphertext"])).get("mood")},
                        "created_at":row["created_at"],"updated_at":row["updated_at"]} for row in journal)
        return sorted(entries,key=lambda item:(item["created_at"],item["id"]),reverse=True)[:max(1,min(limit,200))]
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc


@app.post("/api/private-records",status_code=201)
def create_private_record(body: PrivateRecordInput,user_id: int = Depends(require_user)) -> dict:
    try: ciphertext=store.encrypt_sensitive(json.dumps(body.data,ensure_ascii=False,separators=(",",":")))
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    record_id=str(uuid.uuid4());stamp=store.now()
    with store.connect() as db:
        count=db.execute("SELECT COUNT(*) FROM private_records WHERE user_id=?",(user_id,)).fetchone()[0]
        if count>=500: raise HTTPException(409,"Private record limit reached. Delete older entries first.")
        db.execute("INSERT INTO private_records(id,user_id,record_type,payload_ciphertext,created_at,updated_at) VALUES(?,?,?,?,?,?)",
                   (record_id,user_id,body.record_type,ciphertext,stamp,stamp))
    return {"id":record_id,"record_type":body.record_type,"data":body.data,"created_at":stamp,"updated_at":stamp}


@app.delete("/api/private-records")
def clear_private_records(record_type: Optional[Literal["period","symptom","mood"]]=None,user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        if record_type: db.execute("DELETE FROM private_records WHERE user_id=? AND record_type=?",(user_id,record_type))
        else: db.execute("DELETE FROM private_records WHERE user_id=?",(user_id,))
        if record_type=="mood" or record_type is None:
            db.execute("DELETE FROM wellness_journal_entries WHERE user_id=?",(user_id,))
    return {"status":"deleted"}


def _journal_entry_from_row(row) -> dict:
    try:
        payload=json.loads(store.decrypt_sensitive(row["payload_ciphertext"]))
    except (RuntimeError,json.JSONDecodeError) as exc:
        detail=str(exc) if isinstance(exc,RuntimeError) else "A saved journal entry could not be read. No entry was changed or deleted."
        raise HTTPException(503,detail) from exc
    return {"id":row["id"],"mood":payload.get("mood"),"text":payload.get("text", ""),
            "tags":payload.get("tags", []),"entry_date":payload.get("entry_date",row["created_at"][:10]),
            "created_at":row["created_at"],"updated_at":row["updated_at"]}


@app.get("/api/wellness/journal")
def list_wellness_journal(
    limit: int = 1000,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    mood: Optional[Literal["Happy","Calm","Okay","Lonely","Anxious","Sad","Stressed","Overwhelmed","Unsafe"]] = None,
    user_id: int = Depends(require_user),
) -> list[dict]:
    if not 1<=limit<=1000: raise HTTPException(422,"Journal result limit must be between 1 and 1000.")
    for value,label in ((date_from,"start"),(date_to,"end")):
        if value:
            try: datetime.strptime(value,"%Y-%m-%d")
            except ValueError as exc: raise HTTPException(422,f"Journal {label} date must use YYYY-MM-DD.") from exc
    if date_from and date_to and date_from>date_to:
        raise HTTPException(422,"Journal start date must be on or before the end date.")
    clauses=["user_id=?"];params=[user_id]
    with store.connect() as db:
        rows=db.execute("SELECT id,payload_ciphertext,created_at,updated_at FROM wellness_journal_entries WHERE "+" AND ".join(clauses)+" ORDER BY created_at DESC,id DESC LIMIT ?",[*params,limit]).fetchall()
    entries=[_journal_entry_from_row(row) for row in rows]
    return [entry for entry in entries if (mood is None or entry["mood"]==mood)
            and (date_from is None or entry["entry_date"]>=date_from)
            and (date_to is None or entry["entry_date"]<=date_to)]


@app.post("/api/wellness/journal",status_code=201)
def create_wellness_journal_entry(body: WellnessJournalInput,user_id: int = Depends(require_user)) -> dict:
    entry_date=body.entry_date or store.now()[:10]
    payload=json.dumps({"mood":body.mood,"text":body.text,"tags":body.tags,"entry_date":entry_date},ensure_ascii=False,separators=(",",":"))
    try: ciphertext=store.encrypt_sensitive(payload)
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    entry_id=str(uuid.uuid4());stamp=store.now()
    with store.connect() as db:
        count=db.execute("SELECT COUNT(*) FROM wellness_journal_entries WHERE user_id=?",(user_id,)).fetchone()[0]
        if count>=1000: raise HTTPException(409,"Journal entry limit reached. Delete older entries before saving more.")
        db.execute("INSERT INTO wellness_journal_entries(id,user_id,payload_ciphertext,consent_at,created_at,updated_at) VALUES(?,?,?,?,?,?)",
                   (entry_id,user_id,ciphertext,stamp,stamp,stamp))
    return {"id":entry_id,"mood":body.mood,"text":body.text,"tags":body.tags,"entry_date":entry_date,"created_at":stamp,"updated_at":stamp}


@app.put("/api/wellness/journal/{entry_id}")
def update_wellness_journal_entry(entry_id: str,body: WellnessJournalInput,user_id: int = Depends(require_user)) -> dict:
    entry_date=body.entry_date or store.now()[:10]
    try: ciphertext=store.encrypt_sensitive(json.dumps({"mood":body.mood,"text":body.text,"tags":body.tags,"entry_date":entry_date},ensure_ascii=False,separators=(",",":")))
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    stamp=store.now()
    with store.connect() as db:
        cur=db.execute("UPDATE wellness_journal_entries SET payload_ciphertext=?,updated_at=? WHERE id=? AND user_id=?",
                       (ciphertext,stamp,entry_id,user_id))
        row=db.execute("SELECT created_at FROM wellness_journal_entries WHERE id=? AND user_id=?",(entry_id,user_id)).fetchone()
    if not cur.rowcount or row is None: raise HTTPException(404,"Journal entry not found.")
    return {"id":entry_id,"mood":body.mood,"text":body.text,"tags":body.tags,"entry_date":entry_date,"created_at":row["created_at"],"updated_at":stamp}


@app.delete("/api/wellness/journal/{entry_id}")
def delete_wellness_journal_entry(entry_id: str,user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        cur=db.execute("DELETE FROM wellness_journal_entries WHERE id=? AND user_id=?",(entry_id,user_id))
    if not cur.rowcount: raise HTTPException(404,"Journal entry not found.")
    return {"status":"deleted"}


@app.delete("/api/wellness/journal")
def delete_all_wellness_journal_entries(user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        cur=db.execute("DELETE FROM wellness_journal_entries WHERE user_id=?",(user_id,))
    return {"status":"deleted","count":cur.rowcount}


@app.post("/api/password-reset/request")
def request_password_reset(username: str = "") -> dict:
    # Do not reveal whether an account exists or expose an undelivered reset token.
    return {"status":"unavailable","detail":"Password reset delivery is not configured. No password was changed; contact the project administrator."}


@app.post("/api/password-reset/confirm")
def confirm_password_reset() -> dict:
    raise HTTPException(503,"Password reset cannot be completed until a verified email or SMS delivery provider is configured.")


@app.post("/api/detect")
async def detect_road_damage_endpoint(file: UploadFile = File(...)) -> dict:
    """Accept a road image and return YOLO damage detections."""

    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(400, "Only JPG and PNG images are supported.")

    try:
        image_bytes = await file.read(10 * 1024 * 1024 + 1)

        if not image_bytes:
            raise HTTPException(400, "Uploaded image is empty.")

        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(413, "Image must be smaller than 10 MB.")

        return detect_road_damage(image_bytes)

    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    except FileNotFoundError as exc:
        raise HTTPException(503, "Road damage detection model is unavailable.") from exc

    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc

    finally:
        await file.close()


def analyze_uploaded_image(image_bytes: bytes) -> dict:
    """Run independent models and preserve their outputs under separate keys."""
    road_damage = detect_road_damage(image_bytes)
    footpath_damage = experimental_footpath_status()
    try:
        infrastructure = infer_image_bytes(image_bytes)
    except FileNotFoundError:
        infrastructure = {"status": "not_trained", "predictions": [],
                          "detail": "No labeled infrastructure classifier model is available yet."}
    except RuntimeError as exc:
        infrastructure = {"status": "runtime_unavailable", "predictions": [], "detail": str(exc)}
    except ValueError as exc:
        infrastructure = {"status": "unavailable", "predictions": [], "detail": str(exc)}
    road_labels = sorted({item["class_name"] for item in road_damage.get("detections", [])})
    infra_labels = [item["class_name"] for item in infrastructure.get("predictions", [])]
    summary = ("Road-damage model: " + (", ".join(road_labels) if road_labels else
               "no road damage was detected by the model in the submitted image at its configured threshold; this does not establish absence") + ". ")
    if infrastructure["status"] == "ok":
        summary += "Visible infrastructure conditions: " + ", ".join(infra_labels) + "."
    elif infrastructure["status"] == "low_confidence":
        summary += "Infrastructure classifier abstained because no category met its threshold."
    else:
        summary += "Infrastructure classification is unavailable pending its labeled model and runtime."
    # Additive capability metadata: callers that rely on the existing
    # road_damage/infrastructure/summary keys keep the same contract. An
    # unannotated or absent class is never represented as a negative finding.
    category_status = {
        name: {"status": "not_trained", "detail": "No evaluated SafeWalk model is available for this category."}
        for name in (
            "normal_infrastructure", "damaged_footpath", "blocked_footpath",
            "flooding", "broken_streetlight", "missing_sign", "damaged_road",
        )
    }
    if road_damage.get("success"):
        category_status["damaged_road"] = {
            "status": "available",
            "model": road_damage.get("model", "SafeWalk YOLO"),
            "detail": "Existing road-damage detector; checkpoint contains aggregate validation metrics. See deep_learning/evaluations/existing_yolo_checkpoint_review.json.",
        }
    if infrastructure.get("status") in {"ok", "low_confidence"}:
        for prediction in infrastructure.get("predictions", []):
            name = prediction.get("class_name")
            if name in category_status:
                category_status[name] = {
                    "status": "available",
                    "model": infrastructure.get("model", "SafeWalk infrastructure classifier"),
                    "detail": "A trained classifier produced a visible-condition score; this is not a personal-safety assessment.",
                }
    footpath_status = footpath_damage
    if footpath_status["status"] == "experimental":
        category_status["damaged_footpath"] = {
            "status": "experimental",
            "model": footpath_status["model"],
            "detail": FOOTPATH_EXPERIMENTAL_WARNING,
        }
    else:
        category_status["damaged_footpath"] = {
            "status": "not_trained",
            "detail": footpath_status["detail"],
        }
    category_status["broken_streetlight"] = {
        "status": "not_trained",
        "detail": (
            "No streetlight model has been trained or evaluated. A CC BY 4.0 UK pole-camera "
            "operational-fault example is available; its labels are not verified hardware "
            "damage or Bangalore street-scene evidence."
        ),
    }
    infrastructure["category_status"] = category_status
    streetlight_status = {
        "status": "not_trained",
        "model": None,
        "predictions": [],
        "detail": (
            "No streetlight model has been trained or evaluated. The UMBRELLA example archive "
            "is available for a separate UK operational-fault research pilot; it does not "
            "establish hardware damage or Bangalore performance."
        ),
    }
    return {"success": True, "road_damage": road_damage, "footpath_damage": footpath_damage,
            "infrastructure": infrastructure,
            "category_status": category_status,
            "streetlight_damage": streetlight_status,
            "summary": summary,
            "safety_limitation": "The road-damage model identifies only visible road-damage categories. It cannot assess crime, harassment or overall personal safety."}


@app.get("/api/infrastructure/model-status")
def infrastructure_model_status_endpoint() -> dict:
    """Report model availability without implying an untrained class is negative."""
    return {
        "success": True,
        "models": {
            "footpath_damage": experimental_footpath_status(),
            "streetlight_damage": {
                "status": "not_trained",
                "model": None,
                "predictions": [],
                "detail": (
                    "No streetlight model is trained. The UMBRELLA example is a UK "
                    "pole-camera operational-fault dataset and cannot establish Bangalore "
                    "hardware-damage performance."
                ),
            },
        },
    }


@app.post("/api/experimental/footpath-segmentation")
async def experimental_footpath_segmentation_endpoint(file: UploadFile = File(...)) -> dict:
    """Opt-in experimental segmentation; output is explicitly not a verified finding."""
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(400, "Only JPG and PNG images are supported.")
    try:
        image_bytes = await file.read(10 * 1024 * 1024 + 1)
        if not image_bytes:
            raise HTTPException(400, "Uploaded image is empty.")
        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(413, "Image must be smaller than 10 MB.")
        return infer_footpath_experimental(image_bytes)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, "Experimental footpath segmentation is not trained or available.") from exc
    except RuntimeError as exc:
        raise HTTPException(503, "Experimental footpath segmentation is unavailable.") from exc
    finally:
        await file.close()


@app.post("/api/analyze-image")
async def analyze_image_endpoint(file: UploadFile = File(...)) -> dict:
    """Run road-damage detection and the separate optional infrastructure classifier."""
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(400, "Only JPG and PNG images are supported.")
    try:
        image_bytes = await file.read(10 * 1024 * 1024 + 1)
        if not image_bytes:
            raise HTTPException(400, "Uploaded image is empty.")
        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(413, "Image must be smaller than 10 MB.")
        return analyze_uploaded_image(image_bytes)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, "Road damage detection model is unavailable.") from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    finally:
        await file.close()


@app.post("/api/reports/{report_id}/road-image")
async def analyze_report_road_image(
    report_id: str,
    file: UploadFile = File(...),
    user_id: Optional[int] = Depends(current_user),
    x_report_tracking_token: Optional[str] = Header(default=None),
) -> dict:
    """Analyze a report photo for its owner or token holder; never store the photo."""
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(400, "Only JPG and PNG images are supported.")
    try:
        with store.connect() as db:
            row = db.execute(
                "SELECT category,user_id,tracking_token_hash FROM reports WHERE id=?",
                (report_id,),
            ).fetchone()
        owner_access = user_id is not None and row is not None and row["user_id"] == user_id
        token_access = bool(row is not None and row["user_id"] is None and row["tracking_token_hash"] and
                            isinstance(x_report_tracking_token, str) and x_report_tracking_token and secrets.compare_digest(
                                hashlib.sha256(x_report_tracking_token.encode()).hexdigest(), row["tracking_token_hash"]))
        if not row or not (owner_access or token_access):
            raise HTTPException(404, "Report not found for this account.")
        image_bytes = await file.read(10 * 1024 * 1024 + 1)
        if not image_bytes:
            raise HTTPException(400, "Uploaded image is empty.")
        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(413, "Image must be smaller than 10 MB.")
        combined = analyze_uploaded_image(image_bytes)
        prediction = combined["road_damage"]
        labels = sorted({item["class_name"] for item in prediction["detections"]})
        image_label = ", ".join(labels) if labels else "no_damage_detected"
        with store.connect() as db:
            db.execute(
                "UPDATE reports SET image_label=? WHERE id=? AND user_id IS ?",
                (image_label, report_id, row["user_id"]),
            )
        return {
            **prediction,
            "road_damage": prediction,
            "footpath_damage": combined["footpath_damage"],
            "infrastructure": combined["infrastructure"],
            "category_status": combined["category_status"],
            "summary": combined["summary"],
            "safety_limitation": combined["safety_limitation"],
            "report_id": report_id,
            "image_stored": False,
            "report_image_label": image_label,
            "message": "Model output is a review aid; verify the report before acting.",
        }
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, "Road damage detection model is unavailable.") from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    finally:
        await file.close()


@app.post("/api/reports", status_code=201)
def create_report(body: ReportInput, user_id: Optional[int] = Depends(current_user)) -> dict:
    if not body.anonymous and user_id is None:
        raise HTTPException(401, "Sign in to track this report, or choose anonymous reporting.")
    if user_id is not None:
        with store.connect() as db:
            recent_count=db.execute("SELECT COUNT(*) FROM reports WHERE user_id=? AND created_at>=?",(user_id,(datetime.now(timezone.utc)-timedelta(hours=1)).isoformat())).fetchone()[0]
        if recent_count>=20:
            raise HTTPException(429,"Report limit reached for this account. Try again later or contact an administrator if this is an urgent issue.")
    report_id, created = str(uuid.uuid4()), store.now()
    observed = body.observed_at or created
    owner_id=None if body.anonymous else user_id
    tracking_token=secrets.token_urlsafe(32) if body.anonymous else None
    tracking_hash=hashlib.sha256(tracking_token.encode()).hexdigest() if tracking_token else None
    try:
        description_ciphertext=store.encrypt_sensitive(body.description)
        private_location_ciphertext=store.encrypt_sensitive(json.dumps({"latitude":body.latitude,"longitude":body.longitude},separators=(",",":"))) if body.observation_kind=="crime_report" else None
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    duplicate_count=0
    with store.connect() as db:
        since=(datetime.now(timezone.utc).timestamp()-48*3600)
        if body.observation_kind=="environmental":
            candidates=db.execute("SELECT latitude,longitude,created_at FROM reports WHERE lower(category)=lower(?) AND observation_kind='environmental' ORDER BY created_at DESC LIMIT 100",
                                  (body.category,)).fetchall()
            for row in candidates:
                try:
                    stamp=datetime.fromisoformat(row["created_at"].replace("Z","+00:00"))
                    if stamp.timestamp()<since:continue
                except (TypeError,ValueError):continue
                distance=math.hypot((row["longitude"]-body.longitude)*111.32*math.cos(math.radians(body.latitude)),
                                    (row["latitude"]-body.latitude)*110.57)
                if distance<=0.1:duplicate_count+=1
        stored_latitude=0 if body.observation_kind=="crime_report" else body.latitude
        stored_longitude=0 if body.observation_kind=="crime_report" else body.longitude
        db.execute("INSERT INTO reports(id,user_id,category,description,latitude,longitude,severity,observed_at,created_at,sync_status,observation_kind,image_label,tracking_token_hash,description_ciphertext,private_location_ciphertext) VALUES(?,?,?,?,?,?,?,?,?,'server_saved',?,?,?,?,?)",
                   (report_id,owner_id,body.category,"",stored_latitude,stored_longitude,body.severity,observed,created,body.observation_kind,body.image_label,tracking_hash,description_ciphertext,private_location_ciphertext))
    # Only environmental observations enter the shared Kafka topic. Private incident details stay server-side.
    published=False
    if body.observation_kind=="environmental":
        try:
            from backend.kafka_pipeline import publish_report
            event=body.model_dump(exclude={"anonymous"})
            event["description"]=""
            published=bool(publish_report({"report_id": report_id, **event, "created_at": created}))
        except Exception:
            pass
    sync_status="kafka_published" if published else "server_saved_private" if body.observation_kind=="crime_report" else "server_saved"
    if published:
        with store.connect() as db: db.execute("UPDATE reports SET sync_status=? WHERE id=?",(sync_status,report_id))
    message=("Report saved to the project server database." if published else
             "Private safety report saved to the project server database; shared Kafka forwarding is disabled." if body.observation_kind=="crime_report" else
             "Report saved to the project server database; Kafka publication is unconfirmed.")
    return {"id": report_id, "status": "open", "verification_status":"unverified","sync_status": sync_status,
            "possible_duplicate":duplicate_count>0,"similar_recent_reports":duplicate_count,
            "tracking_token":tracking_token,"message": message}


def _report_dict(row,show_description: bool=False) -> dict:
    item=store.as_dict(row)
    ciphertext=item.pop("description_ciphertext",None)
    if show_description:
        try: item["description"]=store.decrypt_sensitive(ciphertext) if ciphertext else item.get("description","")
        except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    else:
        item.pop("description",None)
    location_cipher=item.pop("private_location_ciphertext",None)
    if show_description and location_cipher:
        try:
            location=json.loads(store.decrypt_sensitive(location_cipher))
            item.update(location)
        except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    item.pop("user_id",None)
    item.pop("tracking_token_hash",None)
    return item


@app.get("/api/reports")
def list_reports(limit: int = 500,user_id: Optional[int] = Depends(current_user)) -> list[dict]:
    with store.connect() as db:
        query="SELECT r.id,r.user_id,r.category,r.description,r.description_ciphertext,r.private_location_ciphertext,r.latitude,r.longitude,r.severity,r.observed_at,r.created_at,r.status,r.sync_status,r.observation_kind,r.image_label,r.verification_status,(SELECT COUNT(*) FROM report_confirmations c WHERE c.report_id=r.id) confirmation_count FROM reports r WHERE r.observation_kind='environmental'"
        params=[]
        if user_id is not None:
            query+=" OR r.user_id=?";params.append(user_id)
        query+=" ORDER BY r.created_at DESC LIMIT ?";params.append(max(1,min(limit,2000)))
        rows=db.execute(query,params).fetchall()
    return [_report_dict(row,user_id is not None and row["user_id"]==user_id) for row in rows]


def _my_report_location(row) -> dict:
    if row["private_location_ciphertext"]:
        try: return json.loads(store.decrypt_sensitive(row["private_location_ciphertext"]))
        except (RuntimeError,json.JSONDecodeError) as exc: raise HTTPException(503,"Report location could not be read.") from exc
    return {"latitude":row["latitude"],"longitude":row["longitude"]}


@app.get("/api/my/reports")
def my_reports(
    status: Optional[Literal["open","under_review","resolved","pending_review","verified","rejected"]] = None,
    user_id: int = Depends(require_user),
) -> dict:
    """Return only reports explicitly associated with the authenticated account."""
    with store.connect() as db:
        rows=db.execute("SELECT r.id,r.user_id,r.category,r.description_ciphertext,r.private_location_ciphertext,r.latitude,r.longitude,r.severity,r.observed_at,r.created_at,r.status,r.sync_status,r.observation_kind,r.verification_status FROM reports r WHERE r.user_id=? ORDER BY r.created_at DESC,r.id DESC",(user_id,)).fetchall()
        counts={"total":len(rows),"open":0,"pending_review":0,"verified":0,"rejected":0,"resolved":0}
        for row in rows:
            counts["open"]+=row["status"]=="open"
            counts["pending_review"]+=row["verification_status"]=="unverified"
            counts["verified"]+=row["verification_status"]=="verified"
            counts["rejected"]+=row["verification_status"]=="rejected"
            counts["resolved"]+=row["status"]=="resolved"
        filtered=[]
        for row in rows:
            if status=="pending_review" and row["verification_status"]!="unverified":continue
            if status in {"verified","rejected"} and row["verification_status"]!=status:continue
            if status in {"open","under_review","resolved"} and row["status"]!=status:continue
            location=_my_report_location(row)
            filtered.append({"id":row["id"],"category":row["category"],"latitude":location.get("latitude"),
                "longitude":location.get("longitude"),"severity":row["severity"],"observed_at":row["observed_at"],
                "created_at":row["created_at"],"status":row["status"],"verification_status":row["verification_status"],
                "observation_kind":row["observation_kind"]})
    return {"summary":counts,"reports":filtered}


@app.get("/api/my/reports/{report_id}")
def my_report_details(report_id: str,user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        row=db.execute("SELECT r.id,r.user_id,r.tracking_token_hash,r.category,r.description,r.description_ciphertext,r.private_location_ciphertext,r.latitude,r.longitude,r.severity,r.observed_at,r.created_at,r.status,r.sync_status,r.observation_kind,r.image_label,r.verification_status,(SELECT SUM(CASE WHEN c.confirmation='present' THEN 1 ELSE 0 END) FROM report_confirmations c WHERE c.report_id=r.id) present_confirmations,(SELECT SUM(CASE WHEN c.confirmation='resolved' THEN 1 ELSE 0 END) FROM report_confirmations c WHERE c.report_id=r.id) resolved_confirmations FROM reports r WHERE r.id=? AND r.user_id=?",(report_id,user_id)).fetchone()
        if not row: raise HTTPException(404,"Report not found for this account.")
        history=db.execute("SELECT action,note_ciphertext,created_at,reporter_visible FROM report_review_history WHERE report_id=? ORDER BY created_at,id",(report_id,)).fetchall()
    item=_report_dict(row,True)
    item.update(_my_report_location(row))
    timeline=[{"action":"submitted","created_at":row["created_at"]}]
    safe_notes=[]
    for event in history:
        timeline.append({"action":event["action"],"created_at":event["created_at"]})
        if event["reporter_visible"] and event["note_ciphertext"]:
            try: note=store.decrypt_sensitive(event["note_ciphertext"])
            except RuntimeError as exc: raise HTTPException(503,"A reporter-visible review note could not be read.") from exc
            safe_notes.append({"action":event["action"],"created_at":event["created_at"],"note":note})
    timeline.sort(key=lambda event:(event["created_at"],event["action"]))
    return {"report":item,"status_history":timeline,"review_notes":safe_notes,
            "community_confirmations":{"present":row["present_confirmations"] or 0,"resolved":row["resolved_confirmations"] or 0}}


@app.get("/api/anonymous/reports/{report_id}")
def track_anonymous_report(
    report_id: str,
    tracking_token: Optional[str] = Query(default=None,min_length=20,max_length=200),
    x_report_tracking_token: Optional[str] = Header(default=None),
) -> dict:
    """Token-authenticated report tracking; never returns the token itself."""
    if isinstance(x_report_tracking_token,str) and x_report_tracking_token:
        tracking_token=x_report_tracking_token
    if not tracking_token: raise HTTPException(404,"Anonymous report not found.")
    with store.connect() as db:
        row=db.execute("SELECT user_id,tracking_token_hash FROM reports WHERE id=?",(report_id,)).fetchone()
    if not row or row["user_id"] is not None or not row["tracking_token_hash"]:
        raise HTTPException(404,"Anonymous report not found.")
    if not secrets.compare_digest(hashlib.sha256(tracking_token.encode()).hexdigest(),row["tracking_token_hash"]):
        raise HTTPException(404,"Anonymous report not found.")
    return get_report(report_id,tracking_token=tracking_token,user_id=None)


@app.get("/api/reports/{report_id}")
def get_report(report_id: str,tracking_token: Optional[str]=None,user_id: Optional[int]=Depends(current_user)) -> dict:
    with store.connect() as db:
        row=db.execute("SELECT r.id,r.user_id,r.tracking_token_hash,r.category,r.description,r.description_ciphertext,r.private_location_ciphertext,r.latitude,r.longitude,r.severity,r.observed_at,r.created_at,r.status,r.sync_status,r.observation_kind,r.image_label,r.verification_status,(SELECT COUNT(*) FROM report_confirmations c WHERE c.report_id=r.id) confirmation_count FROM reports r WHERE r.id=?",(report_id,)).fetchone()
    if not row: raise HTTPException(404,"Report not found")
    owner_access=user_id is not None and row["user_id"]==user_id
    token_access=bool(tracking_token and row["user_id"] is None and hashlib.sha256(tracking_token.encode()).hexdigest()==row["tracking_token_hash"])
    if row["observation_kind"]=="crime_report" and not owner_access and not token_access:
        raise HTTPException(404,"Report not found")
    return _report_dict(row,owner_access or token_access)


@app.post("/api/reports/{report_id}/confirm")
def confirm_report(report_id: str, body: ReportConfirmationInput, user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        report=db.execute("SELECT user_id,observation_kind FROM reports WHERE id=?",(report_id,)).fetchone()
        if not report or report["observation_kind"]!="environmental":raise HTTPException(404,"Environmental report not found")
        if report["user_id"]==user_id:raise HTTPException(403,"Use an independent account to confirm another report")
        db.execute("INSERT INTO report_confirmations(report_id,user_id,confirmation,created_at) VALUES(?,?,?,?) ON CONFLICT(report_id,user_id) DO UPDATE SET confirmation=excluded.confirmation,created_at=excluded.created_at",
                   (report_id,user_id,body.confirmation,store.now()))
        counts=db.execute("SELECT SUM(CASE WHEN confirmation='present' THEN 1 ELSE 0 END),SUM(CASE WHEN confirmation='resolved' THEN 1 ELSE 0 END) FROM report_confirmations WHERE report_id=?",(report_id,)).fetchone()
    return {"id":report_id,"confirmation":body.confirmation,"present_confirmations":counts[0] or 0,"resolved_confirmations":counts[1] or 0,
            "meaning":"Independent community confirmations are unverified observations, not administrative validation."}


@app.post("/api/ratings", status_code=201)
def create_rating(body: RatingInput, user_id: Optional[int] = Depends(current_user)) -> dict:
    if user_id is None: raise HTTPException(401,"Sign in to share community feedback.")
    rating_id, created = str(uuid.uuid4()), store.now()
    label=_clean_feedback_label(body.location_label)
    observations={key:getattr(body,key) for key in ("lighting","footpath","crowd","visibility","transit") if getattr(body,key) is not None}
    try:
        note_cipher=store.encrypt_sensitive(_clean_feedback_text(body.note)) if body.note.strip() else None
        observations_cipher=store.encrypt_sensitive(json.dumps(observations,separators=(",",":")))
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    with store.connect() as db:
        duplicate=db.execute("SELECT 1 FROM ratings WHERE user_id=? AND ABS(latitude-?)<0.0001 AND ABS(longitude-?)<0.0001 AND created_at>? LIMIT 1",
                             (user_id,body.latitude,body.longitude,(datetime.now(timezone.utc)-timedelta(minutes=2)).isoformat())).fetchone()
        if duplicate: raise HTTPException(429,"You recently submitted feedback for this location. Please wait before submitting again.")
        db.execute("INSERT INTO ratings(id,user_id,latitude,longitude,rating,note,observed_at,created_at,note_ciphertext,location_label,observations_ciphertext,travel_context,moderation_status) VALUES(?,?,?,?,?,'',?,?,?, ?,?,?, 'pending_review')",
                   (rating_id,user_id,body.latitude,body.longitude,body.rating,body.observed_at or created,created,note_cipher,label,observations_cipher,body.travel_context))
    return {"id": rating_id, "message": "Feedback saved and submitted for moderation.","visibility":"pending_review"}


def _clean_feedback_text(value: str) -> str:
    value=" ".join(value.replace("\x00", "").split())
    if re.search(r"(?:\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|(?:\+?\d[\d ()-]{7,}\d)|\b\d{1,5}\s+[\w .'-]+\b(?:street|st|road|rd|lane|ln|avenue|ave|apartment|apt|flat|house)\b)",value,re.I):
        raise HTTPException(422,"Remove phone numbers, email addresses, and exact addresses from public comments.")
    return value


def _clean_feedback_label(value: str) -> str:
    label=" ".join(value.split())
    identifying_address=(r"@|\b\d{5,6}\b|\+?\d[\d ()-]{7,}\d|\b(?:street address|home address)\b"
                         r"|\b(?:door\s*(?:no|number)|house|flat|apartment|apt|unit|plot|no\.?)\s*#?\s*\d+"
                         r"|\b\d+(?:st|nd|rd|th)?\s+(?:main|cross|street|road|lane)\b")
    if (not label or re.search(identifying_address,label,re.I)
            or re.match(r"^\s*\d+\s+.+\b(?:street|st|road|rd|lane|ln|avenue|ave|apartment|apt|flat|house|plot)\b",label,re.I)):
        return "Selected map area"
    return label[:100]


def _feedback_row(row, include_private=False):
    try: observations=json.loads(store.decrypt_sensitive(row["observations_ciphertext"])) if row["observations_ciphertext"] else {}
    except (RuntimeError,ValueError,TypeError): observations={}
    result={"id":row["id"],"location":row["location_label"],"rating":row["rating"],"observations":observations,
            "travel_context":row["travel_context"],"submitted_at":row["created_at"],"visibility":row["moderation_status"]}
    if include_private:
        result["latitude"]=row["latitude"]
        result["longitude"]=row["longitude"]
        try: result["comment"]=store.decrypt_sensitive(row["note_ciphertext"]) if row["note_ciphertext"] else ""
        except RuntimeError: result["comment"]=""
    return result


@app.get("/api/ratings/mine")
def my_ratings(user_id: int = Depends(require_user)) -> list[dict]:
    with store.connect() as db:
        rows=db.execute("SELECT * FROM ratings WHERE user_id=? ORDER BY created_at DESC",(user_id,)).fetchall()
    return [_feedback_row(row,True) for row in rows]


@app.put("/api/ratings/{rating_id}")
def update_rating(rating_id: str,body: RatingInput,user_id: int = Depends(require_user)) -> dict:
    label=_clean_feedback_label(body.location_label)
    try:
        comment=_clean_feedback_text(body.note)
        note_cipher=store.encrypt_sensitive(comment) if comment else None
        observations_cipher=store.encrypt_sensitive(json.dumps({key:getattr(body,key) for key in ("lighting","footpath","crowd","visibility","transit") if getattr(body,key) is not None},separators=(",",":")))
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    with store.connect() as db:
        cur=db.execute("UPDATE ratings SET latitude=?,longitude=?,rating=?,note='',note_ciphertext=?,location_label=?,observations_ciphertext=?,travel_context=?,moderation_status='pending_review',moderated_at=NULL,moderator_user_id=NULL WHERE id=? AND user_id=?",(body.latitude,body.longitude,body.rating,note_cipher,label,observations_cipher,body.travel_context,rating_id,user_id))
        if not cur.rowcount: raise HTTPException(404,"Feedback not found")
    return {"id":rating_id,"message":"Feedback updated and returned to moderation.","visibility":"pending_review"}


@app.delete("/api/ratings/{rating_id}")
def delete_rating(rating_id: str,user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        cur=db.execute("DELETE FROM ratings WHERE id=? AND user_id=?",(rating_id,user_id))
        if not cur.rowcount: raise HTTPException(404,"Feedback not found")
    return {"id":rating_id,"deleted":True}


@app.get("/api/ratings/community")
def community_ratings(latitude: Optional[float]=None,longitude: Optional[float]=None,category: Optional[str]=None,limit: int=100) -> dict:
    if (latitude is None)!=(longitude is None): raise HTTPException(422,"Provide both map coordinates or neither.")
    if latitude is not None and (not -90<=latitude<=90 or not -180<=longitude<=180): raise HTTPException(422,"Choose valid map coordinates.")
    allowed={"lighting","footpath","crowd","visibility","transit"}
    if category is not None and category not in allowed: raise HTTPException(422,"Unknown observation category.")
    with store.connect() as db:
        rows=db.execute("SELECT * FROM ratings WHERE moderation_status='approved' ORDER BY created_at DESC LIMIT ?",(max(1,min(limit,200)),)).fetchall()
    entries=[]
    for row in rows:
        item=_feedback_row(row)
        if category and item["observations"].get(category) is None: continue
        if latitude is not None:
            dlat=math.radians(row["latitude"]-latitude);dlon=math.radians(row["longitude"]-longitude)
            a=math.sin(dlat/2)**2+math.cos(math.radians(latitude))*math.cos(math.radians(row["latitude"]))*math.sin(dlon/2)**2
            if 6371*2*math.asin(min(1,math.sqrt(a)))>.25: continue
        item["comment"]=""
        if row["note_ciphertext"]:
            try:item["comment"]=store.decrypt_sensitive(row["note_ciphertext"])
            except RuntimeError:pass
        item["map_point"]={"latitude":round(row["latitude"],2),"longitude":round(row["longitude"],2)}
        entries.append(item)
    ratings=[entry["rating"] for entry in entries]
    return {"entries":entries,"count":len(entries),"average_rating":round(sum(ratings)/len(ratings),2) if ratings else None,
            "meaning":"Community opinions are unverified, do not prove an area is safe or unsafe, and do not affect route risk scoring."}


@app.get("/api/ratings/moderation")
def moderation_queue(user_id: int=Depends(require_admin)) -> list[dict]:
    with store.connect() as db: rows=db.execute("SELECT * FROM ratings WHERE moderation_status IN ('pending_review','legacy') ORDER BY created_at").fetchall()
    return [_feedback_row(row,True) for row in rows]


@app.post("/api/ratings/{rating_id}/moderate")
def moderate_rating(rating_id: str,body: dict,user_id: int=Depends(require_admin)) -> dict:
    status=body.get("status") if isinstance(body,dict) else None
    if status not in ("approved","rejected"): raise HTTPException(422,"Choose approved or rejected.")
    notes=str(body.get("reviewer_notes", ""))[:1000]
    try: note_cipher=store.encrypt_sensitive(notes) if notes else None
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    with store.connect() as db:
        cur=db.execute("UPDATE ratings SET moderation_status=?,moderated_at=?,moderator_user_id=?,reviewer_notes_ciphertext=? WHERE id=?",(status,store.now(),user_id,note_cipher,rating_id))
        if not cur.rowcount: raise HTTPException(404,"Feedback not found")
    return {"id":rating_id,"visibility":status}


@app.get("/api/ratings/summary")
def rating_summary(latitude: float,longitude: float,radius_km: float = .25) -> dict:
    if not -90<=latitude<=90 or not -180<=longitude<=180 or not 0<radius_km<=1: raise HTTPException(422,"Choose valid map coordinates and a radius up to 1 km.")
    lat_delta=radius_km/110.574;cosine=max(.01,math.cos(math.radians(latitude)));lon_delta=radius_km/(111.320*cosine)
    with store.connect() as db:
        rows=db.execute("SELECT latitude,longitude,rating FROM ratings WHERE moderation_status IN ('approved','legacy') AND latitude BETWEEN ? AND ? AND longitude BETWEEN ? AND ?",(latitude-lat_delta,latitude+lat_delta,longitude-lon_delta,longitude+lon_delta)).fetchall()
    included=[]
    for row in rows:
        dlat=math.radians(row["latitude"]-latitude);dlon=math.radians(row["longitude"]-longitude)
        a=math.sin(dlat/2)**2+math.cos(math.radians(latitude))*math.cos(math.radians(row["latitude"]))*math.sin(dlon/2)**2
        distance=6371*2*math.asin(min(1,math.sqrt(a)))
        if distance<=radius_km:included.append(row["rating"])
    return {"count":len(included),"average_rating":round(sum(included)/len(included),2) if included else None,
            "radius_km":radius_km,"meaning":"Community ratings are unverified context. They do not prove a place is unsafe and do not alter route scoring."}


@app.post("/api/sos", status_code=201)
def queue_sos(body: SOSInput, user_id: int = Depends(require_user)) -> dict:
    if (body.latitude is not None or body.longitude is not None) and not body.share_location_consent:
        raise HTTPException(422, "Explicit consent is required before sharing precise location.")
    if (body.latitude is None) != (body.longitude is None):
        raise HTTPException(422, "Provide both coordinates or omit location.")
    event_id = str(uuid.uuid4())
    detail = "Stored on this device/server only. No communication channel or delivery confirmation is configured."
    location_cipher=None
    if body.latitude is not None and body.longitude is not None:
        try: location_cipher=store.encrypt_sensitive(json.dumps({"latitude":body.latitude,"longitude":body.longitude},separators=(",",":")))
        except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    with store.connect() as db:
        db.execute("INSERT INTO sos_queue(id,user_id,latitude,longitude,created_at,delivery_status,detail,location_ciphertext) VALUES(?,?,NULL,NULL,?,?,?,?)",
                   (event_id,user_id,store.now(),"queued_local_only",detail,location_cipher))
    return {"id": event_id, "delivery_status": "queued_local_only", "detail": detail}


@app.get("/api/sos")
def list_sos_events(limit: int=100,user_id: int=Depends(require_user)) -> list[dict]:
    with store.connect() as db:
        rows=db.execute("SELECT id,latitude,longitude,location_ciphertext,created_at,delivery_status,detail FROM sos_queue WHERE user_id=? ORDER BY created_at DESC LIMIT ?",(user_id,max(1,min(limit,200)))).fetchall()
    result=[]
    for row in rows:
        item=store.as_dict(row)
        ciphertext=item.pop("location_ciphertext",None)
        if ciphertext:
            try: item.update(json.loads(store.decrypt_sensitive(ciphertext)))
            except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
        result.append(item)
    return result


@app.post("/api/health/support")
def health_support(body: HealthSupportInput) -> dict:
    resources = {
        "cycle_tracking": "Cycle estimates are approximate and can vary. A period calendar is not contraception and cannot diagnose a health condition. Consider speaking with a qualified clinician if symptoms concern you.",
        "sexual_health": "For contraception, sexually transmitted infection testing, or symptoms, seek a qualified healthcare provider or an Adolescent Friendly Health Clinic. Consent must be freely given and can be withdrawn.",
        "wellbeing": "A brief grounding step may help: name five things you see, four you feel, and three you hear. Consider contacting someone you trust. This assistant does not diagnose or replace professional care.",
        "crisis": "If you or someone else is in immediate danger, call India's emergency number 112 or go to the nearest emergency department. For mental-health support in India, call Tele-MANAS at 14416. If possible, stay with a trusted person while seeking help.",
    }
    return {
        "topic": body.topic,
        "message": resources[body.topic],
        "medical_diagnosis": False,
        "sources": [
            {"name": "Tele-MANAS, Ministry of Health and Family Welfare", "url": "https://telemanas.mohfw.gov.in/"},
            {"name": "National Health Mission, Adolescent Friendly Health Centres", "url": "https://nhm.gov.in/index1.php?lang=1&level=3&lid=421&sublinkid=1247"},
        ],
    }


_KINDNESS_CATEGORIES={"lonely":"Feeling lonely","anxious":"Feeling anxious","stressed":"Feeling stressed","difficult_day":"Having a difficult day","listen":"Need someone to listen","encouragement":"Need encouragement"}


@app.put("/api/kindness/preferences")
def save_kindness_preferences(body: KindnessPreferenceInput,user_id: int = Depends(require_user)) -> dict:
    if body.opted_in and body.alias and len(body.alias)<2: raise HTTPException(422,"Enter an alias with at least two characters or leave it blank.")
    stamp=store.now()
    with store.connect() as db:
        db.execute("INSERT INTO kindness_preferences(user_id,opted_in,alias,updated_at) VALUES(?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET opted_in=excluded.opted_in,alias=excluded.alias,updated_at=excluded.updated_at",(user_id,int(body.opted_in),body.alias if body.opted_in else "",stamp))
        if not body.opted_in:
            db.execute("UPDATE kindness_requests SET status='withdrawn' WHERE user_id=? AND status='open'",(user_id,))
            db.execute("UPDATE kindness_offers SET status='rejected',updated_at=? WHERE status IN ('pending','accepted') AND (helper_id=? OR request_id IN (SELECT id FROM kindness_requests WHERE user_id=?))",(stamp,user_id,user_id))
    return {"opted_in":body.opted_in,"alias":body.alias if body.opted_in else ""}


@app.get("/api/kindness/preferences")
def get_kindness_preferences(user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db: row=db.execute("SELECT opted_in,alias FROM kindness_preferences WHERE user_id=?",(user_id,)).fetchone()
    return {"opted_in":bool(row["opted_in"]),"alias":row["alias"]} if row else {"opted_in":False,"alias":""}


@app.post("/api/kindness/requests",status_code=201)
def create_kindness_request(body: KindnessRequestInput,user_id: int = Depends(require_user)) -> dict:
    stamp=datetime.now(timezone.utc); expires=(stamp+timedelta(days=7)).isoformat(); stamp=stamp.isoformat(); request_id=str(uuid.uuid4())
    with store.connect() as db:
        pref=db.execute("SELECT opted_in,alias FROM kindness_preferences WHERE user_id=?",(user_id,)).fetchone()
        if not pref or not pref["opted_in"]: raise HTTPException(403,"Opt in to Kindness Corner before posting a support request.")
        count=db.execute("SELECT COUNT(*) FROM kindness_requests WHERE user_id=? AND status='open' AND expires_at>?",(user_id,stamp)).fetchone()[0]
        if count>=2: raise HTTPException(409,"You already have two active support requests. Withdraw one before posting another.")
        recent=db.execute("SELECT COUNT(*) FROM kindness_requests WHERE user_id=? AND created_at>=?",(user_id,(datetime.now(timezone.utc)-timedelta(days=1)).isoformat())).fetchone()[0]
        if recent>=5: raise HTTPException(429,"Daily support request limit reached. Try again tomorrow.")
        alias=pref["alias"] if body.use_alias and pref["alias"] else "Community member"
        db.execute("INSERT INTO kindness_requests(id,user_id,category,alias,status,created_at,expires_at) VALUES(?,?,?,?,'open',?,?)",(request_id,user_id,body.category,alias,stamp,expires))
    return {"id":request_id,"category":body.category,"status":"open","expires_at":expires}


@app.get("/api/kindness/requests")
def list_kindness_requests(user_id: int = Depends(require_user)) -> list[dict]:
    with store.connect() as db:
        pref=db.execute("SELECT opted_in FROM kindness_preferences WHERE user_id=?",(user_id,)).fetchone()
        if not pref or not pref["opted_in"]: raise HTTPException(403,"Opt in to discover voluntary support requests.")
        rows=db.execute("""SELECT r.id,r.category,r.alias,r.created_at,r.expires_at,
          (SELECT status FROM kindness_offers o WHERE o.request_id=r.id AND o.helper_id=?) my_offer
          FROM kindness_requests r WHERE r.status='open' AND r.expires_at>? AND r.user_id!=?
          AND NOT EXISTS(SELECT 1 FROM companion_blocks b WHERE (b.user_id=? AND b.blocked_user_id=r.user_id) OR (b.user_id=r.user_id AND b.blocked_user_id=?))
          ORDER BY r.created_at DESC LIMIT 100""",(user_id,store.now(),user_id,user_id,user_id)).fetchall()
    return [{"id":r["id"],"category":r["category"],"alias":r["alias"],"created_at":r["created_at"],"expires_at":r["expires_at"],"my_offer":r["my_offer"]} for r in rows]


@app.get("/api/kindness/my-requests")
def list_my_kindness_requests(user_id: int = Depends(require_user)) -> list[dict]:
    with store.connect() as db: db.execute("UPDATE kindness_requests SET status='expired' WHERE user_id=? AND status='open' AND expires_at<=?",(user_id,store.now()))
    with store.connect() as db:
        rows=db.execute("SELECT id,category,alias,status,created_at,expires_at FROM kindness_requests WHERE user_id=? ORDER BY created_at DESC LIMIT 50",(user_id,)).fetchall()
    return [dict(row) for row in rows]


@app.delete("/api/kindness/requests/{request_id}")
def withdraw_kindness_request(request_id: str,user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        cur=db.execute("UPDATE kindness_requests SET status='withdrawn' WHERE id=? AND user_id=? AND status='open'",(request_id,user_id))
    if not cur.rowcount: raise HTTPException(404,"Active support request not found.")
    return {"status":"withdrawn"}


@app.post("/api/kindness/requests/{request_id}/block",status_code=201)
def block_kindness_request_owner(request_id: str,user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        row=db.execute("SELECT user_id FROM kindness_requests WHERE id=? AND user_id!=?",(request_id,user_id)).fetchone()
        if not row: raise HTTPException(404,"Support request not found.")
        target=row["user_id"]
        db.execute("INSERT OR IGNORE INTO companion_blocks(user_id,blocked_user_id,created_at) VALUES(?,?,?)",(user_id,target,store.now()))
        db.execute("UPDATE kindness_offers SET status='rejected',updated_at=? WHERE request_id=? AND helper_id=? AND status IN ('pending','accepted')",(store.now(),request_id,user_id))
    return {"status":"blocked"}


@app.post("/api/kindness/requests/{request_id}/report",status_code=201)
def report_kindness_request_owner(request_id: str,body: KindnessReportInput,user_id: int = Depends(require_user)) -> dict:
    try: reason_cipher=store.encrypt_sensitive(body.reason)
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    with store.connect() as db:
        row=db.execute("SELECT user_id FROM kindness_requests WHERE id=? AND user_id!=?",(request_id,user_id)).fetchone()
        if not row: raise HTTPException(404,"Support request not found.")
        target=row["user_id"];report_id=str(uuid.uuid4());stamp=store.now()
        db.execute("INSERT INTO kindness_reports(id,reporter_id,target_user_id,reason,created_at) VALUES(?,?,?,?,?)",(report_id,user_id,target,reason_cipher,stamp))
        db.execute("INSERT OR IGNORE INTO companion_blocks(user_id,blocked_user_id,created_at) VALUES(?,?,?)",(user_id,target,stamp))
    return {"id":report_id,"status":"open","detail":"Report queued for administrator review; the account was blocked."}


@app.post("/api/kindness/requests/{request_id}/offers",status_code=201)
def create_kindness_offer(request_id: str,user_id: int = Depends(require_user)) -> dict:
    offer_id=str(uuid.uuid4()); stamp=store.now()
    with store.connect() as db:
        pref=db.execute("SELECT opted_in FROM kindness_preferences WHERE user_id=?",(user_id,)).fetchone()
        request=db.execute("SELECT user_id,status,expires_at FROM kindness_requests WHERE id=?",(request_id,)).fetchone()
        if not pref or not pref["opted_in"]: raise HTTPException(403,"Opt in before offering peer support.")
        if not request or request["status"]!='open' or request["expires_at"]<=stamp: raise HTTPException(404,"Active support request not found.")
        if request["user_id"]==user_id: raise HTTPException(422,"You cannot offer support on your own request.")
        blocked=db.execute("SELECT 1 FROM companion_blocks WHERE (user_id=? AND blocked_user_id=?) OR (user_id=? AND blocked_user_id=?)",(user_id,request["user_id"],request["user_id"],user_id)).fetchone()
        if blocked: raise HTTPException(404,"Active support request not found.")
        recent=db.execute("SELECT COUNT(*) FROM kindness_offers WHERE helper_id=? AND created_at>=?",(user_id,(datetime.now(timezone.utc)-timedelta(hours=1)).isoformat())).fetchone()[0]
        if recent>=20: raise HTTPException(429,"Offer limit reached. Try again later.")
        try: db.execute("INSERT INTO kindness_offers(id,request_id,helper_id,status,created_at,updated_at) VALUES(?,?,?,'pending',?,?)",(offer_id,request_id,user_id,stamp,stamp))
        except sqlite3.IntegrityError: raise HTTPException(409,"You have already offered support for this request.")
    return {"id":offer_id,"status":"pending"}


@app.get("/api/kindness/offers")
def list_kindness_offers(user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        blocked="NOT EXISTS(SELECT 1 FROM companion_blocks b WHERE (b.user_id=? AND b.blocked_user_id=o.helper_id) OR (b.user_id=o.helper_id AND b.blocked_user_id=?))"
        incoming=db.execute("SELECT o.id,o.status,o.created_at,r.category,p.alias FROM kindness_offers o JOIN kindness_requests r ON r.id=o.request_id LEFT JOIN kindness_preferences p ON p.user_id=o.helper_id WHERE r.user_id=? AND "+blocked+" ORDER BY o.created_at DESC LIMIT 100",(user_id,user_id,user_id)).fetchall()
        outgoing=db.execute("SELECT o.id,o.status,o.created_at,r.category,r.alias FROM kindness_offers o JOIN kindness_requests r ON r.id=o.request_id WHERE o.helper_id=? AND NOT EXISTS(SELECT 1 FROM companion_blocks b WHERE (b.user_id=? AND b.blocked_user_id=r.user_id) OR (b.user_id=r.user_id AND b.blocked_user_id=?)) ORDER BY o.created_at DESC LIMIT 100",(user_id,user_id,user_id)).fetchall()
    def pack(rows): return [{"id":r["id"],"status":r["status"],"created_at":r["created_at"],"category":r["category"],"alias":(r["alias"] or "") if r["alias"] else "Community member"} for r in rows]
    return {"incoming":pack(incoming),"outgoing":pack(outgoing)}


@app.patch("/api/kindness/offers/{offer_id}")
def decide_kindness_offer(offer_id: str,body: KindnessOfferDecision,user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        cur=db.execute("UPDATE kindness_offers SET status=?,updated_at=? WHERE id=? AND status='pending' AND request_id IN (SELECT r.id FROM kindness_requests r WHERE r.user_id=? AND r.status='open' AND r.expires_at>? AND NOT EXISTS(SELECT 1 FROM companion_blocks b WHERE (b.user_id=? AND b.blocked_user_id=kindness_offers.helper_id) OR (b.user_id=kindness_offers.helper_id AND b.blocked_user_id=?)))",(body.status,store.now(),offer_id,user_id,store.now(),user_id,user_id))
    if not cur.rowcount: raise HTTPException(404,"Pending support offer not found.")
    return {"id":offer_id,"status":body.status}


def _kindness_offer_access(db,offer_id,user_id):
    row=db.execute("SELECT o.id,o.status,o.helper_id,r.user_id owner_id,r.status request_status,r.expires_at FROM kindness_offers o JOIN kindness_requests r ON r.id=o.request_id WHERE o.id=? AND (o.helper_id=? OR r.user_id=?)",(offer_id,user_id,user_id)).fetchone()
    if not row: raise HTTPException(404,"Support offer not found.")
    blocked=db.execute("SELECT 1 FROM companion_blocks WHERE (user_id=? AND blocked_user_id=?) OR (user_id=? AND blocked_user_id=?)",(user_id,row["helper_id"],row["helper_id"],user_id)).fetchone()
    if blocked: raise HTTPException(404,"Support offer not found.")
    if row["status"]!="accepted" or row["request_status"]!="open" or row["expires_at"]<=store.now(): raise HTTPException(403,"Private messaging is available only while the request is active and after the owner accepts.")
    return row


@app.get("/api/kindness/offers/{offer_id}/messages")
def get_kindness_messages(offer_id: str,user_id: int = Depends(require_user)) -> list[dict]:
    with store.connect() as db:
        _kindness_offer_access(db,offer_id,user_id); rows=db.execute("SELECT id,sender_id,message_ciphertext,created_at FROM kindness_messages WHERE offer_id=? ORDER BY created_at LIMIT 200",(offer_id,)).fetchall()
    return [{"id":r["id"],"sender_id":r["sender_id"],"message":store.decrypt_sensitive(r["message_ciphertext"]),"created_at":r["created_at"]} for r in rows]


@app.post("/api/kindness/offers/{offer_id}/messages",status_code=201)
def send_kindness_message(offer_id: str,body: CompanionMessageInput,user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        _kindness_offer_access(db,offer_id,user_id)
        count=db.execute("SELECT COUNT(*) FROM kindness_messages WHERE sender_id=? AND created_at>=?",(user_id,(datetime.now(timezone.utc)-timedelta(hours=1)).isoformat())).fetchone()[0]
        if count>=30: raise HTTPException(429,"Message limit reached. Try again later.")
    try: ciphertext=store.encrypt_sensitive(body.message)
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    message_id=str(uuid.uuid4()); stamp=store.now()
    with store.connect() as db: db.execute("INSERT INTO kindness_messages(id,offer_id,sender_id,message_ciphertext,created_at) VALUES(?,?,?,?,?)",(message_id,offer_id,user_id,ciphertext,stamp))
    return {"id":message_id,"created_at":stamp}


@app.post("/api/kindness/offers/{offer_id}/report",status_code=201)
def report_kindness_offer(offer_id: str,body: KindnessReportInput,user_id: int = Depends(require_user)) -> dict:
    try: reason_cipher=store.encrypt_sensitive(body.reason)
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    with store.connect() as db:
        row=db.execute("SELECT o.helper_id,r.user_id owner_id FROM kindness_offers o JOIN kindness_requests r ON r.id=o.request_id WHERE o.id=? AND (o.helper_id=? OR r.user_id=?)",(offer_id,user_id,user_id)).fetchone()
        if not row: raise HTTPException(404,"Support offer not found.")
        target=row["owner_id"] if row["helper_id"]==user_id else row["helper_id"]
        report_id=str(uuid.uuid4()); db.execute("INSERT INTO kindness_reports(id,reporter_id,target_user_id,reason,created_at) VALUES(?,?,?,?,?)",(report_id,user_id,target,reason_cipher,store.now()))
        db.execute("INSERT OR IGNORE INTO companion_blocks(user_id,blocked_user_id,created_at) VALUES(?,?,?)",(user_id,target,store.now()))
        db.execute("UPDATE kindness_offers SET status='rejected',updated_at=? WHERE id=?",(store.now(),offer_id))
    return {"id":report_id,"status":"open","detail":"Report queued for administrator review; the account was blocked."}


@app.get("/api/admin/kindness-reports")
def admin_kindness_reports(user_id: int = Depends(require_admin)) -> list[dict]:
    with store.connect() as db: rows=db.execute("SELECT id,reporter_id,target_user_id,reason,created_at,status FROM kindness_reports ORDER BY created_at DESC LIMIT 500").fetchall()
    return [{**dict(r),"reason":store.decrypt_sensitive(r["reason"])} for r in rows]


@app.patch("/api/admin/kindness-reports/{report_id}")
def resolve_kindness_report(report_id: str,body: ReportStatusUpdate,user_id: int = Depends(require_admin)) -> dict:
    with store.connect() as db: cur=db.execute("UPDATE kindness_reports SET status=? WHERE id=?",(body.status,report_id))
    if not cur.rowcount: raise HTTPException(404,"Kindness report not found.")
    return {"id":report_id,"status":body.status}


@app.get("/api/admin/kindness-requests")
def admin_kindness_requests(user_id: int = Depends(require_admin)) -> list[dict]:
    with store.connect() as db:
        db.execute("UPDATE kindness_requests SET status='expired' WHERE status='open' AND expires_at<=?",(store.now(),))
        rows=db.execute("SELECT id,user_id,category,alias,status,created_at,expires_at FROM kindness_requests ORDER BY created_at DESC LIMIT 500").fetchall()
    return [dict(r) for r in rows]


@app.patch("/api/admin/kindness-requests/{request_id}")
def moderate_kindness_request(request_id: str,body: ReportStatusUpdate,user_id: int = Depends(require_admin)) -> dict:
    with store.connect() as db: cur=db.execute("UPDATE kindness_requests SET status=? WHERE id=?",(body.status,request_id))
    if not cur.rowcount: raise HTTPException(404,"Kindness request not found.")
    return {"id":request_id,"status":body.status}


@app.put("/api/companion/profile")
def save_companion_profile(body: CompanionProfileInput, user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        db.execute("INSERT INTO companion_profiles(user_id,opted_in,alias,updated_at,women_only_confirmed) VALUES(?,?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET opted_in=excluded.opted_in,alias=excluded.alias,updated_at=excluded.updated_at,women_only_confirmed=excluded.women_only_confirmed",
                   (user_id, int(body.opted_in), body.alias, store.now(), int(body.women_only_confirmed)))
        if not body.opted_in:
            db.execute("UPDATE companion_trips SET status='closed' WHERE user_id=? AND status='open'", (user_id,))
    return {"opted_in": body.opted_in, "alias": body.alias}


@app.get("/api/companion/profile")
def get_companion_profile(user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        row=db.execute("SELECT opted_in,alias,women_only_confirmed FROM companion_profiles WHERE user_id=?",(user_id,)).fetchone()
    return {"opted_in":bool(row["opted_in"]),"alias":row["alias"],"women_only_confirmed":bool(row["women_only_confirmed"])} if row else {"opted_in":False,"alias":"","women_only_confirmed":False}


@app.post("/api/companion/trips", status_code=201)
def create_companion_trip(body: CompanionTripInput, user_id: int = Depends(require_user)) -> dict:
    trip_id = str(uuid.uuid4())
    try:
        key = store.sensitive_lookup("companion-area",body.destination_area)
        destination_ciphertext = store.encrypt_sensitive(body.destination_area)
        departure_ciphertext = store.encrypt_sensitive(body.departure_window)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    with store.connect() as db:
        profile = db.execute("SELECT opted_in,women_only_confirmed FROM companion_profiles WHERE user_id=?", (user_id,)).fetchone()
        if not profile or not profile["opted_in"] or not profile["women_only_confirmed"]:
            raise HTTPException(403, "Confirm women-only matching and opt in before posting a travel interest.")
        db.execute("UPDATE companion_trips SET status='closed' WHERE user_id=? AND status='open'", (user_id,))
        db.execute("INSERT INTO companion_trips(id,user_id,destination_ciphertext,destination_key,departure_window,status,created_at,departure_window_ciphertext) VALUES(?,?,?,?,?,'open',?,?)",
                   (trip_id,user_id,destination_ciphertext,key,"",store.now(),departure_ciphertext))
    return {"id": trip_id, "status": "open", "detail": "This is an opt-in travel interest. No live location is shared."}


@app.get("/api/companion/matches")
def companion_matches(user_id: int = Depends(require_user)) -> list[dict]:
    with store.connect() as db:
        own = db.execute("SELECT destination_key,departure_window_ciphertext,departure_window FROM companion_trips WHERE user_id=? AND status='open' ORDER BY created_at DESC LIMIT 1", (user_id,)).fetchone()
        opted = db.execute("SELECT opted_in,women_only_confirmed FROM companion_profiles WHERE user_id=?", (user_id,)).fetchone()
        if not own or not opted or not opted["opted_in"] or not opted["women_only_confirmed"]:
            return []
        rows = db.execute("""SELECT t.id,t.user_id,t.destination_ciphertext,t.departure_window,t.departure_window_ciphertext,p.alias,
          (SELECT r.status FROM companion_requests r JOIN companion_trips rt ON rt.id=r.trip_id
           WHERE (r.requester_id=? AND rt.user_id=t.user_id) OR (r.requester_id=t.user_id AND rt.user_id=?)
           ORDER BY r.created_at DESC LIMIT 1) connection_status
          FROM companion_trips t JOIN companion_profiles p ON p.user_id=t.user_id
          WHERE t.destination_key=? AND t.status='open' AND t.user_id!=? AND p.opted_in=1 AND p.women_only_confirmed=1
          AND NOT EXISTS(SELECT 1 FROM companion_blocks b WHERE (b.user_id=? AND b.blocked_user_id=t.user_id) OR (b.user_id=t.user_id AND b.blocked_user_id=?))
          ORDER BY t.created_at DESC LIMIT 20""", (user_id,user_id,own["destination_key"],user_id,user_id,user_id)).fetchall()
        travel_modes={row["id"]:row["preferred_travel_modes"] for row in db.execute("SELECT u.id,COALESCE(p.preferred_travel_modes,'[\"walking\"]') preferred_travel_modes FROM users u LEFT JOIN user_preferences p ON p.user_id=u.id WHERE u.id IN (SELECT user_id FROM companion_trips WHERE destination_key=? AND status='open')", (own["destination_key"],)).fetchall()}
    try:
        own_window=store.decrypt_sensitive(own["departure_window_ciphertext"]) if own["departure_window_ciphertext"] else own["departure_window"]
        own_days,own_slot=_companion_window_parts(own_window)
    except (RuntimeError,ValueError) as exc:
        raise HTTPException(503,"Your saved departure window could not be read. No travel interest was changed.") from exc
    results=[]
    for row in rows:
        try: area=store.decrypt_sensitive(row["destination_ciphertext"])
        except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
        try: window=store.decrypt_sensitive(row["departure_window_ciphertext"]) if row["departure_window_ciphertext"] else row["departure_window"]
        except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
        try: days,slot=_companion_window_parts(window)
        except ValueError: continue
        if own_slot!=slot or own_days.isdisjoint(days): continue
        try:
            modes=json.loads(travel_modes.get(row["user_id"]) or '["walking"]')
            mode=modes[0] if modes else None
        except (TypeError,json.JSONDecodeError): mode=None
        day_label="Any day" if days=={"weekday","weekend"} else "Weekday" if days=={"weekday"} else "Weekend"
        results.append({"trip_id":row["id"],"user_id":row["user_id"],"alias":row["alias"],"destination_area":area,
                        "departure_window":f"{day_label} {slot}","travel_mode":mode,
                        "compatibility":"Compatible: same broad destination area and overlapping departure window.",
                        "connection_status":row["connection_status"],"live_location_shared":False})
    return results


@app.post("/api/companion/trips/{trip_id}/requests", status_code=201)
def request_companion_connection(trip_id: str, user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        trip=db.execute("SELECT user_id,status,destination_key FROM companion_trips WHERE id=?",(trip_id,)).fetchone()
        if not trip or trip["status"]!="open": raise HTTPException(404,"Open travel interest not found.")
        if trip["user_id"]==user_id: raise HTTPException(422,"You cannot request to connect to your own travel interest.")
        own=db.execute("SELECT t.departure_window,t.departure_window_ciphertext FROM companion_trips t JOIN companion_profiles p ON p.user_id=t.user_id WHERE t.user_id=? AND t.status='open' AND p.opted_in=1 AND p.women_only_confirmed=1 AND t.destination_key=? LIMIT 1",(user_id,trip["destination_key"])).fetchone()
        if not own: raise HTTPException(403,"Post an opted-in travel interest for this same broad destination before requesting a connection.")
        recipient=db.execute("SELECT p.opted_in,p.women_only_confirmed FROM companion_profiles p WHERE p.user_id=?",(trip["user_id"],)).fetchone()
        if not recipient or not recipient["opted_in"] or not recipient["women_only_confirmed"]: raise HTTPException(404,"Open travel interest not found.")
        try:
            own_window=store.decrypt_sensitive(own["departure_window_ciphertext"]) if own["departure_window_ciphertext"] else own["departure_window"]
            recipient_row=db.execute("SELECT departure_window,departure_window_ciphertext FROM companion_trips WHERE id=?",(trip_id,)).fetchone()
            recipient_window=store.decrypt_sensitive(recipient_row["departure_window_ciphertext"]) if recipient_row["departure_window_ciphertext"] else recipient_row["departure_window"]
            own_days,own_slot=_companion_window_parts(own_window); other_days,other_slot=_companion_window_parts(recipient_window)
        except (RuntimeError,ValueError) as exc: raise HTTPException(503,"Travel window compatibility could not be verified.") from exc
        if own_slot!=other_slot or own_days.isdisjoint(other_days): raise HTTPException(403,"This travel interest does not have a compatible departure window.")
        blocked=db.execute("SELECT 1 FROM companion_blocks WHERE (user_id=? AND blocked_user_id=?) OR (user_id=? AND blocked_user_id=?)",(user_id,trip["user_id"],trip["user_id"],user_id)).fetchone()
        if blocked: raise HTTPException(404,"Open travel interest not found.")
        duplicate=db.execute("SELECT 1 FROM companion_requests r JOIN companion_trips t ON t.id=r.trip_id WHERE ((r.requester_id=? AND t.user_id=?) OR (r.requester_id=? AND t.user_id=?)) LIMIT 1",(user_id,trip["user_id"],trip["user_id"],user_id)).fetchone()
        if duplicate: raise HTTPException(409,"A connection request already exists between these accounts.")
        request_id=str(uuid.uuid4()); stamp=store.now()
        try: db.execute("INSERT INTO companion_requests VALUES(?,?,?,'pending',?,?)",(request_id,trip_id,user_id,stamp,stamp))
        except sqlite3.IntegrityError: raise HTTPException(409,"A request already exists for this travel interest.")
    return {"id":request_id,"status":"pending","detail":"The other person must accept before any connection is made."}


@app.get("/api/companion/requests")
def companion_requests(user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        incoming=db.execute("SELECT r.id,r.status,r.created_at,p.alias,r.requester_id user_id FROM companion_requests r JOIN companion_trips t ON t.id=r.trip_id JOIN companion_profiles p ON p.user_id=r.requester_id WHERE t.user_id=? ORDER BY r.created_at DESC LIMIT 100",(user_id,)).fetchall()
        outgoing=db.execute("SELECT r.id,r.status,r.created_at,p.alias,t.user_id user_id FROM companion_requests r JOIN companion_trips t ON t.id=r.trip_id JOIN companion_profiles p ON p.user_id=t.user_id WHERE r.requester_id=? ORDER BY r.created_at DESC LIMIT 100",(user_id,)).fetchall()
    return {"incoming":[dict(row) for row in incoming],"outgoing":[dict(row) for row in outgoing]}


@app.patch("/api/companion/requests/{request_id}")
def decide_companion_request(request_id: str, body: CompanionRequestDecision, user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        cur=db.execute("UPDATE companion_requests SET status=?,updated_at=? WHERE id=? AND status='pending' AND trip_id IN (SELECT id FROM companion_trips WHERE user_id=?)",
                       (body.status,store.now(),request_id,user_id))
        if not cur.rowcount: raise HTTPException(404,"Pending connection request not found.")
    return {"id":request_id,"status":body.status}


def _companion_request_for_user(db,request_id,user_id):
    return db.execute("""SELECT r.id,r.status,r.requester_id,t.user_id owner_id FROM companion_requests r
      JOIN companion_trips t ON t.id=r.trip_id WHERE r.id=? AND (r.requester_id=? OR t.user_id=?)""",
      (request_id,user_id,user_id)).fetchone()


def _companion_blocked(db,request):
    return db.execute("SELECT 1 FROM companion_blocks WHERE (user_id=? AND blocked_user_id=?) OR (user_id=? AND blocked_user_id=?)",
                      (request["requester_id"],request["owner_id"],request["owner_id"],request["requester_id"])).fetchone()


@app.get("/api/companion/requests/{request_id}/messages")
def get_companion_messages(request_id: str, user_id: int = Depends(require_user)) -> list[dict]:
    with store.connect() as db:
        request=_companion_request_for_user(db,request_id,user_id)
        if not request: raise HTTPException(404,"Connection request not found.")
        if _companion_blocked(db,request): raise HTTPException(404,"Connection request not found.")
        if request["status"]!="accepted": raise HTTPException(409,"Both people must accept before messaging.")
        rows=db.execute("SELECT id,sender_id,message_ciphertext,created_at FROM companion_messages WHERE request_id=? ORDER BY created_at LIMIT 200",(request_id,)).fetchall()
    try:
        return [{"id":row["id"],"sender_id":row["sender_id"],"message":store.decrypt_sensitive(row["message_ciphertext"]),"created_at":row["created_at"]} for row in rows]
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc


@app.post("/api/companion/requests/{request_id}/messages", status_code=201)
def send_companion_message(request_id: str, body: CompanionMessageInput, user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        request=_companion_request_for_user(db,request_id,user_id)
        if not request: raise HTTPException(404,"Connection request not found.")
        if _companion_blocked(db,request): raise HTTPException(404,"Connection request not found.")
        if request["status"]!="accepted": raise HTTPException(409,"Both people must accept before messaging.")
        count=db.execute("SELECT COUNT(*) FROM companion_messages WHERE sender_id=? AND created_at>=?",(user_id,(datetime.now(timezone.utc)-timedelta(hours=1)).isoformat())).fetchone()[0]
        if count>=30: raise HTTPException(429,"Message limit reached. Try again later.")
    try: ciphertext=store.encrypt_sensitive(body.message)
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    message_id=str(uuid.uuid4());stamp=store.now()
    with store.connect() as db:
        db.execute("INSERT INTO companion_messages VALUES(?,?,?,?,?)",(message_id,request_id,user_id,ciphertext,stamp))
    return {"id":message_id,"created_at":stamp,"detail":"Sent to the accepted companion. Avoid sharing home addresses or precise live location."}


@app.post("/api/companion/users/{target_user_id}/block", status_code=201)
def block_companion_user(target_user_id: int, user_id: int = Depends(require_user)) -> dict:
    if target_user_id==user_id: raise HTTPException(422,"You cannot block your own account.")
    with store.connect() as db:
        if not db.execute("SELECT 1 FROM users WHERE id=?",(target_user_id,)).fetchone(): raise HTTPException(404,"User not found.")
        db.execute("INSERT OR IGNORE INTO companion_blocks VALUES(?,?,?)",(user_id,target_user_id,store.now()))
        db.execute("UPDATE companion_requests SET status='rejected',updated_at=? WHERE status IN ('pending','accepted') AND ((requester_id=? AND trip_id IN (SELECT id FROM companion_trips WHERE user_id=?)) OR (requester_id=? AND trip_id IN (SELECT id FROM companion_trips WHERE user_id=?)))",
                   (store.now(),user_id,target_user_id,target_user_id,user_id))
    return {"status":"blocked"}


@app.delete("/api/companion/users/{target_user_id}/block")
def unblock_companion_user(target_user_id: int, user_id: int = Depends(require_user)) -> dict:
    with store.connect() as db:
        db.execute("DELETE FROM companion_blocks WHERE user_id=? AND blocked_user_id=?",(user_id,target_user_id))
    return {"status":"unblocked"}


@app.post("/api/companion/users/{target_user_id}/report", status_code=201)
def report_companion_user(target_user_id: int, body: CompanionModerationInput, user_id: int = Depends(require_user)) -> dict:
    if target_user_id==user_id: raise HTTPException(422,"You cannot report your own account.")
    with store.connect() as db:
        if not db.execute("SELECT 1 FROM users WHERE id=?",(target_user_id,)).fetchone(): raise HTTPException(404,"User not found.")
        report_id=str(uuid.uuid4())
        try: encrypted_reason=store.encrypt_sensitive(body.reason)
        except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
        db.execute("INSERT INTO companion_moderation(id,reporter_id,target_user_id,reason,created_at) VALUES(?,?,?,?,?)",
                   (report_id,user_id,target_user_id,encrypted_reason,store.now()))
        db.execute("INSERT OR IGNORE INTO companion_blocks VALUES(?,?,?)",(user_id,target_user_id,store.now()))
    return {"id":report_id,"status":"open","detail":"The account was blocked and the report is queued for administrator review."}


@app.get("/api/admin/companion-reports")
def admin_companion_reports(user_id: int = Depends(require_admin)) -> list[dict]:
    with store.connect() as db:
        rows=db.execute("SELECT id,reporter_id,target_user_id,reason,created_at,status FROM companion_moderation ORDER BY created_at DESC LIMIT 500").fetchall()
    try: return [{**dict(row),"reason":store.decrypt_sensitive(row["reason"])} for row in rows]
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc


@app.patch("/api/admin/companion-reports/{report_id}")
def resolve_companion_report(report_id: str, body: ReportStatusUpdate, user_id: int = Depends(require_admin)) -> dict:
    with store.connect() as db:
        cur=db.execute("UPDATE companion_moderation SET status=? WHERE id=?",(body.status,report_id))
        if not cur.rowcount: raise HTTPException(404,"Companion moderation report not found.")
    return {"id":report_id,"status":body.status}


@app.post("/api/admin/companion-users/{target_user_id}/disable")
def disable_companion_matching(target_user_id: int, user_id: int = Depends(require_admin)) -> dict:
    with store.connect() as db:
        cur=db.execute("UPDATE companion_profiles SET opted_in=0,updated_at=? WHERE user_id=?",(store.now(),target_user_id))
        if not cur.rowcount: raise HTTPException(404,"Companion profile not found.")
        db.execute("UPDATE companion_trips SET status='closed' WHERE user_id=?",(target_user_id,))
        db.execute("UPDATE companion_requests SET status='rejected',updated_at=? WHERE status IN ('pending','accepted') AND (requester_id=? OR trip_id IN (SELECT id FROM companion_trips WHERE user_id=?))",
                   (store.now(),target_user_id,target_user_id))
    return {"user_id":target_user_id,"matching":"disabled"}


@app.get("/api/admin/analytics")
def admin_analytics(user_id: int = Depends(require_admin)) -> dict:
    """Read the latest persisted Spark aggregates; never expose them publicly."""
    with store.connect() as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        needed = {"analytics_category", "analytics_daily", "analytics_hourly", "analytics_grid", "analytics_metadata"}
        if not needed.issubset(tables):
            return {"available": False, "detail": "Run python -m big_data.spark_batch after starting Spark."}
        metadata = dict(db.execute("SELECT key,value FROM analytics_metadata"))
        return {
            "available": True,
            "published_at": metadata.get("published_at"),
            "meaning": metadata.get("meaning"),
            "categories": [dict(row) for row in db.execute("SELECT category,reports,mean_severity FROM analytics_category ORDER BY reports DESC")],
            "daily": [dict(row) for row in db.execute("SELECT observed_day,reports FROM analytics_daily ORDER BY observed_day")],
            "hourly": [dict(row) for row in db.execute("SELECT observed_hour,reports FROM analytics_hourly ORDER BY observed_hour")],
            "grid": [dict(row) for row in db.execute("SELECT lat_cell,lon_cell,reports,mean_severity FROM analytics_grid ORDER BY reports DESC")],
        }


@app.get("/api/admin/summary")
def admin_summary(user_id: int = Depends(require_admin)) -> dict:
    with store.connect() as db:
        totals = db.execute("SELECT COUNT(*) reports, SUM(CASE WHEN status='open' THEN 1 ELSE 0 END) open_reports FROM reports WHERE observation_kind='environmental'").fetchone()
        categories = db.execute("SELECT category,COUNT(*) count,AVG(severity) mean_severity FROM reports WHERE observation_kind='environmental' GROUP BY category ORDER BY count DESC").fetchall()
        by_day = db.execute("SELECT substr(created_at,1,10) day,COUNT(*) count FROM reports WHERE observation_kind='environmental' GROUP BY day ORDER BY day").fetchall()
        by_hour = db.execute("SELECT substr(observed_at,12,2) hour,COUNT(*) count FROM reports WHERE observation_kind='environmental' GROUP BY hour ORDER BY hour").fetchall()
        urgent = db.execute("SELECT id,NULL user_id,category,description,description_ciphertext,latitude,longitude,severity,observed_at,status FROM reports WHERE observation_kind='environmental' ORDER BY severity DESC,created_at DESC LIMIT 100").fetchall()
        verification=db.execute("SELECT verification_status,COUNT(*) count FROM reports WHERE observation_kind='environmental' GROUP BY verification_status").fetchall()
        road_damage=db.execute("SELECT image_label,COUNT(*) count FROM reports WHERE observation_kind='environmental' AND image_label IS NOT NULL GROUP BY image_label ORDER BY count DESC").fetchall()
        confirmation_total=db.execute("SELECT COUNT(*) FROM report_confirmations c JOIN reports r ON r.id=c.report_id WHERE r.observation_kind='environmental'").fetchone()[0]
    return {"reports": totals["reports"] or 0, "open_reports": totals["open_reports"] or 0,
            "categories": [dict(r) for r in categories], "daily": [dict(r) for r in by_day],"hourly":[dict(r) for r in by_hour], "urgent": [_report_dict(r,True) for r in urgent],
            "verification": [dict(r) for r in verification],"road_damage_summaries":[dict(r) for r in road_damage],"independent_confirmations":confirmation_total,
            "interpretation": "Counts describe submitted environmental observations and complaints. They are not crime rates or predictions of personal safety."}


@app.get("/api/condition")
def condition_indicator(latitude: float = Query(..., ge=-90, le=90),
                        longitude: float = Query(..., ge=-180, le=180),
                        radius_km: float = Query(default=0.5, gt=0, le=25)) -> dict:
    from applied_ml.condition_model import condition_score
    lat_delta=radius_km/110.57; lon_delta=radius_km/(111.32*max(.2,math.cos(math.radians(latitude))))
    with store.connect() as db:
        rows=db.execute("SELECT r.severity,r.observation_kind,r.observed_at,r.category,r.verification_status,(SELECT MAX(0,SUM(CASE WHEN c.confirmation='present' THEN 1 ELSE -1 END)) FROM report_confirmations c WHERE c.report_id=r.id) confirmation_count FROM reports r WHERE r.latitude BETWEEN ? AND ? AND r.longitude BETWEEN ? AND ?",
                        (latitude-lat_delta,latitude+lat_delta,longitude-lon_delta,longitude+lon_delta)).fetchall()
    result=condition_score([dict(row) for row in rows])
    result["radius_km"]=radius_km
    result["center"]={"latitude":latitude,"longitude":longitude}
    result["observations"]=[{"category":row["category"],"severity":row["severity"],"observed_at":row["observed_at"],"verification_status":row["verification_status"],"confirmations":row["confirmation_count"] or 0} for row in rows if row["observation_kind"]=="environmental" and row["verification_status"]!="rejected"]
    return result


@app.get("/api/admin/heatmap")
def report_heatmap(cell_degrees: float = 0.01, user_id: int = Depends(require_admin)) -> dict:
    cell=max(0.002,min(float(cell_degrees),0.05))
    with store.connect() as db:
        rows=db.execute("SELECT latitude,longitude,severity,verification_status,(SELECT COUNT(*) FROM report_confirmations c WHERE c.report_id=reports.id) confirmations FROM reports WHERE observation_kind='environmental' AND verification_status!='rejected'").fetchall()
    bins={}
    for row in rows:
        key=(math.floor(row["latitude"]/cell),math.floor(row["longitude"]/cell))
        bins.setdefault(key,[]).append(row)
    cells=[{"latitude":(lat_bin+.5)*cell,"longitude":(lon_bin+.5)*cell,"count":len(values),
            "mean_severity":round(sum(row["severity"] for row in values)/len(values),2),
            "verified_count":sum(row["verification_status"]=="verified" for row in values),
            "independent_confirmations":sum(row["confirmations"] for row in values)}
           for (lat_bin,lon_bin),values in bins.items()]
    return {"cell_degrees":cell,"cells":cells,"reports":len(rows),"meaning":"Spatial density of submitted environmental complaints only; not crime incidence or route safety."}


@app.get("/api/admin/reports")
def admin_reports(limit: int = 500, user_id: int = Depends(require_admin)) -> list[dict]:
    with store.connect() as db:
        rows=db.execute("SELECT r.id,NULL user_id,r.category,r.description,r.description_ciphertext,r.private_location_ciphertext,r.latitude,r.longitude,r.severity,r.observed_at,r.created_at,r.status,r.sync_status,r.observation_kind,r.image_label,r.verification_status,(SELECT COUNT(*) FROM report_confirmations c WHERE c.report_id=r.id) confirmation_count FROM reports r WHERE r.observation_kind='environmental' ORDER BY r.created_at DESC LIMIT ?",(max(1,min(limit,2000)),)).fetchall()
        history={row["report_id"]:row for row in db.execute("SELECT h.report_id,h.action,h.admin_user_id,h.created_at,h.note_ciphertext,h.reporter_visible FROM report_review_history h JOIN (SELECT report_id,MAX(id) id FROM report_review_history GROUP BY report_id) latest ON latest.id=h.id").fetchall()}
    result=[]
    for row in rows:
        item=_report_dict(row,True)
        review=history.get(row["id"])
        item["review"]={"action":review["action"],"admin_user_id":review["admin_user_id"],"created_at":review["created_at"],
                         "note":store.decrypt_sensitive(review["note_ciphertext"]) if review["note_ciphertext"] else "",
                         "safe_for_reporter":bool(review["reporter_visible"])} if review else None
        result.append(item)
    return result


@app.patch("/api/admin/reports/{report_id}/status")
def update_report_status(report_id: str, body: ReportStatusUpdate, user_id: int = Depends(require_admin)) -> dict:
    stamp=store.now()
    with store.connect() as db:
        cur=db.execute("UPDATE reports SET status=? WHERE id=? AND observation_kind='environmental'",(body.status,report_id))
        if cur.rowcount:
            db.execute("INSERT INTO report_review_history(report_id,admin_user_id,action,note_ciphertext,created_at,reporter_visible) VALUES(?,?,?,?,?,?)",
                       (report_id,user_id,f"status:{body.status}",store.encrypt_sensitive(body.note.strip()) if body.note.strip() else None,stamp,int(body.safe_for_reporter and bool(body.note.strip()))))
    if not cur.rowcount: raise HTTPException(404,"Report not found")
    return {"id":report_id,"status":body.status,"reviewed_at":stamp}


@app.patch("/api/admin/reports/{report_id}/verification")
def update_report_verification(report_id: str,body: ReportVerificationUpdate,user_id: int = Depends(require_admin)) -> dict:
    verified_by=user_id if body.verification_status=="verified" else None
    stamp=store.now()
    with store.connect() as db:
        cur=db.execute("UPDATE reports SET verification_status=?,verified_by=? WHERE id=? AND observation_kind='environmental'",
                        (body.verification_status,verified_by,report_id))
        if cur.rowcount:
            db.execute("INSERT INTO report_review_history(report_id,admin_user_id,action,note_ciphertext,created_at,reporter_visible) VALUES(?,?,?,?,?,?)",
                       (report_id,user_id,f"verification:{body.verification_status}",store.encrypt_sensitive(body.note.strip()) if body.note.strip() else None,stamp,int(body.safe_for_reporter and bool(body.note.strip()))))
    if not cur.rowcount:raise HTTPException(404,"Environmental report not found")
    return {"id":report_id,"verification_status":body.verification_status,"reviewed_at":stamp,
            "meaning":"Administrative review status only; it is not independent official confirmation."}


def _assistant_facilities(origin: tuple[float,float], destination: Optional[tuple[float,float]], needs: list[str]) -> list[dict]:
    """Return only explicitly mapped categories near an origin or route corridor."""
    if not ROAD_DB_PATH.exists() or not needs: return []
    match={"pharmacy":{"pharmacy"},"toilet":{"public_toilet","toilet","restroom"},
           "hospital":{"hospital","clinic","doctors"},"police":{"police"},
           "cafe":{"cafe","restaurant"},"waiting_place":{"waiting_place","bench"},
           "public_transport":{"public_transport","bus","metro","rail_station"}}
    categories=set().union(*(match.get(need,set()) for need in needs))
    if not categories:return []
    coslat=max(.2,math.cos(math.radians(origin[0])))
    if destination:
        lat0,lon0=origin;lat1,lon1=destination
        lat_margin=1/110.57;lon_margin=1/(111.32*coslat)
        low_lat=min(lat0,lat1)-lat_margin;high_lat=max(lat0,lat1)+lat_margin
        low_lon=min(lon0,lon1)-lon_margin;high_lon=max(lon0,lon1)+lon_margin
    else:
        lat0,lon0=origin;lat_margin=3/110.57;lon_margin=3/(111.32*coslat)
        low_lat=lat0-lat_margin;high_lat=lat0+lat_margin;low_lon=lon0-lon_margin;high_lon=lon0+lon_margin
    with closing(sqlite3.connect(ROAD_DB_PATH)) as db:
        exists=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='facilities'").fetchone()
        if not exists:return []
        columns={row[1] for row in db.execute("PRAGMA table_info(facilities)")}
        address_sql=",address" if "address" in columns else ",''"
        rows=db.execute("SELECT id,category,name,lat,lon,osm_type"+address_sql+" FROM facilities WHERE lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?",
                        (low_lat,high_lat,low_lon,high_lon)).fetchall()
    result=[]
    for row in rows:
        category=str(row[1]).casefold()
        if category not in categories:continue
        x=float(row[4])*111.32*coslat;y=float(row[3])*110.57
        x0=lon0*111.32*coslat;y0=lat0*110.57
        if destination:
            x1=destination[1]*111.32*coslat;y1=destination[0]*110.57
            dx=x1-x0;dy=y1-y0;denom=dx*dx+dy*dy
            t=max(0,min(1,((x-x0)*dx+(y-y0)*dy)/(denom or 1)))
            distance=math.hypot(x-(x0+t*dx),y-(y0+t*dy))
            if distance>1.0:continue
            proximity=distance
        else:
            proximity=math.hypot(x-x0,y-y0)
            if proximity>3:continue
        origin_distance=math.hypot(x-x0,y-y0)
        result.append({"id":row[0],"category":row[1],"name":row[2],"latitude":row[3],"longitude":row[4],
                       "address":row[6] or "","distance_km":round(origin_distance,2),
                       "distance_from_route_km":round(proximity,2) if destination else None,
                       "opening_status":"unknown","source":"OpenStreetMap local cache"})
    result.sort(key=lambda value:value["distance_km"])
    return result


@app.post("/api/assistant/chat")
def assistant_chat(body: AssistantChatInput, user_id: Optional[int] = Depends(current_user)) -> dict:
    if (body.origin_latitude is None)!=(body.origin_longitude is None):
        raise HTTPException(422,"Provide both origin coordinates or neither.")
    if (body.destination_latitude is None)!=(body.destination_longitude is None):
        raise HTTPException(422,"Provide both destination coordinates or neither.")
    if body.location_source=="current" and (not body.location_consent or body.origin_latitude is None):
        raise HTTPException(422,"Choose current location in the app and grant explicit permission before sending it.")
    if body.origin_latitude is not None and body.location_source=="none":
        raise HTTPException(422,"Set location_source to manual or current when providing an origin.")
    session_id=body.session_id or str(uuid.uuid4())
    try: uuid.UUID(session_id)
    except ValueError as exc: raise HTTPException(422,"Invalid assistant session id") from exc
    now_dt=datetime.now(timezone.utc)
    expires_at=(now_dt.timestamp()+86400)
    with store.connect() as db:
        row=db.execute("SELECT user_id,context_json,expires_at FROM assistant_sessions WHERE id=?",(session_id,)).fetchone()
        if row and row["user_id"]!=user_id: raise HTTPException(404,"Assistant session not found")
        if row and row["expires_at"]>now_dt.isoformat():
            try: context=json.loads(row["context_json"])
            except json.JSONDecodeError: context={}
        else: context={}
    parsed=assistant_rules.classify_message(body.message)
    # A new category request replaces the previous search scope. Only an explicit
    # map follow-up reuses the last result set, preventing stale categories leaking in.
    if parsed["needs"]:
        context["needs"]=parsed["needs"]
        context["facility_results"]=[]
        if parsed["nearest"] and body.destination_latitude is None:
            context["destination"]=None
    elif "needs" not in context:
        context["needs"]=[]
    context["route_requested"]=bool(parsed["route_requested"])
    preserve_followup_context=not parsed["needs"] and not parsed["map_requested"]
    context["transit_requested"]=bool(parsed["transit_requested"] or (preserve_followup_context and context.get("transit_requested")))
    context["lighting_requested"]=bool(parsed["lighting_requested"] or (preserve_followup_context and context.get("lighting_requested")))
    context["preference"]=body.preference or (parsed["preference"] if parsed["preference"]!="balanced" else context.get("preference","balanced"))
    origin=context.get("origin");destination=context.get("destination")
    if body.origin_latitude is not None:
        origin=[body.origin_latitude,body.origin_longitude]
    if body.destination_latitude is not None and parsed["route_requested"]:
        destination=[body.destination_latitude,body.destination_longitude]
    elif parsed["needs"] and not parsed["route_requested"]:
        destination=None
    for point in parsed["coordinates"]:
        if not assistant_rules.validate_point(point):continue
        if context["route_requested"] and destination is None: destination=list(point)
        elif origin is None: origin=list(point)
        elif destination is None and point!=origin: destination=list(point)
    context["origin"]=origin;context["destination"]=destination
    recommendations=[];follow_up=[];lines=[]
    if context["lighting_requested"]:
        lines.append("I don’t have verified street-lighting data, so I can’t rank routes by lighting.")
    if context["transit_requested"]:
        lines.append("Verified bus/metro routes, station types and live arrivals are not available in this dataset. I can only calculate a walking route.")
    needs=context["needs"]
    if parsed["map_requested"] and not parsed["needs"]:
        found=context.get("facility_results",[])
        if found:
            recommendations.extend({"type":"facility",**item} for item in found)
            lines.append(f"Showing the {len(found)} previously found mapped place(s) on the travel map.")
        else:
            lines.append("There are no facility results in this conversation to show yet. Tell me what type of place to search for.")
    elif needs and not origin:
        follow_up.append("Choose Use my current location or select a starting place before I search the local facility map.")
    elif needs:
        found=_assistant_facilities(tuple(origin),tuple(destination) if destination else None,needs)
        context["facility_results"]=found
        categories={"pharmacy":"Pharmacies and medical stores","toilet":"Public washrooms","hospital":"Hospitals and clinics","police":"Police stations","public_transport":"Bus and metro facilities","cafe":"Cafes and restaurants","waiting_place":"Waiting places"}
        for need in needs:
            matching=[item for item in found if item["category"]=="pharmacy"] if need=="pharmacy" else []
            if need=="toilet": matching=[item for item in found if item["category"] in {"public_toilet","toilet","restroom"}]
            elif need=="hospital": matching=[item for item in found if item["category"] in {"hospital","clinic","doctors"}]
            elif need=="police": matching=[item for item in found if item["category"]=="police"]
            elif need=="public_transport": matching=[item for item in found if item["category"] in {"public_transport","bus","metro","rail_station"}]
            elif need=="cafe": matching=[item for item in found if item["category"] in {"cafe","restaurant"}]
            elif need=="waiting_place": matching=[item for item in found if item["category"] in {"waiting_place","bench"}]
            recommendations.extend({"type":"facility",**item} for item in matching)
            label=categories.get(need,need)
            if matching:
                names="; ".join(f"{item['name']} ({item['category']}, {item['distance_km']} km)" for item in matching)
                if need=="pharmacy": lines.append(f"{label}: {names}. Product stock is not verified; call ahead. Opening status is unknown.")
                else: lines.append(f"{label}: {names}. Opening status is unknown unless verified data is available.")
            elif need=="toilet": lines.append("Public washrooms: no mapped washrooms were found in the search area. The local facility cache is Bengaluru-focused and may not cover your current area.")
            else: lines.append(f"{label}: no matching mapped facilities were found in the search area. The local facility cache is Bengaluru-focused and may not cover your current area.")
    if context["route_requested"]:
        if origin and not destination and needs and parsed["nearest"] and context.get("facility_results"):
            closest=context["facility_results"][0]
            destination=[closest["latitude"],closest["longitude"]]
            context["destination"]=destination
        elif origin and not destination:
            follow_up.append("What destination should I use? Enter destination latitude and longitude or send them in your next message.")
        if origin and destination:
            try:
                calculated=route(origin[0],origin[1],destination[0],destination[1],context["preference"],mode="walking")
                recommendations.append({"type":"walking_routes",**calculated})
                lines.append("I calculated a walking route and any available alternative. The estimate uses mapped roads and submitted reports; it is not a safety guarantee.")
            except HTTPException as exc:
                detail=str(exc.detail)
                if "outside the cached pedestrian graph coverage" in detail:
                    lines.append("Walking route unavailable: the start or destination is outside the locally mapped Bengaluru pedestrian road graph. Facility results remain available; choose points within local road coverage or use a configured external routing provider.")
                else: lines.append(f"I could not calculate that route: {detail}")
    if not lines and not follow_up:
        follow_up.append("Tell me what you need, such as a pharmacy, hospital, public transport place or walking route.")
    response=" ".join(lines+follow_up)
    if not response:response="I can help with mapped places and walking routes using the local data."
    if context["lighting_requested"]:
        recommendations.append({"type":"data_limit","topic":"street_lighting","available":False})
    next_expiry=datetime.fromtimestamp(expires_at,tz=timezone.utc).isoformat()
    with store.connect() as db:
        db.execute("INSERT INTO assistant_sessions(id,user_id,context_json,updated_at,expires_at) VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET context_json=excluded.context_json,updated_at=excluded.updated_at,expires_at=excluded.expires_at",
                   (session_id,user_id,json.dumps(context,separators=(",",":")),store.now(),next_expiry))
    return {"session_id":session_id,"response":response,"recommendations":recommendations,"follow_up":follow_up,
            "needs":needs,"map_requested":parsed["map_requested"],"engine":"local_rules","stored":"intent slots only; raw messages are not stored","expires_in_hours":24}


@app.delete("/api/assistant/chat/{session_id}")
def clear_assistant_session(session_id: str,user_id: Optional[int] = Depends(current_user)) -> dict:
    with store.connect() as db:
        cur=db.execute("DELETE FROM assistant_sessions WHERE id=? AND user_id IS ?",(session_id,user_id))
    if not cur.rowcount:raise HTTPException(404,"Assistant session not found")
    return {"status":"cleared"}


@app.get("/api/assistant")
def explain_conditions(latitude: float = Query(..., ge=-90, le=90),
                       longitude: float = Query(..., ge=-180, le=180),
                       radius_km: float = Query(default=0.5, gt=0, le=25)) -> dict:
    condition=condition_indicator(latitude,longitude,radius_km)
    if condition["n"]==0:
        explanation="There are no environmental reports in this search area. That absence is missing information; it does not mean the area is safe or in good condition."
    else:
        latest=max((r["observed_at"] for r in condition["observations"]),default="unknown")
        explanation=f"The community has submitted {condition['n']} environmental observation(s) in the selected area. The reported-condition indicator is {condition['score']}/100 and reflects report severity only; the latest observation time is {latest}. Reports may be incomplete or outdated. This is not a crime prediction or a safety guarantee."
    return {"explanation":explanation,"basis":"Local submitted environmental observations only","condition":condition}


@app.get("/api/facilities")
def facilities(
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
    radius_km: float = Query(default=3, ge=0.1, le=25),
    category: Optional[Literal[
        "hospital", "clinic", "doctors", "pharmacy", "police", "public_toilet",
        "restaurant", "cafe", "waiting_place", "public_transport", "metro", "bus", "rail_station"
    ]] = None,
    q: Optional[str] = Query(default=None, max_length=100),
) -> dict:
    graph_path = ROAD_DB_PATH

    if not graph_path.exists():
        return {
            "items": [],
            "center": {"latitude": latitude, "longitude": longitude},
            "message": "Import the local OSM road graph and facility cache first."
        }

    with closing(sqlite3.connect(graph_path)) as db:
        db.row_factory = sqlite3.Row

        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='facilities'"
        ).fetchone()

        if not exists:
            return {
                "items": [],
                "center": {"latitude": latitude, "longitude": longitude},
                "message": "Run python -m geospatial.import_facilities first."
            }

        columns = {
            row["name"]
            for row in db.execute("PRAGMA table_info(facilities)").fetchall()
        }

        if "address" not in columns or "transport_type" not in columns:
            raise HTTPException(
                500,
                "Facility database needs updating. Run python -m geospatial.import_facilities."
            )

        sql = """
            SELECT id, category, name, lat, lon, osm_type,
                   address, transport_type
            FROM facilities
            WHERE lat BETWEEN ? AND ?
              AND lon BETWEEN ? AND ?
        """

        params = [
            latitude - radius_km / 110,
            latitude + radius_km / 110,
            longitude - radius_km / (
                110 * max(.2, math.cos(math.radians(latitude)))
            ),
            longitude + radius_km / (
                110 * max(.2, math.cos(math.radians(latitude)))
            ),
        ]

        if category:
            sql += " AND category = ?"
            params.append(category)

        rows = db.execute(sql, params).fetchall()

    items = []

    for row in rows:
        distance = math.hypot(
            (row["lon"] - longitude)
            * 111.32 * math.cos(math.radians(latitude)),
            (row["lat"] - latitude) * 110.57,
        )

        if distance <= radius_km:
            item = {
                "id": row["id"],
                "category": row["category"],
                "name": row["name"],
                "latitude": row["lat"],
                "longitude": row["lon"],
                "address": row["address"] or "",
                "transport_type": row["transport_type"] or "",
                "distance_km": round(distance, 2),
                "source": "OpenStreetMap local cache",
            }
            if q and q.strip():
                needle=q.strip().casefold()
                searchable=" ".join((item["name"],item["category"],item["address"])).casefold()
                if needle not in searchable:
                    continue
            items.append(item)

    items.sort(key=lambda item: item["distance_km"])

    return {
        "items": items[:100],
        "center": {
            "latitude": latitude,
            "longitude": longitude
        },
        "radius_km": radius_km,
        "offline_data": True,
    }

@app.get("/api/places/search")
def place_search(q: str = Query(min_length=1, max_length=160), limit: int = Query(default=8, ge=1, le=10),
                 local_only: bool = False) -> dict:
    """Search cached OSM facilities first, then use Photon only for cache misses."""
    from geospatial.place_search import search_places
    try:
        return search_places(q, ROAD_DB_PATH, limit, local_only=local_only)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/places/reverse")
def reverse_place(latitude: float = Query(ge=-90, le=90), longitude: float = Query(ge=-180, le=180)) -> dict:
    from geospatial.place_search import reverse_geocode
    return reverse_geocode(latitude, longitude, ROAD_DB_PATH)


@app.get("/api/route")
def route(start_lat: float, start_lon: float, end_lat: float, end_lon: float, preference: str = "balanced", mode: str = "walking",
          external_routing_consent: bool = False) -> dict:
    if mode not in {"walking", "bus", "metro", "mixed"}:
        raise HTTPException(422, "Choose walking, bus, metro, or mixed transport.")
    db_path = ROAD_DB_PATH
    from geospatial.external_routing import ExternalRoutingUnavailable, calculate as calculate_external
    consent_message=("These points are outside SafeWalk's local Bengaluru walking map. To continue, SafeWalk can send the two selected coordinates to an external OpenStreetMap pedestrian routing service. Confirm to continue.")
    if not db_path.exists():
        if not external_routing_consent:raise HTTPException(409,consent_message)
        try: walking=calculate_external((start_lat,start_lon),(end_lat,end_lon))
        except ExternalRoutingUnavailable as exc: raise HTTPException(503,f"External pedestrian routing failed: {exc}") from exc
        return walking
    from geospatial.routing import calculate_routes
    try:
        walking = calculate_routes(db_path, (start_lat,start_lon), (end_lat,end_lon), preference, store.DB_PATH)
    except ValueError as exc:
        if not external_routing_consent:raise HTTPException(409,consent_message) from exc
        try:
            walking=calculate_external((start_lat,start_lon),(end_lat,end_lon))
        except ExternalRoutingUnavailable as provider_error:
            raise HTTPException(503, f"Local walking graph did not cover the selected points, and external routing failed: {provider_error}") from exc
    if mode == "walking":
        return walking
    from geospatial.transit import nearby_transit_places
    endpoints = (("starting point", start_lat, start_lon), ("destination", end_lat, end_lon))
    walking_connections = []
    nearby_places = {"origin": [], "destination": []}
    for endpoint_name, latitude, longitude in endpoints:
        places = nearby_transit_places(latitude, longitude, mode, db_path)
        target_key = "origin" if endpoint_name == "starting point" else "destination"
        nearby_places[target_key] = places
        for place in places[:3]:
            try:
                connection = calculate_routes(db_path, (latitude,longitude),
                                              (place["latitude"],place["longitude"]), "shortest", store.DB_PATH)
                walking_connections.append({"endpoint": endpoint_name, "place": place,
                                            "routes": connection["routes"], "meaning": "Walking-only connection to a mapped public-transport place."})
                break
            except ValueError:
                continue
    mode_label = {"bus":"bus", "metro":"metro", "mixed":"mixed bus/metro"}[mode]
    return {"requested_mode": mode, "transit_available": False, "provider_status":"not_configured",
            "message": f"Live {mode_label} routes, service times, arrivals, transfers, and fares are not connected. SafeWalk did not create a transit itinerary.",
            "walking_options": walking["routes"], "recommendation": walking.get("recommendation"), "walking_connections": walking_connections,
            "nearby_transit_places": nearby_places,
            "limitations":["Nearby transport places come from an incomplete OpenStreetMap cache.",
                           "Walking connections are calculated by SafeWalk; transit legs are not available."],
            "future_provider_interface":"geospatial.transit.TransitProvider"}


@app.get("/api/roads")
def road_preview(limit: int = 500) -> dict:
    db_path = ROAD_DB_PATH
    if not db_path.exists():
        return {"type":"FeatureCollection","features":[],"message":"Run the road graph importer to enable cached road display."}
    with closing(sqlite3.connect(db_path)) as db:
        capped=max(1,min(limit,3000))
        total=db.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        stride=max(1,total//capped)
        rows = db.execute("SELECT lon1,lat1,lon2,lat2,highway,length FROM edges WHERE rowid % ? = 0 LIMIT ?", (stride,capped)).fetchall()
    features = [{"type":"Feature","properties":{"highway":r[4],"length":r[5]},"geometry":{"type":"LineString","coordinates":[[r[0],r[1]],[r[2],r[3]] ]}} for r in rows]
    return {"type":"FeatureCollection","features":features}

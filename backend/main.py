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

from fastapi import Cookie, Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from backend import assistant as assistant_rules, store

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
    observed_at: Optional[str] = None
    observation_kind: str = Field(default="environmental", pattern="^(environmental|crime_report)$")
    image_label: Optional[str] = None
    anonymous: bool = False


class PrivateRecordInput(BaseModel):
    record_type: Literal["period","symptom","mood"]
    data: dict[str, Any]

    @model_validator(mode="after")
    def validate_private_payload(self):
        if len(json.dumps(self.data,ensure_ascii=False))>2000:
            raise ValueError("Private record is too large.")
        if self.record_type=="period":
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}",str(self.data.get("last_period_start",""))):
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


class RatingInput(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    rating: int = Field(ge=1, le=5)
    note: str = Field(default="", max_length=500)
    observed_at: Optional[str] = None


class SOSInput(BaseModel):
    latitude: Optional[float] = Field(default=None, ge=-90, le=90)
    longitude: Optional[float] = Field(default=None, ge=-180, le=180)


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


class ReportStatusUpdate(BaseModel):
    status: Literal["open", "under_review", "resolved"]


class ReportVerificationUpdate(BaseModel):
    verification_status: Literal["unverified","verified","rejected"]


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
    # Explicit local operator configuration is the only admin bootstrap path.
    admin_username=os.getenv("SAFEWALK_ADMIN_USERNAME","").strip()
    if admin_username:
        with store.connect() as db:
            db.execute("UPDATE user_roles SET role='admin' WHERE user_id=(SELECT id FROM users WHERE username=?)",(admin_username,))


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


@app.get("/api/map/config")
def map_config() -> dict:
    from geospatial.place_search import _graph_center
    center = _graph_center(ROAD_DB_PATH)
    return {"tile_url": os.getenv("SAFEWALK_MAP_TILE_URL", "https://tile.openstreetmap.org/{z}/{x}/{y}.png"),
            "center": {"latitude": center[0], "longitude": center[1]} if center else None,
            "attribution": '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'}


@app.get("/api/status")
def status() -> dict:
    return {"service": "online", "database": str(store.DB_PATH), "road_data": "available" if ROADS_PATH.exists() else "missing",
            "road_graph_imported": ROAD_DB_PATH.exists(),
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
            role="admin" if body.username==os.getenv("SAFEWALK_ADMIN_USERNAME","").strip() and os.getenv("SAFEWALK_ADMIN_USERNAME","").strip() else "user"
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
        return [{"id":row["id"],"record_type":row["record_type"],"data":json.loads(store.decrypt_sensitive(row["payload_ciphertext"])),
                 "created_at":row["created_at"],"updated_at":row["updated_at"]} for row in rows]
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
    return {"status":"deleted"}


@app.post("/api/password-reset/request")
def request_password_reset(username: str = "") -> dict:
    # Do not reveal whether an account exists or expose an undelivered reset token.
    return {"status":"unavailable","detail":"Password reset delivery is not configured. No password was changed; contact the project administrator."}


@app.post("/api/password-reset/confirm")
def confirm_password_reset() -> dict:
    raise HTTPException(503,"Password reset cannot be completed until a verified email or SMS delivery provider is configured.")


@app.post("/api/reports", status_code=201)
def create_report(body: ReportInput, user_id: Optional[int] = Depends(current_user)) -> dict:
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
    rating_id, created = str(uuid.uuid4()), store.now()
    try: note_cipher=store.encrypt_sensitive(body.note)
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    with store.connect() as db:
        db.execute("INSERT INTO ratings(id,user_id,latitude,longitude,rating,note,observed_at,created_at,note_ciphertext) VALUES(?,?,?,?,?,'',?,?,?)",
                   (rating_id,user_id,body.latitude,body.longitude,body.rating,body.observed_at or created,created,note_cipher))
    return {"id": rating_id, "message": "Community observation saved."}


@app.post("/api/sos", status_code=201)
def queue_sos(body: SOSInput, user_id: int = Depends(require_user)) -> dict:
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


@app.get("/api/admin/summary")
def admin_summary(user_id: int = Depends(require_admin)) -> dict:
    with store.connect() as db:
        totals = db.execute("SELECT COUNT(*) reports, SUM(CASE WHEN status='open' THEN 1 ELSE 0 END) open_reports FROM reports WHERE observation_kind='environmental'").fetchone()
        categories = db.execute("SELECT category,COUNT(*) count,AVG(severity) mean_severity FROM reports WHERE observation_kind='environmental' GROUP BY category ORDER BY count DESC").fetchall()
        by_day = db.execute("SELECT substr(created_at,1,10) day,COUNT(*) count FROM reports WHERE observation_kind='environmental' GROUP BY day ORDER BY day").fetchall()
        by_hour = db.execute("SELECT substr(observed_at,12,2) hour,COUNT(*) count FROM reports WHERE observation_kind='environmental' GROUP BY hour ORDER BY hour").fetchall()
        urgent = db.execute("SELECT id,NULL user_id,category,description,description_ciphertext,latitude,longitude,severity,observed_at,status FROM reports WHERE observation_kind='environmental' ORDER BY severity DESC,created_at DESC LIMIT 100").fetchall()
        verification=db.execute("SELECT verification_status,COUNT(*) count FROM reports WHERE observation_kind='environmental' GROUP BY verification_status").fetchall()
        confirmation_total=db.execute("SELECT COUNT(*) FROM report_confirmations c JOIN reports r ON r.id=c.report_id WHERE r.observation_kind='environmental'").fetchone()[0]
    return {"reports": totals["reports"] or 0, "open_reports": totals["open_reports"] or 0,
            "categories": [dict(r) for r in categories], "daily": [dict(r) for r in by_day],"hourly":[dict(r) for r in by_hour], "urgent": [_report_dict(r,True) for r in urgent],
            "verification": [dict(r) for r in verification],"independent_confirmations":confirmation_total,
            "interpretation": "Counts describe submitted environmental observations and complaints. They are not crime rates or predictions of personal safety."}


@app.get("/api/condition")
def condition_indicator(latitude: float = 12.9716, longitude: float = 77.5946, radius_km: float = 0.5) -> dict:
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
        rows=db.execute("SELECT r.id,NULL user_id,r.category,r.description,r.description_ciphertext,r.private_location_ciphertext,r.latitude,r.longitude,r.severity,r.observed_at,r.created_at,r.status,r.sync_status,r.observation_kind,r.verification_status,(SELECT COUNT(*) FROM report_confirmations c WHERE c.report_id=r.id) confirmation_count FROM reports r WHERE r.observation_kind='environmental' ORDER BY r.created_at DESC LIMIT ?",(max(1,min(limit,2000)),)).fetchall()
    return [_report_dict(row,True) for row in rows]


@app.patch("/api/admin/reports/{report_id}/status")
def update_report_status(report_id: str, body: ReportStatusUpdate, user_id: int = Depends(require_admin)) -> dict:
    with store.connect() as db:
        cur=db.execute("UPDATE reports SET status=? WHERE id=? AND observation_kind='environmental'",(body.status,report_id))
    if not cur.rowcount: raise HTTPException(404,"Report not found")
    return {"id":report_id,"status":body.status}


@app.patch("/api/admin/reports/{report_id}/verification")
def update_report_verification(report_id: str,body: ReportVerificationUpdate,user_id: int = Depends(require_admin)) -> dict:
    verified_by=user_id if body.verification_status=="verified" else None
    with store.connect() as db:
        cur=db.execute("UPDATE reports SET verification_status=?,verified_by=? WHERE id=? AND observation_kind='environmental'",
                        (body.verification_status,verified_by,report_id))
    if not cur.rowcount:raise HTTPException(404,"Environmental report not found")
    return {"id":report_id,"verification_status":body.verification_status,
            "meaning":"Administrative review status only; it is not independent official confirmation."}


def _assistant_facilities(origin: tuple[float,float], destination: Optional[tuple[float,float]], needs: list[str]) -> list[dict]:
    """Find mapped places near the start or inside a broad straight-line corridor."""
    if not ROAD_DB_PATH.exists() or not needs: return []
    match={"pharmacy":("pharmacy",),"toilet":("toilet","restroom"),"hospital":("hospital",),
           "police":("police",),"cafe":("cafe",),"public_transport":("public_transport",)}
    terms=tuple(term for need in needs for term in match.get(need,()))
    if not terms:return []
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
        rows=db.execute("SELECT id,category,name,lat,lon,osm_type FROM facilities WHERE lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?",
                        (low_lat,high_lat,low_lon,high_lon)).fetchall()
    result=[]
    for row in rows:
        category=str(row[1]).casefold()
        if not any(term in category for term in terms):continue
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
        result.append({"id":row[0],"category":row[1],"name":row[2],"latitude":row[3],"longitude":row[4],
                       "distance_km":round(proximity,2),"source":"OpenStreetMap local cache"})
    result.sort(key=lambda value:value["distance_km"])
    return result[:5]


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
    context["needs"]=list(dict.fromkeys(context.get("needs",[])+parsed["needs"]))
    context["route_requested"]=bool(context.get("route_requested") or parsed["route_requested"] or parsed["transit_requested"] or body.destination_latitude is not None)
    context["transit_requested"]=bool(context.get("transit_requested") or parsed["transit_requested"])
    context["lighting_requested"]=bool(context.get("lighting_requested") or parsed["lighting_requested"])
    context["preference"]=body.preference or (parsed["preference"] if parsed["preference"]!="balanced" else context.get("preference","balanced"))
    origin=context.get("origin");destination=context.get("destination")
    if body.origin_latitude is not None:
        origin=[body.origin_latitude,body.origin_longitude]
    if body.destination_latitude is not None:
        destination=[body.destination_latitude,body.destination_longitude]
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
    if (needs or context["route_requested"]) and not origin:
        follow_up.append("Choose Use my current location or enter a manual origin before I search or route.")
    elif needs:
        found=_assistant_facilities(tuple(origin),tuple(destination) if destination else None,needs)
        if found:
            recommendations.extend({"type":"facility",**item} for item in found)
            lines.append(f"I found {len(found)} mapped place(s) matching your requested needs. These come from the local OpenStreetMap cache; opening status is unknown.")
        else:
            lines.append("I could not find a matching place in the local map cache. This may mean the cache has no matching entry, not that none exists.")
    if context["route_requested"]:
        if origin and not destination:
            follow_up.append("What destination should I use? Enter destination latitude and longitude or send them in your next message.")
        elif origin and destination:
            try:
                calculated=route(origin[0],origin[1],destination[0],destination[1],context["preference"],mode="walking")
                recommendations.append({"type":"walking_routes",**calculated})
                lines.append("I calculated a walking route and any available alternative. The estimate uses mapped roads and submitted reports; it is not a safety guarantee.")
            except HTTPException as exc:
                lines.append(f"I could not calculate that route: {exc.detail}")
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
            "needs":needs,"engine":"local_rules","stored":"intent slots only; raw messages are not stored","expires_in_hours":24}


@app.delete("/api/assistant/chat/{session_id}")
def clear_assistant_session(session_id: str,user_id: Optional[int] = Depends(current_user)) -> dict:
    with store.connect() as db:
        cur=db.execute("DELETE FROM assistant_sessions WHERE id=? AND user_id IS ?",(session_id,user_id))
    if not cur.rowcount:raise HTTPException(404,"Assistant session not found")
    return {"status":"cleared"}


@app.get("/api/assistant")
def explain_conditions(latitude: float = 12.9716, longitude: float = 77.5946, radius_km: float = 0.5) -> dict:
    condition=condition_indicator(latitude,longitude,radius_km)
    if condition["n"]==0:
        explanation="There are no environmental reports in this search area. That absence is missing information; it does not mean the area is safe or in good condition."
    else:
        latest=max((r["observed_at"] for r in condition["observations"]),default="unknown")
        explanation=f"The community has submitted {condition['n']} environmental observation(s) in the selected area. The reported-condition indicator is {condition['score']}/100 and reflects report severity only; the latest observation time is {latest}. Reports may be incomplete or outdated. This is not a crime prediction or a safety guarantee."
    return {"explanation":explanation,"basis":"Local submitted environmental observations only","condition":condition}


@app.get("/api/facilities")
def facilities(latitude: float = 12.9716, longitude: float = 77.5946, radius_km: float = 3) -> dict:
    graph_path=ROAD_DB_PATH
    if not graph_path.exists():
        return {"items": [], "center": {"latitude": latitude, "longitude": longitude},"message":"Import the local OSM road graph and facility cache first."}
    with closing(sqlite3.connect(graph_path)) as db:
        exists=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='facilities'").fetchone()
        if not exists:
            return {"items": [], "center": {"latitude": latitude, "longitude": longitude},"message":"Run `python -m geospatial.import_facilities` to add nearby facilities from the preserved local Overpass cache."}
        rows=db.execute("SELECT id,category,name,lat,lon,osm_type FROM facilities WHERE lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?",
                        (latitude-radius_km/110,latitude+radius_km/110,longitude-radius_km/(110*max(.2,math.cos(math.radians(latitude)))),longitude+radius_km/(110*max(.2,math.cos(math.radians(latitude)))))).fetchall()
    items=[]
    for row in rows:
        distance=math.hypot((row[4]-longitude)*111.32*math.cos(math.radians(latitude)),(row[3]-latitude)*110.57)
        if distance<=radius_km: items.append({"id":row[0],"category":row[1],"name":row[2],"latitude":row[3],"longitude":row[4],"distance_km":round(distance,2),"source":"OpenStreetMap local cache"})
    items.sort(key=lambda item:item["distance_km"])
    return {"items":items[:100],"center":{"latitude":latitude,"longitude":longitude},"radius_km":radius_km,"offline_data":True}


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
def route(start_lat: float, start_lon: float, end_lat: float, end_lon: float, preference: str = "balanced", mode: str = "walking") -> dict:
    if mode not in {"walking", "bus", "metro", "mixed"}:
        raise HTTPException(422, "Choose walking, bus, metro, or mixed transport.")
    db_path = ROAD_DB_PATH
    if not db_path.exists():
        raise HTTPException(503, "Road graph not imported. Run: python -m geospatial.import_roads")
    from geospatial.routing import calculate_routes
    try:
        walking = calculate_routes(db_path, (start_lat,start_lon), (end_lat,end_lon), preference, store.DB_PATH)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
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
            "walking_options": walking["routes"], "walking_connections": walking_connections,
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

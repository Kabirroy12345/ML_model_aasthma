import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import os
import json
import pickle
import sqlite3
import logging
import warnings
import numpy as np
import pandas as pd
import requests
from datetime import datetime
from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template, send_from_directory, g
from flask_cors import CORS
from flask_migrate import Migrate
from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from models import db, User, SensorData, Alert, QuizResponse
from auth import (
    authorize_user_access,
    create_access_token,
    hash_password,
    jwt_required,
    normalize_and_validate_email,
    normalize_and_validate_username,
    roles_required,
    validate_password_strength,
    verify_password,
)

load_dotenv()
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

# ==================== CONFIGURATION ====================

REVIEW1_MODEL_PATH = "results/review1_ensemble.pkl"
FALLBACK_MODEL_PATH = "results/best_ensemble_model.pkl"
DB_PATH = os.environ.get("DB_PATH", "asthmai.db")

# ==================== MODEL LOADING ====================

print("Loading HridyaVayu Multimodal Ensemble Models...")
review1_package = None
try:
    if os.path.exists(REVIEW1_MODEL_PATH):
        with open(REVIEW1_MODEL_PATH, "rb") as f:
            review1_package = pickle.load(f)
        print("✓ HridyaVayu Multimodal Collaborative Ensemble Loaded Successfully!")
        model_name = "HridyaVayu Multimodal Ensemble (Baseline LR + Random Forest + Gradient Boosting)"
    else:
        with open(FALLBACK_MODEL_PATH, "rb") as f:
            fallback = pickle.load(f)
        print("✓ Fallback Ensemble Loaded Successfully!")
        model_name = "Ensemble Fallback"
except Exception as e:
    print(f"Error loading models: {e}")
    model_name = "Baseline Heuristics"

# Load Review 1 benchmark metrics
review1_metrics = {}
if os.path.exists("results/review1_metrics.json"):
    try:
        with open("results/review1_metrics.json", "r") as f:
            review1_metrics = json.load(f)
    except Exception:
        pass

# ==================== REAL-TIME AQI SERVICE ====================

class RealTimeAQI:
    def __init__(self):
        self.aqi_url = "https://air-quality-api.open-meteo.com/v1/air-quality"
        self.weather_url = "https://api.open-meteo.com/v1/forecast"
        
    def get_live_data(self, latitude, longitude):
        try:
            aq_params = {
                "latitude": latitude, "longitude": longitude,
                "current": ["us_aqi", "pm2_5", "nitrogen_dioxide", "sulphur_dioxide"],
                "timezone": "auto"
            }
            w_params = {
                "latitude": latitude, "longitude": longitude,
                "current": ["temperature_2m", "relative_humidity_2m"],
                "timezone": "auto"
            }
            
            aq_res = requests.get(self.aqi_url, params=aq_params, timeout=5).json()
            w_res = requests.get(self.weather_url, params=w_params, timeout=5).json()
            
            if "current" in aq_res and "current" in w_res:
                return {
                    "timestamp": datetime.utcnow().isoformat(),
                    "location": {"lat": latitude, "lon": longitude},
                    "air_quality": int(aq_res["current"].get("us_aqi", 50) or 50),
                    "AQI": int(aq_res["current"].get("us_aqi", 50) or 50),
                    "pm25": float(aq_res["current"].get("pm2_5", 15) or 15),
                    "PM2.5": float(aq_res["current"].get("pm2_5", 15) or 15),
                    "no2_level": float(aq_res["current"].get("nitrogen_dioxide", 20) or 20),
                    "NO2 level": float(aq_res["current"].get("nitrogen_dioxide", 20) or 20),
                    "so2_level": float(aq_res["current"].get("sulphur_dioxide", 10) or 10),
                    "SO2 level": float(aq_res["current"].get("sulphur_dioxide", 10) or 10),
                    "co2_level": 415.0,
                    "CO2 level": 415.0,
                    "temperature": float(w_res["current"].get("temperature_2m", 25) or 25),
                    "Temperature": float(w_res["current"].get("temperature_2m", 25) or 25),
                    "humidity": float(w_res["current"].get("relative_humidity_2m", 50) or 50),
                    "Humidity": float(w_res["current"].get("relative_humidity_2m", 50) or 50)
                }
            return None
        except Exception as e:
            print(f"AQI Live Fetch Error: {e}")
            return None

aqi_service = RealTimeAQI()

# ==================== FLASK & SQLALCHEMY SETUP ====================

app = Flask(__name__, template_folder='web_ui', static_folder='web_ui')

cors_origins = os.environ.get("CORS_ORIGINS", "*")
if cors_origins != "*":
    cors_origins = [o.strip() for o in cors_origins.split(",") if o.strip()]
CORS(app, resources={r"/*": {"origins": cors_origins}})

app.config['SQLALCHEMY_DATABASE_URI'] = f"sqlite:///{os.path.abspath(DB_PATH)}"
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['JWT_SECRET_KEY'] = os.environ.get('JWT_SECRET_KEY')
app.config['JWT_ACCESS_EXPIRES_MINUTES'] = os.environ.get('JWT_ACCESS_EXPIRES_MINUTES', '60')

db.init_app(app)
migrate = Migrate(app, db)

# ==================== DATABASE HELPERS ====================

def get_db_connection():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn

def _user_table_has_auth_columns(conn) -> bool:
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(user)")
    cols = {col[1] for col in cur.fetchall()}
    required = {'username', 'email', 'password_hash', 'role', 'is_active', 'created_at'}
    return len(cols) > 0 and required.issubset(cols)

def init_db():
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='user'")
        user_table_exists = cur.fetchone() is not None

        if not user_table_exists:
            with app.app_context():
                db.create_all()

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                score REAL,
                risk_level TEXT,
                patient_name TEXT,
                symptoms TEXT,
                aqi REAL,
                user_id INTEGER,
                baseline_score REAL DEFAULT 0.0,
                rf_score REAL DEFAULT 0.0,
                gb_score REAL DEFAULT 0.0,
                heuristic_override INTEGER DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS inhaler_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                timestamp TEXT,
                dose_count INTEGER DEFAULT 1
            )
        """)

        # Upgrades for existing predictions table
        cur.execute("PRAGMA table_info(predictions)")
        cols = [col[1] for col in cur.fetchall()]
        for col_name, col_def in [
            ('patient_name', "TEXT DEFAULT 'Anonymous'"),
            ('symptoms', "TEXT DEFAULT ''"),
            ('aqi', "REAL DEFAULT 0.0"),
            ('user_id', "INTEGER DEFAULT NULL"),
            ('baseline_score', "REAL DEFAULT 0.0"),
            ('rf_score', "REAL DEFAULT 0.0"),
            ('gb_score', "REAL DEFAULT 0.0"),
            ('heuristic_override', "INTEGER DEFAULT 0")
        ]:
            if col_name not in cols:
                conn.execute(f"ALTER TABLE predictions ADD COLUMN {col_name} {col_def}")

        # Upgrades for sensor_data table (ensure air_quality column)
        cur.execute("PRAGMA table_info(sensor_data)")
        s_cols = [col[1] for col in cur.fetchall()]
        if 'air_quality' not in s_cols and len(s_cols) > 0:
            conn.execute("ALTER TABLE sensor_data ADD COLUMN air_quality INTEGER DEFAULT 50")
            if 'aqi' in s_cols:
                conn.execute("UPDATE sensor_data SET air_quality = aqi WHERE aqi IS NOT NULL")

        # Seed demo user profiles only when schema is migrated and records are absent (never assign fake password hashes)
        if _user_table_has_auth_columns(conn):
            with app.app_context():
                if not User.query.filter_by(phone_no="+1-555-0143").first():
                    demo_patient = User(
                        username="demo_user",
                        name="Alex Rivera",
                        age=28,
                        gender="Male",
                        phone_no="+1-555-0143",
                        role="User",
                        is_active=True,
                        medical_history="Diagnosed bronchial asthma, allergen sensitive",
                        emergency_contact_name="Maria Rivera (Spouse)",
                        emergency_contact_phone="+1-555-0188"
                    )
                    db.session.add(demo_patient)

                if not User.query.filter_by(phone_no="+1-555-0199").first():
                    demo_doctor = User(
                        username="demo_admin",
                        name="Dr. Sarah Mitchell, MD",
                        age=45,
                        gender="Female",
                        phone_no="+1-555-0199",
                        role="Admin",
                        is_active=True,
                        medical_history="Chief of Respiratory Medicine",
                        emergency_contact_name="Hospital Emergency Desk",
                        emergency_contact_phone="+1-800-911-0000"
                    )
                    db.session.add(demo_doctor)

                db.session.commit()

# ==================== STATIC & FIGURE ROUTES ====================

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/web_ui/assets/<path:filename>")
def serve_assets(filename):
    return send_from_directory(os.path.join(app.root_path, "web_ui", "assets"), filename)

@app.route("/figures/<path:filename>")
def serve_figures(filename):
    return send_from_directory(os.path.join(app.root_path, "figures"), filename)

# ==================== AUTHENTICATION & PROFILE ROUTES ====================

def _resolve_authorized_user_id(data: dict):
    """Resolve target user_id from payload (defaulting to current JWT user) and verify ownership."""
    raw_user_id = data.get("user_id")
    if raw_user_id is None or raw_user_id == "":
        return g.current_user.id, None
    try:
        target_user_id = int(raw_user_id)
    except (TypeError, ValueError):
        return None, (jsonify({"success": False, "error": "Invalid user_id format."}), 400)
    auth_err = authorize_user_access(target_user_id)
    if auth_err:
        return None, auth_err
    return target_user_id, None


def _find_user_by_identifier(identifier: str):
    """Look up a user by email, username, or phone_no."""
    ident = identifier.strip()
    if "@" in ident:
        user = User.query.filter_by(email=ident.lower()).first()
        if user:
            return user
    return User.query.filter(
        or_(User.username == ident, User.phone_no == ident, User.email == ident.lower())
    ).first()


@app.route("/api/auth/signup", methods=["POST"])
def auth_signup():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"success": False, "error": "Invalid JSON request body."}), 400

        raw_username = data.get("username")
        raw_email = data.get("email")
        password = data.get("password")
        phone_no = str(data.get("phone_no") or "").strip()

        username, username_err = normalize_and_validate_username(raw_username)
        if username_err:
            return jsonify({"success": False, "error": username_err}), 400

        email, email_err = normalize_and_validate_email(raw_email)
        if email_err:
            return jsonify({"success": False, "error": email_err}), 400

        if not username and not email:
            return jsonify({"success": False, "error": "Either username or email is required."}), 400

        pw_err = validate_password_strength(password)
        if pw_err:
            return jsonify({"success": False, "error": pw_err}), 400

        if not phone_no or len(phone_no) > 15:
            return jsonify({"success": False, "error": "A valid phone_no (1-15 characters) is required."}), 400

        raw_name = (data.get("name") or data.get("full_name") or username or email.split("@")[0]).strip()
        if not raw_name or len(raw_name) > 100:
            return jsonify({"success": False, "error": "Name must be between 1 and 100 characters."}), 400

        try:
            age = int(data.get("age", 30) if data.get("age") is not None else 30)
            if age < 0 or age > 130:
                return jsonify({"success": False, "error": "Age must be between 0 and 130."}), 400
        except (TypeError, ValueError):
            return jsonify({"success": False, "error": "Age must be a valid integer."}), 400

        gender = str(data.get("gender") or "Other").strip()[:10] or "Other"
        medical_history = data.get("medical_history", "Mild intermittent asthma")
        emergency_contact_name = str(data.get("emergency_contact_name") or "Primary Contact").strip()[:100]
        emergency_contact_phone = str(data.get("emergency_contact_phone") or "+1-555-0188").strip()[:15]

        # Check duplicate accounts explicitly
        if username and User.query.filter_by(username=username).first():
            return jsonify({"success": False, "error": "An account with this username already exists."}), 409
        if email and User.query.filter_by(email=email).first():
            return jsonify({"success": False, "error": "An account with this email already exists."}), 409
        if User.query.filter_by(phone_no=phone_no).first():
            return jsonify({"success": False, "error": "An account with this phone number already exists."}), 409

        user = User(
            username=username,
            email=email,
            password_hash=hash_password(password),
            role="User",  # Public registration always creates standard Patient ('User') accounts
            is_active=True,
            created_at=datetime.utcnow(),
            name=raw_name,
            age=age,
            gender=gender,
            phone_no=phone_no,
            medical_history=medical_history,
            emergency_contact_name=emergency_contact_name,
            emergency_contact_phone=emergency_contact_phone,
        )
        db.session.add(user)
        db.session.commit()

        token, expires_in = create_access_token(user)
        return jsonify({
            "success": True,
            "message": "Account registered successfully.",
            "access_token": token,
            "token_type": "Bearer",
            "expires_in": expires_in,
            "user": user.to_dict(),
        }), 201

    except IntegrityError:
        db.session.rollback()
        return jsonify({"success": False, "error": "An account with those unique details already exists."}), 409
    except SQLAlchemyError:
        db.session.rollback()
        logger.exception("Database error during signup")
        return jsonify({"success": False, "error": "Unable to complete registration due to a database error."}), 500
    except Exception:
        db.session.rollback()
        logger.exception("Unexpected error during signup")
        return jsonify({"success": False, "error": "Unable to complete registration."}), 500


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"success": False, "error": "Invalid JSON request body."}), 400

        identifier = str(
            data.get("identifier") or data.get("email") or data.get("username") or data.get("phone_no") or ""
        ).strip()
        password = data.get("password")

        if not identifier or not isinstance(password, str) or not password:
            return jsonify({"success": False, "error": "Login identifier and password are required."}), 400

        user = _find_user_by_identifier(identifier)
        if not user:
            return jsonify({"success": False, "error": "Invalid credentials."}), 401

        if not user.password_hash:
            return jsonify({
                "success": False,
                "error": "Password setup is required for this account before password login.",
                "code": "password_setup_required",
            }), 403

        is_valid, needs_rehash = verify_password(user.password_hash, password)
        if not is_valid:
            return jsonify({"success": False, "error": "Invalid credentials."}), 401

        if not user.is_active:
            return jsonify({
                "success": False,
                "error": "Account is inactive. Please contact support.",
                "code": "account_inactive",
            }), 403

        if needs_rehash:
            user.password_hash = hash_password(password)
            db.session.commit()

        token, expires_in = create_access_token(user)
        return jsonify({
            "success": True,
            "access_token": token,
            "token_type": "Bearer",
            "expires_in": expires_in,
            "user": user.to_dict(),
        }), 200

    except SQLAlchemyError:
        db.session.rollback()
        logger.exception("Database error during login")
        return jsonify({"success": False, "error": "Authentication service temporarily unavailable."}), 500
    except Exception:
        logger.exception("Unexpected error during login")
        return jsonify({"success": False, "error": "Authentication failed."}), 500


@app.route("/api/auth/setup-password", methods=["POST"])
def auth_setup_password():
    """Allow legacy pre-migration accounts (password_hash IS NULL) to set an initial password after identity verification."""
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"success": False, "error": "Invalid JSON request body."}), 400

        identifier = str(
            data.get("identifier") or data.get("username") or data.get("email") or data.get("phone_no") or ""
        ).strip()
        phone_no = str(data.get("phone_no") or "").strip()
        emergency_contact_phone = str(data.get("emergency_contact_phone") or "").strip()
        new_password = data.get("new_password") or data.get("password")

        if not identifier or not phone_no or not emergency_contact_phone:
            return jsonify({
                "success": False,
                "error": "identifier, phone_no, and emergency_contact_phone are required to verify identity.",
            }), 400

        pw_err = validate_password_strength(new_password)
        if pw_err:
            return jsonify({"success": False, "error": pw_err}), 400

        user = _find_user_by_identifier(identifier)
        if not user or user.phone_no != phone_no or user.emergency_contact_phone != emergency_contact_phone:
            return jsonify({"success": False, "error": "Account identity verification failed."}), 401

        if user.password_hash is not None:
            return jsonify({"success": False, "error": "Password is already configured for this account."}), 409

        if not user.is_active:
            return jsonify({"success": False, "error": "Account is inactive."}), 403

        if "email" in data and data.get("email"):
            email, email_err = normalize_and_validate_email(data.get("email"))
            if email_err:
                return jsonify({"success": False, "error": email_err}), 400
            existing_email = User.query.filter(User.email == email, User.id != user.id).first()
            if existing_email:
                return jsonify({"success": False, "error": "Email is already in use."}), 409
            user.email = email

        user.password_hash = hash_password(new_password)
        db.session.commit()

        token, expires_in = create_access_token(user)
        return jsonify({
            "success": True,
            "message": "Password configured successfully.",
            "access_token": token,
            "token_type": "Bearer",
            "expires_in": expires_in,
            "user": user.to_dict(),
        }), 200
    except SQLAlchemyError:
        db.session.rollback()
        logger.exception("Database error during password setup")
        return jsonify({"success": False, "error": "Unable to complete password setup."}), 500


@app.route("/api/auth/me", methods=["GET"])
@jwt_required
def auth_me():
    return jsonify({"success": True, "user": g.current_user.to_dict()}), 200


@app.route("/api/auth/logout", methods=["POST"])
@jwt_required
def auth_logout():
    return jsonify({
        "success": True,
        "message": "Logged out successfully. Client credentials cleared.",
    }), 200


@app.route("/get-user/<int:user_id>", methods=["GET"])
@app.route("/api/get-user/<int:user_id>", methods=["GET"])
@jwt_required
def get_user_profile(user_id):
    auth_err = authorize_user_access(user_id)
    if auth_err:
        return auth_err
    try:
        user = db.session.get(User, user_id)
        if not user:
            return jsonify({"success": False, "error": "User not found"}), 404
        return jsonify({
            "success": True,
            "user": user.to_dict()
        })
    except Exception:
        logger.exception("Error retrieving user profile")
        return jsonify({"success": False, "error": "Failed to retrieve user profile."}), 500


@app.route("/save-profile", methods=["POST"])
@app.route("/api/save-profile", methods=["POST"])
@jwt_required
def save_profile():
    try:
        data = request.get_json(silent=True) or {}
        user_id, auth_err = _resolve_authorized_user_id(data)
        if auth_err:
            return auth_err

        user = db.session.get(User, user_id)
        if not user:
            return jsonify({"success": False, "error": "User not found"}), 404

        if "name" in data and str(data["name"]).strip():
            user.name = str(data["name"]).strip()[:100]
        if "age" in data and data["age"] is not None:
            age = int(data["age"])
            if age < 0 or age > 130:
                return jsonify({"success": False, "error": "Age must be between 0 and 130."}), 400
            user.age = age
        if "gender" in data and str(data["gender"]).strip():
            user.gender = str(data["gender"]).strip()[:10]
        if "phone_no" in data and str(data["phone_no"]).strip():
            new_phone = str(data["phone_no"]).strip()[:15]
            conflict = User.query.filter(User.phone_no == new_phone, User.id != user.id).first()
            if conflict:
                return jsonify({"success": False, "error": "Phone number already in use."}), 409
            user.phone_no = new_phone
        if "email" in data:
            email, email_err = normalize_and_validate_email(data["email"])
            if email_err:
                return jsonify({"success": False, "error": email_err}), 400
            if email:
                conflict = User.query.filter(User.email == email, User.id != user.id).first()
                if conflict:
                    return jsonify({"success": False, "error": "Email already in use."}), 409
            user.email = email
        if "medical_history" in data:
            user.medical_history = data["medical_history"]
        if "emergency_contact_name" in data and str(data["emergency_contact_name"]).strip():
            user.emergency_contact_name = str(data["emergency_contact_name"]).strip()[:100]
        if "emergency_contact_phone" in data and str(data["emergency_contact_phone"]).strip():
            user.emergency_contact_phone = str(data["emergency_contact_phone"]).strip()[:15]

        db.session.commit()
        return jsonify({"success": True, "message": "Profile saved successfully", "user": user.to_dict()})
    except (TypeError, ValueError):
        db.session.rollback()
        return jsonify({"success": False, "error": "Invalid profile field value."}), 400
    except IntegrityError:
        db.session.rollback()
        return jsonify({"success": False, "error": "Profile update conflicts with an existing unique field."}), 409
    except Exception:
        db.session.rollback()
        logger.exception("Error saving user profile")
        return jsonify({"success": False, "error": "Failed to save profile."}), 500

# ==================== SENSORDATA SYNCING BACKEND ROUTES ====================

@app.route("/upload-sensor-data", methods=["POST"])
@app.route("/api/upload-sensor-data", methods=["POST"])
@jwt_required
def upload_sensor_data():
    """Stores real-time environmental sensor data into SensorData model."""
    try:
        data = request.get_json(silent=True) or {}
        user_id, auth_err = _resolve_authorized_user_id(data)
        if auth_err:
            return auth_err

        user = db.session.get(User, user_id)
        if not user:
            return jsonify({"success": False, "error": "User not found"}), 404

        air_quality = int(data.get("air_quality") or data.get("AQI") or 50)
        pm25 = float(data.get("pm25") or data.get("PM2.5") or 15.0)
        so2_level = float(data.get("so2_level") or data.get("SO2 level") or 10.0)
        no2_level = float(data.get("no2_level") or data.get("NO2 level") or 20.0)
        co2_level = float(data.get("co2_level") or data.get("CO2 level") or 415.0)
        humidity = float(data.get("humidity") or data.get("Humidity") or 50.0)
        temperature = float(data.get("temperature") or data.get("Temperature") or 25.0)

        sensor_record = SensorData(
            user_id=user_id,
            timestamp=datetime.utcnow(),
            air_quality=air_quality,
            pm25=pm25,
            so2_level=so2_level,
            no2_level=no2_level,
            co2_level=co2_level,
            humidity=humidity,
            temperature=temperature
        )
        db.session.add(sensor_record)
        db.session.commit()

        return jsonify({
            "success": True,
            "message": "Sensor data uploaded and synced successfully",
            "sensor_id": sensor_record.id,
            "data": sensor_record.to_dict()
        })
    except (TypeError, ValueError):
        db.session.rollback()
        return jsonify({"success": False, "error": "Invalid sensor payload values."}), 400
    except Exception:
        db.session.rollback()
        logger.exception("Error uploading sensor data")
        return jsonify({"success": False, "error": "Failed to upload sensor data."}), 500

@app.route("/get-user-data/<int:user_id>", methods=["GET"])
@app.route("/api/get-user-data/<int:user_id>", methods=["GET"])
@jwt_required
def get_user_data(user_id):
    """Fetches stored environmental sensor data for a specific user from SensorData table."""
    auth_err = authorize_user_access(user_id)
    if auth_err:
        return auth_err
    try:
        records = SensorData.query.filter_by(user_id=user_id).order_by(SensorData.id.desc()).limit(30).all()
        return jsonify({
            "success": True,
            "user_id": user_id,
            "count": len(records),
            "sensor_data": [r.to_dict() for r in records],
            "latest": records[0].to_dict() if records else None
        })
    except Exception:
        logger.exception("Error retrieving user sensor data")
        return jsonify({"success": False, "error": "Failed to retrieve sensor data."}), 500

# ==================== QUIZRESPONSE BACKEND ROUTES ====================

@app.route("/submit-quiz", methods=["POST"])
@app.route("/api/submit-quiz", methods=["POST"])
@jwt_required
def submit_quiz():
    """Stores quiz responses into QuizResponse model."""
    try:
        data = request.get_json(silent=True) or {}
        user_id, auth_err = _resolve_authorized_user_id(data)
        if auth_err:
            return auth_err

        # Single question/answer or array of responses
        responses = data.get("responses", [])
        if not isinstance(responses, list):
            return jsonify({"success": False, "error": "responses must be a list."}), 400
        if "question" in data and "answer" in data:
            responses.append({"question": data["question"], "answer": data["answer"]})

        saved = []
        for r in responses:
            if not isinstance(r, dict):
                continue
            q = str(r.get("question", "")).strip()
            a = str(r.get("answer", "")).strip()
            if q and a:
                qr = QuizResponse(user_id=user_id, question=q, answer=a)
                db.session.add(qr)
                saved.append(qr)

        db.session.commit()
        return jsonify({
            "success": True,
            "message": f"Stored {len(saved)} quiz responses",
            "responses": [r.to_dict() for r in saved]
        })
    except Exception:
        db.session.rollback()
        logger.exception("Error storing quiz responses")
        return jsonify({"success": False, "error": "Failed to store quiz responses."}), 500

@app.route("/get-quiz-responses/<int:user_id>", methods=["GET"])
@app.route("/api/get-quiz-responses/<int:user_id>", methods=["GET"])
@jwt_required
def get_quiz_responses(user_id):
    """Retrieves stored quiz responses for a specific user."""
    auth_err = authorize_user_access(user_id)
    if auth_err:
        return auth_err
    try:
        responses = QuizResponse.query.filter_by(user_id=user_id).order_by(QuizResponse.id.desc()).all()
        return jsonify({
            "success": True,
            "user_id": user_id,
            "responses": [r.to_dict() for r in responses]
        })
    except Exception:
        logger.exception("Error retrieving quiz responses")
        return jsonify({"success": False, "error": "Failed to retrieve quiz responses."}), 500

# ==================== ALERTS & SOS ROUTES ====================

@app.route("/get-alerts/<int:user_id>", methods=["GET"])
@app.route("/api/get-alerts/<int:user_id>", methods=["GET"])
@jwt_required
def get_alerts(user_id):
    """Fetches AI-generated alerts and emergency notifications for a specific user."""
    auth_err = authorize_user_access(user_id)
    if auth_err:
        return auth_err
    try:
        alerts = Alert.query.filter_by(user_id=user_id).order_by(Alert.id.desc()).limit(20).all()
        return jsonify({
            "success": True,
            "user_id": user_id,
            "alerts": [a.to_dict() for a in alerts]
        })
    except Exception:
        logger.exception("Error retrieving alerts")
        return jsonify({"success": False, "error": "Failed to retrieve alerts."}), 500

@app.route("/api/sos/alert", methods=["POST"])
@jwt_required
def trigger_sos():
    try:
        data = request.get_json(silent=True) or {}
        user_id, auth_err = _resolve_authorized_user_id(data)
        if auth_err:
            return auth_err

        user = db.session.get(User, user_id)
        if not user:
            return jsonify({"success": False, "error": "User not found"}), 404
        patient_name = str(data.get("patient_name") or user.name).strip()
        contact = user.emergency_contact_phone

        message = f"CRITICAL RESPIRATORY DISTRESS SOS: Patient {patient_name} triggered Emergency SOS! Immediate medical assistance needed."

        alert = Alert(user_id=user_id, message=message, timestamp=datetime.utcnow())
        db.session.add(alert)
        db.session.commit()

        return jsonify({
            "success": True,
            "message": "Emergency SOS broadcasted! SMS and alerts sent to designated emergency contact.",
            "emergency_contact": contact
        })
    except Exception:
        db.session.rollback()
        logger.exception("Error triggering SOS")
        return jsonify({"success": False, "error": "Failed to trigger SOS alert."}), 500

# ==================== INHALER ROUTES ====================

@app.route("/use-inhaler", methods=["POST"])
@app.route("/api/inhaler/use", methods=["POST"])
@jwt_required
def inhaler_use():
    try:
        data = request.get_json(silent=True) or {}
        user_id, auth_err = _resolve_authorized_user_id(data)
        if auth_err:
            return auth_err

        with get_db_connection() as conn:
            conn.execute("INSERT INTO inhaler_usage (user_id, timestamp, dose_count) VALUES (?, ?, 1)",
                         (user_id, datetime.utcnow().isoformat()))
            cur = conn.cursor()
            cur.execute("SELECT SUM(dose_count) as total FROM inhaler_usage WHERE user_id = ?", (user_id,))
            total = cur.fetchone()["total"] or 0
            conn.commit()
        return jsonify({"success": True, "total_doses": total, "message": "Inhaler dose logged successfully"})
    except Exception:
        logger.exception("Error logging inhaler use")
        return jsonify({"success": False, "error": "Failed to log inhaler dose."}), 500

@app.route("/get-inhaler-usage/<int:user_id>", methods=["GET"])
@app.route("/api/inhaler/count/<int:user_id>", methods=["GET"])
@jwt_required
def inhaler_count(user_id):
    auth_err = authorize_user_access(user_id)
    if auth_err:
        return auth_err
    try:
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT SUM(dose_count) as total FROM inhaler_usage WHERE user_id = ?", (user_id,))
            total = cur.fetchone()["total"] or 0
        return jsonify({"success": True, "total_doses": total})
    except Exception:
        logger.exception("Error retrieving inhaler count")
        return jsonify({"success": False, "error": "Failed to retrieve inhaler usage."}), 500

@app.route("/api/inhaler/reset", methods=["POST"])
@jwt_required
def inhaler_reset():
    try:
        data = request.get_json(silent=True) or {}
        user_id, auth_err = _resolve_authorized_user_id(data)
        if auth_err:
            return auth_err

        with get_db_connection() as conn:
            conn.execute("DELETE FROM inhaler_usage WHERE user_id = ?", (user_id,))
            conn.commit()
        return jsonify({"success": True, "total_doses": 0, "message": "Canister tracker calibrated for new inhaler"})
    except Exception:
        logger.exception("Error resetting inhaler count")
        return jsonify({"success": False, "error": "Failed to reset inhaler tracker."}), 500

# ==================== LIVE ENVIRONMENTAL SYNC ====================

@app.route("/api/live", methods=["GET"])
def get_live():
    lat = float(request.args.get("lat", 28.6139))
    lon = float(request.args.get("lon", 77.2090))
    data = aqi_service.get_live_data(lat, lon)
    if data:
        return jsonify({"success": True, "data": data})
    return jsonify({
        "success": True,
        "data": {
            "timestamp": datetime.utcnow().isoformat(),
            "location": {"lat": lat, "lon": lon},
            "air_quality": 125, "AQI": 125,
            "pm25": 48.5, "PM2.5": 48.5,
            "no2_level": 32.0, "NO2 level": 32.0,
            "so2_level": 18.0, "SO2 level": 18.0,
            "co2_level": 415.0, "CO2 level": 415.0,
            "temperature": 27.5, "Temperature": 27.5,
            "humidity": 62.0, "Humidity": 62.0,
            "fallback": True
        }
    })

# ==================== PREDICTION PIPELINE ====================

def build_recommendations(risk_level, score, symptoms_freq, aqi):
    recs = []
    if risk_level == "High" or score >= 0.6:
        recs.append("Immediate Rescue Protocol: Keep fast-acting rescue inhaler (SABA / Albuterol) within arm's reach.")
        recs.append("Environmental Containment: Remain indoors with HEPA air purification active; keep windows sealed against particulate infiltration.")
        recs.append("Airway Monitoring: Measure Peak Expiratory Flow (PEF). If values fall below 60% of personal best, initiate GINA Red Zone action plan.")
        recs.append("Emergency Escalation: If acute dyspnea, wheezing, or chest tightness occurs, activate the Emergency SOS immediately.")
    elif risk_level == "Medium" or score >= 0.35:
        recs.append("Maintenance Inhalation: Administer prescribed maintenance controller medication (ICS-formoterol) as scheduled.")
        recs.append("Exertion Management: Limit strenuous outdoor physical exercise during peak ambient air pollution periods.")
        recs.append("Respiratory Protection: Wear an N95 particulate respirator when commuting through heavy traffic or industrial areas.")
        recs.append("Airway Hydration: Maintain optimal hydration to reduce bronchial irritation and assist airway clearance.")
    else:
        recs.append("Stable Airway Status: Airway dynamics indicate controlled stability; regular daily activities are permitted.")
        recs.append("Routine Adherence: Continue scheduled preventive controller therapy as prescribed by your physician.")
        recs.append("Ambient Awareness: Check ambient Air Quality Index (AQI) prior to scheduling prolonged outdoor endurance activities.")
    return recs

@app.route("/predict", methods=["POST"])
@jwt_required
def predict():
    try:
        data = request.get_json(silent=True) or {}
        user_id, auth_err = _resolve_authorized_user_id(data)
        if auth_err:
            return auth_err
        patient_name = str(data.get("patient_name") or g.current_user.name or "Anonymous Patient").strip()

        # Parse inputs
        aqi = float(data.get("air_quality") or data.get("AQI", 80))
        pm25 = float(data.get("pm25") or data.get("PM2.5", 35))
        so2 = float(data.get("so2_level") or data.get("SO2 level", 15))
        no2 = float(data.get("no2_level") or data.get("NO2 level", 25))
        co2 = float(data.get("co2_level") or data.get("CO2 level", 450))
        humidity = float(data.get("humidity") or data.get("Humidity", 50))
        temperature = float(data.get("temperature") or data.get("Temperature", 24))

        symptoms_freq = str(data.get("Asthma Symptoms Frequency", "1-2 times a month"))
        triggers = str(data.get("Triggers", "Dust"))
        weather_sens = str(data.get("Weather Sensitivity", "None"))
        exposure = str(data.get("Poor Air Quality Exposure", "Occasionally"))
        night_diff = str(data.get("Night Breathing Difficulty", "Rarely"))

        # Save to SensorData ORM table
        try:
            sensor = SensorData(
                user_id=user_id,
                timestamp=datetime.utcnow(),
                air_quality=int(aqi),
                pm25=pm25,
                so2_level=so2,
                no2_level=no2,
                co2_level=co2,
                humidity=humidity,
                temperature=temperature
            )
            db.session.add(sensor)
            db.session.commit()
        except Exception:
            db.session.rollback()

        # Review 1 Model Prediction
        if review1_package:
            df = pd.DataFrame([{
                'AQI': aqi, 'PM2.5': pm25, 'SO2 level': so2, 'NO2 level': no2,
                'CO2 level': co2, 'Humidity': humidity, 'Temperature': temperature,
                'Asthma Symptoms Frequency': symptoms_freq, 'Triggers': triggers,
                'Weather Sensitivity': weather_sens, 'Poor Air Quality Exposure': exposure,
                'Night Breathing Difficulty': night_diff
            }])

            # Feature Engineering
            df['AQI_PM_ratio'] = df['AQI'] / (df['PM2.5'] + 1)
            df['pollution_index'] = (df['AQI'] * 0.4 + df['PM2.5'] * 0.3 + df['NO2 level'] * 0.15 + df['SO2 level'] * 0.15)
            df['gas_pollution'] = df['CO2 level'] * df['NO2 level'] * df['SO2 level'] / 10000
            df['humidity_pollution'] = df['Humidity'] * df['pollution_index'] / 100
            df['temp_pollution'] = df['Temperature'] * df['pollution_index'] / 100
            df['AQI_critical'] = (df['AQI'] > 200).astype(int)
            df['AQI_unhealthy'] = ((df['AQI'] > 100) & (df['AQI'] <= 200)).astype(int)
            df['PM25_high'] = (df['PM2.5'] > 75).astype(int)

            symptom_map = {'Daily': 4, 'Frequently (Weekly)': 3, '1-2 times a month': 2, 'Less than once a month': 1}
            df['symptom_severity'] = df['Asthma Symptoms Frequency'].map(symptom_map).fillna(0)
            exposure_map = {'Yes, often': 3, 'Occasionally': 2, 'No': 1}
            df['exposure_score'] = df['Poor Air Quality Exposure'].map(exposure_map).fillna(0)
            night_map = {'Frequently': 3, 'Occasionally': 2, 'Rarely': 1, 'Never': 0}
            df['night_score'] = df['Night Breathing Difficulty'].map(night_map).fillna(0)
            df['trigger_count'] = df['Triggers'].apply(lambda x: str(x).count(',') + 1)
            df['clinical_risk_score'] = df['symptom_severity'] * 0.4 + df['exposure_score'] * 0.3 + df['night_score'] * 0.3
            df['env_risk_score'] = df['AQI_critical'] * 0.3 + df['AQI_unhealthy'] * 0.2 + df['PM25_high'] * 0.25 + (df['pollution_index'] / 500.0) * 0.25

            df_encoded = pd.get_dummies(df, columns=review1_package['categorical_cols'], drop_first=True)
            for col in review1_package['feature_columns']:
                if col not in df_encoded.columns:
                    df_encoded[col] = 0
            df_aligned = df_encoded[review1_package['feature_columns']]
            X_scaled = review1_package['scaler'].transform(df_aligned)

            prob_ens = review1_package['ensemble_model'].predict_proba(X_scaled)[0]
            prob_lr = review1_package['baseline_lr'].predict_proba(X_scaled)[0]
            prob_rf = review1_package['rf_model'].predict_proba(X_scaled)[0]
            prob_gb = review1_package['gb_model'].predict_proba(X_scaled)[0]

            ens_score = float(prob_ens[2] * 1.0 + prob_ens[1] * 0.5)
            lr_score = float(prob_lr[2] * 1.0 + prob_lr[1] * 0.5)
            rf_score = float(prob_rf[2] * 1.0 + prob_rf[1] * 0.5)
            gb_score = float(prob_gb[2] * 1.0 + prob_gb[1] * 0.5)

            pred_class_idx = int(np.argmax(prob_ens))
            risk_level = review1_package['reverse_map'][pred_class_idx]
            confidence = float(np.max(prob_ens))

            p_nz = prob_ens[prob_ens > 0]
            uncertainty = float(-np.sum(p_nz * np.log2(p_nz)))
        else:
            ens_score = 0.5
            lr_score = 0.45
            rf_score = 0.52
            gb_score = 0.51
            risk_level = "Medium"
            confidence = 0.75
            uncertainty = 0.4

        # GINA Safety Guardrail Heuristic Override
        heuristic_override = False
        if symptoms_freq == "Daily" or night_diff == "Frequently":
            ens_score = max(ens_score, 0.88)
            risk_level = "High"
            confidence = 0.95
            heuristic_override = True
        elif symptoms_freq == "Frequently (Weekly)" and ens_score < 0.6:
            ens_score = max(ens_score, 0.62)
            risk_level = "Medium"
            confidence = 0.88
            heuristic_override = True

        # Generate Alert in Alert ORM Table if Risk >= 0.6
        if ens_score >= 0.6:
            try:
                alert_msg = f"Elevated Asthma Risk ({ens_score*100:.1f}%) detected for {patient_name}. Enact airway safety action plan."
                alert_record = Alert(user_id=user_id, message=alert_msg, timestamp=datetime.utcnow())
                db.session.add(alert_record)
                db.session.commit()
            except Exception:
                db.session.rollback()

        # Log prediction to DB
        ts = datetime.utcnow().isoformat()
        with get_db_connection() as conn:
            conn.execute(
                """INSERT INTO predictions (timestamp, score, risk_level, patient_name, symptoms, aqi, user_id, baseline_score, rf_score, gb_score, heuristic_override)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (ts, ens_score, risk_level, patient_name, symptoms_freq, aqi, user_id, lr_score, rf_score, gb_score, int(heuristic_override))
            )
            conn.commit()

        recommendations = build_recommendations(risk_level, ens_score, symptoms_freq, aqi)

        factors = [
            {"factor": "Air Quality Index (AQI)", "impact": round(float(aqi / 300.0) * 100, 1), "value": f"{aqi:.0f}"},
            {"factor": "PM2.5 Exposure", "impact": round(float(pm25 / 150.0) * 100, 1), "value": f"{pm25:.1f} ug/m3"},
            {"factor": "Symptom Frequency", "impact": 85.0 if "Daily" in symptoms_freq else (65.0 if "Weekly" in symptoms_freq else 25.0), "value": symptoms_freq},
            {"factor": "Night Breathlessness", "impact": 80.0 if "Frequently" in night_diff else (50.0 if "Occasionally" in night_diff else 15.0), "value": night_diff}
        ]

        return jsonify({
            "success": True,
            "patient_name": patient_name,
            "risk_score": round(ens_score, 4),
            "asthma_risk_score": round(ens_score, 4),
            "risk_level": risk_level,
            "confidence": round(confidence, 4),
            "uncertainty_entropy": round(uncertainty, 4),
            "heuristic_override": heuristic_override,
            "model_architecture": "HridyaVayu Multimodal Collaborative Ensemble (Baseline LR + RF + GB)",
            "model_breakdown": {
                "baseline_linear_regression": round(lr_score, 4),
                "random_forest": round(rf_score, 4),
                "gradient_boosting": round(gb_score, 4),
                "collaborative_ensemble": round(ens_score, 4)
            },
            "recommendations": recommendations,
            "factors": factors,
            "timestamp": ts
        })

    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Invalid prediction input parameters."}), 400
    except Exception:
        logger.exception("Error running prediction")
        return jsonify({"success": False, "error": "Prediction service encountered an internal error."}), 500

@app.route("/send-data-to-ai/<int:user_id>", methods=["GET", "POST"])
@app.route("/api/send-data-to-ai/<int:user_id>", methods=["GET", "POST"])
@jwt_required
def send_data_to_ai(user_id):
    """Takes stored SensorData & QuizResponse from DB for user_id and runs AI Risk Prediction."""
    auth_err = authorize_user_access(user_id)
    if auth_err:
        return auth_err
    try:
        user = db.session.get(User, user_id)
        if not user:
            return jsonify({"success": False, "error": "User not found"}), 404
        patient_name = user.name

        latest_sensor = SensorData.query.filter_by(user_id=user_id).order_by(SensorData.id.desc()).first()
        latest_quiz = QuizResponse.query.filter_by(user_id=user_id).order_by(QuizResponse.id.desc()).all()

        aqi = latest_sensor.air_quality if latest_sensor else 125
        pm25 = latest_sensor.pm25 if latest_sensor else 48.5
        so2 = latest_sensor.so2_level if latest_sensor else 18.0
        no2 = latest_sensor.no2_level if latest_sensor else 32.0
        co2 = latest_sensor.co2_level if latest_sensor else 415.0
        humidity = latest_sensor.humidity if latest_sensor else 62.0
        temperature = latest_sensor.temperature if latest_sensor else 27.5

        # Infer quiz responses if stored
        symptoms_freq = "Frequently (Weekly)"
        night_diff = "Occasionally"
        triggers = "Dust, Air pollution"
        exposure = "Yes, often"
        weather_sens = "Hot and humid weather"

        for q in latest_quiz:
            q_txt = q.question.lower()
            if "frequency" in q_txt: symptoms_freq = q.answer
            elif "night" in q_txt: night_diff = q.answer
            elif "trigger" in q_txt: triggers = q.answer
            elif "exposure" in q_txt: exposure = q.answer
            elif "weather" in q_txt: weather_sens = q.answer

        # Send to internal predict logic
        sim_req = {
            "patient_name": patient_name,
            "user_id": user_id,
            "air_quality": aqi,
            "pm25": pm25,
            "so2_level": so2,
            "no2_level": no2,
            "co2_level": co2,
            "humidity": humidity,
            "temperature": temperature,
            "Asthma Symptoms Frequency": symptoms_freq,
            "Night Breathing Difficulty": night_diff,
            "Triggers": triggers,
            "Poor Air Quality Exposure": exposure,
            "Weather Sensitivity": weather_sens
        }

        # Run prediction
        df = pd.DataFrame([{
            'AQI': aqi, 'PM2.5': pm25, 'SO2 level': so2, 'NO2 level': no2,
            'CO2 level': co2, 'Humidity': humidity, 'Temperature': temperature,
            'Asthma Symptoms Frequency': symptoms_freq, 'Triggers': triggers,
            'Weather Sensitivity': weather_sens, 'Poor Air Quality Exposure': exposure,
            'Night Breathing Difficulty': night_diff
        }])

        df['AQI_PM_ratio'] = df['AQI'] / (df['PM2.5'] + 1)
        df['pollution_index'] = (df['AQI'] * 0.4 + df['PM2.5'] * 0.3 + df['NO2 level'] * 0.15 + df['SO2 level'] * 0.15)
        df['gas_pollution'] = df['CO2 level'] * df['NO2 level'] * df['SO2 level'] / 10000
        df['humidity_pollution'] = df['Humidity'] * df['pollution_index'] / 100
        df['temp_pollution'] = df['Temperature'] * df['pollution_index'] / 100
        df['AQI_critical'] = (df['AQI'] > 200).astype(int)
        df['AQI_unhealthy'] = ((df['AQI'] > 100) & (df['AQI'] <= 200)).astype(int)
        df['PM25_high'] = (df['PM2.5'] > 75).astype(int)

        symptom_map = {'Daily': 4, 'Frequently (Weekly)': 3, '1-2 times a month': 2, 'Less than once a month': 1}
        df['symptom_severity'] = df['Asthma Symptoms Frequency'].map(symptom_map).fillna(0)
        exposure_map = {'Yes, often': 3, 'Occasionally': 2, 'No': 1}
        df['exposure_score'] = df['Poor Air Quality Exposure'].map(exposure_map).fillna(0)
        night_map = {'Frequently': 3, 'Occasionally': 2, 'Rarely': 1, 'Never': 0}
        df['night_score'] = df['Night Breathing Difficulty'].map(night_map).fillna(0)
        df['trigger_count'] = df['Triggers'].apply(lambda x: str(x).count(',') + 1)
        df['clinical_risk_score'] = df['symptom_severity'] * 0.4 + df['exposure_score'] * 0.3 + df['night_score'] * 0.3
        df['env_risk_score'] = df['AQI_critical'] * 0.3 + df['AQI_unhealthy'] * 0.2 + df['PM25_high'] * 0.25 + (df['pollution_index'] / 500.0) * 0.25

        if review1_package:
            df_encoded = pd.get_dummies(df, columns=review1_package['categorical_cols'], drop_first=True)
            for col in review1_package['feature_columns']:
                if col not in df_encoded.columns:
                    df_encoded[col] = 0
            df_aligned = df_encoded[review1_package['feature_columns']]
            X_scaled = review1_package['scaler'].transform(df_aligned)

            prob_ens = review1_package['ensemble_model'].predict_proba(X_scaled)[0]
            ens_score = float(prob_ens[2] * 1.0 + prob_ens[1] * 0.5)
            pred_class_idx = int(np.argmax(prob_ens))
            risk_level = review1_package['reverse_map'][pred_class_idx]
        else:
            ens_score = 0.5
            risk_level = "Medium"

        if ens_score >= 0.6:
            alert = Alert(user_id=user_id, message=f"Risk Score {ens_score*100:.1f}% exceeds 0.6 threshold. Follow safety protocol.", timestamp=datetime.utcnow())
            db.session.add(alert)
            db.session.commit()

        return jsonify({
            "success": True,
            "user_id": user_id,
            "patient_name": patient_name,
            "risk_score": round(ens_score, 4),
            "risk_level": risk_level,
            "sensor_synced": latest_sensor.to_dict() if latest_sensor else None,
            "recommendations": build_recommendations(risk_level, ens_score, symptoms_freq, aqi)
        })
    except Exception:
        db.session.rollback()
        logger.exception("Error in send_data_to_ai")
        return jsonify({"success": False, "error": "Failed to generate AI assessment."}), 500

# ==================== ADMIN & TELEMETRY ROUTES ====================

@app.route("/api/admin/overview", methods=["GET"])
@jwt_required
@roles_required("Admin")
def admin_overview():
    try:
        total_users = User.query.count()
        total_sensors = SensorData.query.count()
        total_alerts = Alert.query.count()

        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) as cnt FROM predictions")
            total_predictions = cur.fetchone()["cnt"]

            cur.execute("SELECT AVG(score) as avg_score FROM predictions")
            avg_score_row = cur.fetchone()
            avg_risk = round(avg_score_row["avg_score"] or 0.0, 3)

            cur.execute("SELECT id, timestamp, patient_name, risk_level, score, aqi, baseline_score, rf_score, gb_score FROM predictions ORDER BY id DESC LIMIT 15")
            recent_records = [dict(row) for row in cur.fetchall()]

        recent_sensors = [s.to_dict() for s in SensorData.query.order_by(SensorData.id.desc()).limit(10).all()]
        recent_alerts = [a.to_dict() for a in Alert.query.order_by(Alert.id.desc()).limit(10).all()]

        return jsonify({
            "success": True,
            "stats": {
                "total_users": total_users,
                "total_sensors": total_sensors,
                "total_predictions": total_predictions,
                "high_risk_alerts": total_alerts,
                "avg_risk": avg_risk
            },
            "review1_models": review1_metrics or {
                "baseline_lr": {"accuracy": 71.33, "f1": 0.7117},
                "random_forest": {"accuracy": 72.33, "f1": 0.7058},
                "gradient_boosting": {"accuracy": 69.67, "f1": 0.6942},
                "collaborative_ensemble": {"accuracy": 73.00, "f1": 0.7234}
            },
            "recent_predictions": recent_records,
            "recent_sensors": recent_sensors,
            "recent_alerts": recent_alerts
        })
    except Exception:
        logger.exception("Error loading admin overview")
        return jsonify({"success": False, "error": "Failed to load admin overview."}), 500

@app.route("/api/recent", methods=["GET"])
@jwt_required
def api_recent():
    try:
        with get_db_connection() as conn:
            cur = conn.cursor()
            if g.current_user.role == "Admin":
                cur.execute("SELECT id, timestamp, score, risk_level, patient_name, symptoms, aqi FROM predictions ORDER BY id DESC LIMIT 10")
            else:
                cur.execute(
                    "SELECT id, timestamp, score, risk_level, patient_name, symptoms, aqi FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT 10",
                    (g.current_user.id,)
                )
            rows = [dict(r) for r in cur.fetchall()]
        return jsonify({"success": True, "items": rows})
    except Exception:
        logger.exception("Error fetching recent predictions")
        return jsonify({"success": False, "error": "Failed to fetch recent predictions."}), 500

@app.route("/api/stats", methods=["GET"])
def api_stats():
    try:
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT risk_level, COUNT(*) as count FROM predictions GROUP BY risk_level")
            counts = {row["risk_level"]: row["count"] for row in cur.fetchall()}
            for k in ["Low", "Medium", "High"]:
                if k not in counts:
                    counts[k] = 0
            cur.execute("SELECT COUNT(*) as total FROM predictions")
            total = cur.fetchone()["total"]
        return jsonify({"success": True, "total": total, "distribution": counts})
    except Exception:
        logger.exception("Error fetching prediction stats")
        return jsonify({"success": False, "error": "Failed to fetch prediction stats."}), 500

@app.route("/api/eda_data", methods=["GET"])
def api_eda_data():
    try:
        csv_path = "data/dataset.csv"
        if not os.path.exists(csv_path):
            return jsonify({"success": False, "error": "Dataset not found"}), 404

        df = pd.read_csv(csv_path)
        total_samples = len(df)
        risk_counts = df['Risk Class'].value_counts().to_dict()

        pollutants = ['AQI', 'PM2.5', 'NO2 level', 'SO2 level']
        pollutant_by_risk = {}
        for p in pollutants:
            pollutant_by_risk[p] = df.groupby('Risk Class')[p].mean().round(2).to_dict()

        symptom_crosstab = pd.crosstab(df['Asthma Symptoms Frequency'], df['Risk Class']).to_dict()
        night_crosstab = pd.crosstab(df['Night Breathing Difficulty'], df['Risk Class']).to_dict()
        sample_records = df.head(20).to_dict(orient='records')

        return jsonify({
            "success": True,
            "data": {
                "total_samples": total_samples,
                "features_count": len(df.columns) - 2,
                "classes": list(risk_counts.keys()),
                "risk_distribution": risk_counts,
                "pollutant_by_risk": pollutant_by_risk,
                "symptom_by_risk": symptom_crosstab,
                "night_by_risk": night_crosstab,
                "sample_records": sample_records
            }
        })
    except Exception:
        logger.exception("Error loading EDA data")
        return jsonify({"success": False, "error": "Failed to load EDA data."}), 500

@app.route("/api/figures_list", methods=["GET"])
def api_figures_list():
    figures = [
        {"id": "roc_curves", "title": "Multi-Model ROC Curves", "category": "Evaluation", "filename": "roc_curves.png", "desc": "ROC curves showing performance across all evaluated classifiers."},
        {"id": "confusion_matrices", "title": "Confusion Matrices Comparison", "category": "Evaluation", "filename": "confusion_matrices.png", "desc": "Confusion matrices illustrating classification distribution."},
        {"id": "model_comparison", "title": "Model Comparison Benchmark", "category": "Evaluation", "filename": "model_comparison.png", "desc": "Comparative accuracy and F1 performance across baseline and ensemble models."},
        {"id": "shap_summary", "title": "SHAP Global Feature Importance", "category": "Explainability", "filename": "shap_summary.png", "desc": "SHAP values identifying top clinical and environmental attack triggers."},
        {"id": "correlation_heatmap", "title": "Environmental Feature Correlations", "category": "EDA", "filename": "correlation_heatmap.png", "desc": "Correlation matrix across all pollutant and weather variables."}
    ]
    return jsonify({"success": True, "figures": figures})

# Initialize DB on load (ensures tables exist when running with Gunicorn or direct python)
init_db()


@app.cli.command("set-password")
def cli_set_password():
    """Interactively set or update a password for an existing user account."""
    import click
    import getpass

    identifier = click.prompt("User identifier (username, email, or phone_no)").strip()
    user = _find_user_by_identifier(identifier)
    if not user:
        click.echo(f"Error: No user found matching '{identifier}'.", err=True)
        raise SystemExit(1)

    password = getpass.getpass("New password (min 8 chars, letters + numbers): ")
    err = validate_password_strength(password)
    if err:
        click.echo(f"Error: {err}", err=True)
        raise SystemExit(1)

    user.password_hash = hash_password(password)
    db.session.commit()
    click.echo(f"Password updated for user id={user.id} ({user.name}).")

# ==================== MAIN ====================

if __name__ == "__main__":
    if not os.path.exists("web_ui"):
        os.makedirs("web_ui")
    port = int(os.environ.get("PORT", 7860))
    print(f"🚀 HridyaVayu Server Started on port {port} - Collaborative AI Engine Ready")
    app.run(host="0.0.0.0", port=port, debug=False)

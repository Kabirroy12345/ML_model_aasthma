"""Comprehensive authentication, authorization, migration, and regression test suite."""

import os
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import jwt

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ORIG_DB_PATH = os.path.join(_PROJECT_DIR, "asthmai.db")
_TMP_DIR = tempfile.mkdtemp(prefix="hridyavayu_test_")
_TEST_DB_PATH = os.path.join(_TMP_DIR, "test_asthmai.db")
shutil.copy2(_ORIG_DB_PATH, _TEST_DB_PATH)

# Configure isolated temp DB and test JWT secret BEFORE importing app
os.environ["DB_PATH"] = _TEST_DB_PATH
os.environ["JWT_SECRET_KEY"] = "test-suite-jwt-secret-key-with-sufficient-length-2026"

import app as app_module
from auth import create_access_token, decode_access_token, get_jwt_secret
from models import Alert, QuizResponse, SensorData, User, db


def tearDownModule():
    with app_module.app.app_context():
        db.session.remove()
        db.engine.dispose()
    shutil.rmtree(_TMP_DIR, ignore_errors=True)


class HridyaVayuAuthTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app_module.app.config["TESTING"] = True
        cls.client = app_module.app.test_client()

    def _register_user(self, suffix: str, email: str | None = None, role_attempt: str | None = None):
        payload = {
            "username": f"patient_{suffix}",
            "email": email or f"patient_{suffix}@example.com",
            "password": "Password123",
            "full_name": f"Patient {suffix}",
            "phone_no": f"+1-555-{suffix[:4].ljust(4, '0')}",
            "age": 31,
            "gender": "Female",
        }
        if role_attempt:
            payload["role"] = role_attempt
        return self.client.post("/api/auth/signup", json=payload)

    def test_01_existing_migrated_records_and_foreign_keys_preserved(self):
        with app_module.app.app_context():
            users = User.query.order_by(User.id.asc()).all()
            self.assertGreaterEqual(len(users), 3)
            u1, u2, u3 = users[0], users[1], users[2]

            self.assertEqual(u1.id, 1)
            self.assertEqual(u1.name, "Alex Rivera")
            self.assertIsNone(u1.password_hash)
            self.assertEqual(u1.role, "User")
            self.assertTrue(u1.is_active)
            self.assertIsNotNone(u1.created_at)

            self.assertEqual(u2.id, 2)
            self.assertEqual(u2.role, "Admin")
            self.assertIsNone(u2.password_hash)

            self.assertEqual(u3.id, 3)
            self.assertEqual(u3.name, "Sarah Connor")
            self.assertIsNone(u3.password_hash)

            # Foreign key data remains linked
            self.assertGreater(Alert.query.filter_by(user_id=1).count(), 0)
            self.assertGreater(QuizResponse.query.filter_by(user_id=1).count(), 0)
            self.assertGreater(SensorData.query.filter_by(user_id=1).count(), 0)

    def test_02_registration_success_and_argon2_hashing(self):
        res = self._register_user("1001", role_attempt="Admin")
        self.assertEqual(res.status_code, 201)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertIn("access_token", data)
        self.assertEqual(data["token_type"], "Bearer")
        self.assertNotIn("password_hash", data["user"])
        # Public signup must never allow Admin privilege escalation
        self.assertEqual(data["user"]["role"], "User")

        with app_module.app.app_context():
            user = db.session.get(User, data["user"]["id"])
            self.assertIsNotNone(user)
            self.assertIsNotNone(user.password_hash)
            self.assertTrue(user.password_hash.startswith("$argon2id$"))
            self.assertNotEqual(user.password_hash, "Password123")

    def test_03_registration_duplicates_and_invalid_inputs(self):
        # Duplicate email
        res_dup_email = self.client.post("/api/auth/signup", json={
            "username": "unique_user_99",
            "email": "patient_1001@example.com",
            "password": "Password123",
            "phone_no": "+1-555-9991",
        })
        self.assertEqual(res_dup_email.status_code, 409)

        # Duplicate username
        res_dup_user = self.client.post("/api/auth/signup", json={
            "username": "patient_1001",
            "email": "other99@example.com",
            "password": "Password123",
            "phone_no": "+1-555-9992",
        })
        self.assertEqual(res_dup_user.status_code, 409)

        # Duplicate phone
        res_dup_phone = self.client.post("/api/auth/signup", json={
            "username": "unique_user_98",
            "email": "other98@example.com",
            "password": "Password123",
            "phone_no": "+1-555-1001",
        })
        self.assertEqual(res_dup_phone.status_code, 409)

        # Weak password
        res_weak = self.client.post("/api/auth/signup", json={
            "username": "weak_user",
            "email": "weak@example.com",
            "password": "123",
            "phone_no": "+1-555-9993",
        })
        self.assertEqual(res_weak.status_code, 400)

        # Invalid email
        res_bad_email = self.client.post("/api/auth/signup", json={
            "username": "bad_email_user",
            "email": "not-an-email",
            "password": "Password123",
            "phone_no": "+1-555-9994",
        })
        self.assertEqual(res_bad_email.status_code, 400)

    def test_04_login_variants_and_failures(self):
        # Login with email
        res_email = self.client.post("/api/auth/login", json={
            "identifier": "patient_1001@example.com",
            "password": "Password123",
        })
        self.assertEqual(res_email.status_code, 200)
        self.assertIn("access_token", res_email.get_json())
        self.assertNotIn("password_hash", res_email.get_json()["user"])

        # Login with username
        res_user = self.client.post("/api/auth/login", json={
            "identifier": "patient_1001",
            "password": "Password123",
        })
        self.assertEqual(res_user.status_code, 200)

        # Login with phone_no
        res_phone = self.client.post("/api/auth/login", json={
            "identifier": "+1-555-1001",
            "password": "Password123",
        })
        self.assertEqual(res_phone.status_code, 200)

        # Wrong password
        res_wrong_pw = self.client.post("/api/auth/login", json={
            "identifier": "patient_1001@example.com",
            "password": "WrongPassword999",
        })
        self.assertEqual(res_wrong_pw.status_code, 401)

        # Nonexistent user
        res_missing = self.client.post("/api/auth/login", json={
            "identifier": "nobody@example.com",
            "password": "Password123",
        })
        self.assertEqual(res_missing.status_code, 401)

        # Legacy user without password_hash must be rejected until password setup
        res_legacy = self.client.post("/api/auth/login", json={
            "identifier": "+1-555-0842",
            "password": "AnyPassword123",
        })
        self.assertEqual(res_legacy.status_code, 403)
        self.assertEqual(res_legacy.get_json().get("code"), "password_setup_required")

    def test_05_legacy_password_setup_and_inactive_user(self):
        # Wrong emergency phone fails verification
        res_fail = self.client.post("/api/auth/setup-password", json={
            "identifier": "+1-555-0842",
            "phone_no": "+1-555-0842",
            "emergency_contact_phone": "+1-555-0000",
            "new_password": "SarahPassword123",
        })
        self.assertEqual(res_fail.status_code, 401)

        # Valid identity verification succeeds
        res_ok = self.client.post("/api/auth/setup-password", json={
            "identifier": "+1-555-0842",
            "phone_no": "+1-555-0842",
            "emergency_contact_phone": "+1-555-0999",
            "new_password": "SarahPassword123",
        })
        self.assertEqual(res_ok.status_code, 200)
        self.assertIn("access_token", res_ok.get_json())

        # Now login succeeds
        res_login = self.client.post("/api/auth/login", json={
            "identifier": "+1-555-0842",
            "password": "SarahPassword123",
        })
        self.assertEqual(res_login.status_code, 200)
        token = res_login.get_json()["access_token"]

        # Deactivate user -> login AND existing token must be rejected
        with app_module.app.app_context():
            u3 = User.query.filter_by(phone_no="+1-555-0842").first()
            u3.is_active = False
            db.session.commit()

        res_inactive_login = self.client.post("/api/auth/login", json={
            "identifier": "+1-555-0842",
            "password": "SarahPassword123",
        })
        self.assertEqual(res_inactive_login.status_code, 403)
        self.assertEqual(res_inactive_login.get_json().get("code"), "account_inactive")

        res_inactive_token = self.client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(res_inactive_token.status_code, 401)

    def test_06_jwt_validation_expiration_idor_and_rbac(self):
        # Create User A and User B
        res_a = self._register_user("2001")
        user_a = res_a.get_json()["user"]
        token_a = res_a.get_json()["access_token"]
        headers_a = {"Authorization": f"Bearer {token_a}"}

        res_b = self._register_user("2002")
        user_b = res_b.get_json()["user"]

        # Protected route without token -> 401
        self.assertEqual(self.client.get(f"/get-user/{user_a['id']}").status_code, 401)
        self.assertEqual(self.client.post("/predict", json={}).status_code, 401)
        self.assertEqual(self.client.get("/api/admin/overview").status_code, 401)

        # Invalid/malformed token -> 401
        self.assertEqual(
            self.client.get("/api/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"}).status_code,
            401,
        )
        self.assertEqual(
            self.client.get("/api/auth/me", headers={"Authorization": f"Basic {token_a}"}).status_code,
            401,
        )

        # Expired token -> 401 token_expired
        with app_module.app.app_context():
            now = datetime.now(timezone.utc)
            expired_token = jwt.encode(
                {
                    "sub": str(user_a["id"]),
                    "role": "User",
                    "iat": int((now - timedelta(hours=2)).timestamp()),
                    "exp": int((now - timedelta(minutes=5)).timestamp()),
                    "type": "access",
                },
                get_jwt_secret(),
                algorithm="HS256",
            )
        res_exp = self.client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired_token}"})
        self.assertEqual(res_exp.status_code, 401)
        self.assertEqual(res_exp.get_json().get("code"), "token_expired")

        # Valid token accesses own data
        res_me = self.client.get("/api/auth/me", headers=headers_a)
        self.assertEqual(res_me.status_code, 200)
        self.assertEqual(res_me.get_json()["user"]["id"], user_a["id"])

        # Cross-user IDOR attempt -> 403
        self.assertEqual(
            self.client.get(f"/get-user/{user_b['id']}", headers=headers_a).status_code,
            403,
        )
        self.assertEqual(
            self.client.get(f"/get-alerts/{user_b['id']}", headers=headers_a).status_code,
            403,
        )
        self.assertEqual(
            self.client.post("/predict", json={"user_id": user_b["id"]}, headers=headers_a).status_code,
            403,
        )

        # Regular User cannot access Admin endpoint -> 403
        self.assertEqual(
            self.client.get("/api/admin/overview", headers=headers_a).status_code,
            403,
        )

        # Admin user CAN access Admin endpoint -> 200
        with app_module.app.app_context():
            admin_user = db.session.get(User, 2)
            admin_token, _ = create_access_token(admin_user)
            decoded = decode_access_token(admin_token)
            self.assertEqual(decoded["role"], "Admin")
        res_admin = self.client.get(
            "/api/admin/overview",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        self.assertEqual(res_admin.status_code, 200)
        self.assertTrue(res_admin.get_json()["success"])

        # Logout endpoint works
        self.assertEqual(self.client.post("/api/auth/logout", headers=headers_a).status_code, 200)

    def test_07_public_and_protected_module_regression(self):
        # Public endpoints remain accessible without JWT
        for pub_path in ["/", "/api/eda_data", "/api/figures_list", "/api/stats", "/api/live?lat=28.6139&lon=77.2090"]:
            res = self.client.get(pub_path)
            self.assertEqual(res.status_code, 200, f"Public endpoint {pub_path} failed")

        res_u = self._register_user("3001")
        user_id = res_u.get_json()["user"]["id"]
        headers = {"Authorization": f"Bearer {res_u.get_json()['access_token']}"}

        # Profile save
        res_prof = self.client.post(
            "/save-profile",
            json={"user_id": user_id, "medical_history": "Updated asthma history"},
            headers=headers,
        )
        self.assertEqual(res_prof.status_code, 200)

        # Sensor upload & fetch
        res_sensor = self.client.post(
            "/upload-sensor-data",
            json={"user_id": user_id, "air_quality": 165, "pm25": 72.5},
            headers=headers,
        )
        self.assertEqual(res_sensor.status_code, 200)
        self.assertEqual(
            self.client.get(f"/get-user-data/{user_id}", headers=headers).get_json()["latest"]["air_quality"],
            165,
        )

        # Quiz submit & fetch
        res_quiz = self.client.post(
            "/submit-quiz",
            json={
                "user_id": user_id,
                "responses": [{"question": "Asthma Symptoms Frequency", "answer": "Daily"}],
            },
            headers=headers,
        )
        self.assertEqual(res_quiz.status_code, 200)
        self.assertEqual(len(self.client.get(f"/get-quiz-responses/{user_id}", headers=headers).get_json()["responses"]), 1)

        # Predict with GINA safety override + alert persistence
        res_pred = self.client.post(
            "/predict",
            json={
                "user_id": user_id,
                "patient_name": "Regression Patient",
                "AQI": 90,
                "PM2.5": 30.0,
                "Asthma Symptoms Frequency": "Daily",
                "Night Breathing Difficulty": "Frequently",
            },
            headers=headers,
        )
        self.assertEqual(res_pred.status_code, 200)
        pred_json = res_pred.get_json()
        self.assertTrue(pred_json["heuristic_override"])
        self.assertEqual(pred_json["risk_level"], "High")
        self.assertGreaterEqual(pred_json["risk_score"], 0.88)

        # Alerts generated
        self.assertGreater(len(self.client.get(f"/get-alerts/{user_id}", headers=headers).get_json()["alerts"]), 0)

        # Inhaler tracking & reset
        self.assertEqual(self.client.post("/api/inhaler/use", json={"user_id": user_id}, headers=headers).get_json()["total_doses"], 1)
        self.assertEqual(self.client.get(f"/api/inhaler/count/{user_id}", headers=headers).get_json()["total_doses"], 1)
        self.assertEqual(self.client.post("/api/inhaler/reset", json={"user_id": user_id}, headers=headers).get_json()["total_doses"], 0)

        # Send stored data to AI
        res_ai = self.client.get(f"/api/send-data-to-ai/{user_id}", headers=headers)
        self.assertEqual(res_ai.status_code, 200)
        self.assertTrue(res_ai.get_json()["success"])

        # SOS alert dispatch
        res_sos = self.client.post("/api/sos/alert", json={"user_id": user_id}, headers=headers)
        self.assertEqual(res_sos.status_code, 200)
        self.assertTrue(res_sos.get_json()["success"])

        # Recent predictions scoped to current user
        res_recent = self.client.get("/api/recent", headers=headers)
        self.assertEqual(res_recent.status_code, 200)
        items = res_recent.get_json()["items"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["patient_name"], "Regression Patient")


if __name__ == "__main__":
    unittest.main(verbosity=2)

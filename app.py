"""MarketMind AI Flask app: 15m calibrated ML dashboard + separate daily LSTM module."""
import os
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv

# Load local environment variables before reading application settings.
load_dotenv(Path(__file__).resolve().parent / '.env')
from functools import wraps

from flask import Flask, render_template, redirect, url_for, flash, request, jsonify, abort
from flask_login import (
    LoginManager, UserMixin, login_user, logout_user, login_required,
    current_user,
)
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFProtect, CSRFError
from werkzeug.security import generate_password_hash, check_password_hash

from intraday_config import MARKET_SYMBOLS
from live_signal import analyze_market

app = Flask(__name__)
if os.getenv("APP_ENV", os.getenv("FLASK_ENV", "")).lower() == "production" and not os.getenv("SECRET_KEY"):
    raise RuntimeError("SECRET_KEY must be configured in production.")
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev-only-change-me")
instance_dir = Path(__file__).resolve().parent / "instance"
instance_dir.mkdir(parents=True, exist_ok=True)
default_db_path = instance_dir / "stock_platform.db"
db_url = os.getenv("DATABASE_URL", f"sqlite:///{default_db_path.as_posix()}")
if db_url.startswith("postgres://"):
    db_url = db_url.replace("postgres://", "postgresql+psycopg://", 1)
elif db_url.startswith("postgresql://"):
    db_url = db_url.replace("postgresql://", "postgresql+psycopg://", 1)
app.config["SQLALCHEMY_DATABASE_URI"] = db_url
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.getenv("COOKIE_SECURE", "0") == "1"
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

if app.config["SECRET_KEY"] == "dev-only-change-me":
    app.logger.warning("Using development SECRET_KEY. Set a strong SECRET_KEY in production.")

db = SQLAlchemy(app)
csrf = CSRFProtect(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message_category = "info"

SYMBOLS = MARKET_SYMBOLS


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(80), nullable=False)
    email = db.Column(db.String(160), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), default="user", nullable=False)
    is_active = db.Column(db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    predictions = db.relationship("Prediction", backref="user", lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    symbol = db.Column(db.String(30), nullable=False)
    label = db.Column(db.String(30), nullable=False)
    price = db.Column(db.Float)
    rsi = db.Column(db.Float)
    ema20 = db.Column(db.Float)
    ema50 = db.Column(db.Float)
    macd = db.Column(db.Float)
    source = db.Column(db.String(40), default="technical_baseline")
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


@login_manager.unauthorized_handler
def unauthorized():
    return redirect(url_for("login", next=request.path))


def admin_required(fn):
    @wraps(fn)
    @login_required
    def wrapped(*args, **kwargs):
        if current_user.role != "admin":
            abort(403)
        return fn(*args, **kwargs)
    return wrapped


@app.errorhandler(CSRFError)
def handle_csrf_error(error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Your session token expired. Refresh the page and try again."}), 400
    return render_template("home.html"), 400


@app.route("/")
def home():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    return render_template("home.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not name or len(name) > 80 or "@" not in email or len(password) < 10:
            flash("Enter valid details. Password must contain at least 10 characters.", "error")
        elif User.query.filter_by(email=email).first():
            flash("An account with this email already exists.", "error")
        else:
            user = User(name=name, email=email)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            login_user(user)
            return redirect(url_for("dashboard"))
    return render_template("auth.html", mode="register")


def _handle_login(admin_only=False):
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first()
        if user and user.is_active and user.check_password(password):
            if admin_only and user.role != "admin":
                flash("This sign-in page is for administrators only.", "error")
            else:
                login_user(user)
                return redirect(url_for("admin_dashboard" if user.role == "admin" else "dashboard"))
        else:
            flash("Invalid credentials or account disabled.", "error")
    return render_template("auth.html", mode="login")


@app.route("/login", methods=["GET", "POST"])
def login():
    return _handle_login(admin_only=False)


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if current_user.is_authenticated:
        if current_user.role == "admin":
            return redirect(url_for("admin_dashboard"))
        logout_user()
    return _handle_login(admin_only=True)


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    return redirect(url_for("home"))


@app.route("/dashboard")
@login_required
def dashboard():
    recent = (Prediction.query.filter_by(user_id=current_user.id)
              .order_by(Prediction.created_at.desc()).limit(8).all())
    return render_template("dashboard.html", symbols=SYMBOLS, recent=recent)


@app.route("/api/analyze/<path:market_name>", methods=["POST"])
@login_required
def analyze(market_name):
    try:
        result = analyze_market(market_name)
        row = Prediction(
            user_id=current_user.id,
            symbol=market_name,
            label=result["signal"],
            price=result["price"],
            rsi=result["rsi"],
            ema20=result["ema20"],
            ema50=result["ema50"],
            macd=result["macd_histogram"],
            source="15m_calibrated_ml",
        )
        db.session.add(row)
        db.session.commit()
        return jsonify(result)
    except (ValueError, RuntimeError) as exc:
        db.session.rollback()
        return jsonify({"error": str(exc)}), 400
    except Exception:
        db.session.rollback()
        app.logger.exception("15m market analysis failed")
        return jsonify({"error": "Analysis service is temporarily unavailable. Check server logs."}), 503


@app.route("/admin")
@admin_required
def admin_dashboard():
    stats = {
        "users": User.query.count(),
        "active": User.query.filter_by(is_active=True).count(),
        "predictions": Prediction.query.count(),
        "admins": User.query.filter_by(role="admin").count(),
    }
    users = User.query.order_by(User.created_at.desc()).limit(20).all()
    predictions = Prediction.query.order_by(Prediction.created_at.desc()).limit(20).all()
    return render_template("admin.html", stats=stats, users=users, predictions=predictions)


@app.route("/admin/users/<int:user_id>/toggle", methods=["POST"])
@admin_required
def toggle_user(user_id):
    user = db.get_or_404(User, user_id)
    if user.id == current_user.id:
        flash("You cannot disable your own account.", "error")
    elif user.role == "admin":
        flash("Admin accounts cannot be disabled here.", "error")
    else:
        user.is_active = not user.is_active
        db.session.commit()
        flash("User status updated.", "success")
    return redirect(url_for("admin_dashboard"))


@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": "marketmind-ai-15m"})


def ensure_admin_from_environment():
    """Create the initial admin once, using Render/local environment variables.

    Existing accounts are never silently promoted or have their password changed.
    To rotate an existing admin password, use the dedicated admin reset procedure.
    """
    name = (os.getenv("ADMIN_NAME") or "").strip()
    email = (os.getenv("ADMIN_EMAIL") or "").strip().lower()
    password = os.getenv("ADMIN_PASSWORD") or ""

    if not (name and email and password):
        app.logger.info("Admin bootstrap skipped: ADMIN_NAME/EMAIL/PASSWORD not all set.")
        return False
    if "@" not in email or len(password) < 14:
        app.logger.error("Admin bootstrap skipped: invalid ADMIN_EMAIL or ADMIN_PASSWORD shorter than 14 characters.")
        return False

    existing = User.query.filter_by(email=email).first()
    if existing:
        app.logger.info("Admin bootstrap skipped: configured email already exists (role=%s).", existing.role)
        return False

    user = User(name=name[:80], email=email, role="admin", is_active=True)
    user.set_password(password)
    db.session.add(user)
    try:
        db.session.commit()
        app.logger.info("Initial admin account created from environment configuration.")
        return True
    except Exception:
        db.session.rollback()
        # A concurrent worker may have created the same account first.
        if User.query.filter_by(email=email).first():
            app.logger.info("Admin bootstrap skipped: account was created by another worker.")
            return False
        raise


@app.cli.command("create-admin")
def create_admin():
    """Create the first administrator using ADMIN_NAME, ADMIN_EMAIL and ADMIN_PASSWORD env vars."""
    created = ensure_admin_from_environment()
    if created:
        print("Admin account created.")
        return
    email = (os.getenv("ADMIN_EMAIL") or "").strip().lower()
    if email and User.query.filter_by(email=email).first():
        print("An account with ADMIN_EMAIL already exists; no changes were made.")
        return
    raise SystemExit("Set valid ADMIN_NAME, ADMIN_EMAIL and ADMIN_PASSWORD (minimum 14 characters).")


with app.app_context():
    db.create_all()
    # Render does not run Flask CLI commands during deploy. Bootstrap the first
    # admin at startup so a fresh production database can be accessed.
    ensure_admin_from_environment()


# WSGI servers may look for either `app` or `application`.
application = app


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)),
            debug=os.getenv("FLASK_DEBUG") == "1")

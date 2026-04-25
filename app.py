import logging
import os
import tempfile
import uuid
from datetime import timedelta
from functools import wraps
from logging.handlers import RotatingFileHandler
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from flask_mail import Mail, Message
from flask_wtf import FlaskForm
from flask_wtf.csrf import CSRFProtect, generate_csrf
from models import User, bcrypt, db
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.utils import secure_filename
from wtforms import FileField, FloatField, SelectField, StringField
from wtforms.validators import DataRequired, Email, NumberRange, Optional

BASE_DIR = Path(__file__).resolve().parent


def env_bool(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "t", "yes", "y", "on"}


def env_int(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def make_dir(path_value):
    path = Path(path_value)
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_port=1)

upload_folder = make_dir(os.getenv("UPLOAD_FOLDER", BASE_DIR / "uploads"))
max_upload_mb = env_int("MAX_CONTENT_LENGTH_MB", 5)
log_file = Path(os.getenv("LOG_FILE", BASE_DIR / "train_access.log"))

default_db_path = (BASE_DIR / "ml_dashboard.db").as_posix()
app.config.update(
    SECRET_KEY=os.getenv("SECRET_KEY", "change-this-in-production"),
    SQLALCHEMY_DATABASE_URI=os.getenv("DATABASE_URL", f"sqlite:///{default_db_path}"),
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    UPLOAD_FOLDER=upload_folder,
    MAX_CONTENT_LENGTH=max_upload_mb * 1024 * 1024,
    MAIL_SERVER=os.getenv("MAIL_SERVER", ""),
    MAIL_PORT=env_int("MAIL_PORT", 587),
    MAIL_USE_TLS=env_bool("MAIL_USE_TLS", True),
    MAIL_USE_SSL=env_bool("MAIL_USE_SSL", False),
    MAIL_USERNAME=os.getenv("MAIL_USERNAME", ""),
    MAIL_PASSWORD=os.getenv("MAIL_PASSWORD", ""),
    MAIL_DEFAULT_SENDER=os.getenv("MAIL_DEFAULT_SENDER") or os.getenv("MAIL_USERNAME", ""),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SECURE=env_bool("SESSION_COOKIE_SECURE", False),
    SESSION_COOKIE_SAMESITE=os.getenv("SESSION_COOKIE_SAMESITE", "Lax"),
    PERMANENT_SESSION_LIFETIME=timedelta(minutes=env_int("SESSION_TTL_MINUTES", 120)),
)

mail = Mail(app)
db.init_app(app)
bcrypt.init_app(app)
csrf = CSRFProtect(app)


def configure_logging():
    app.logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    app.logger.handlers.clear()
    app.logger.addHandler(stream_handler)
    app.logger.addHandler(file_handler)


configure_logging()


if app.config["SECRET_KEY"] == "change-this-in-production":
    app.logger.warning("SECRET_KEY is using the default value. Set SECRET_KEY in production.")


@app.after_request
def apply_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response


@app.context_processor
def inject_csrf_token():
    return {"csrf_token": generate_csrf}


def allowed_csv(filename):
    return Path(filename).suffix.lower() == ".csv"


def login_required(func):
    @wraps(func)
    def decorated_function(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login"))
        return func(*args, **kwargs)

    return decorated_function


class TrainForm(FlaskForm):
    dataset = FileField("Dataset", validators=[DataRequired()])
    model_type = SelectField(
        "Model Type",
        choices=[
            ("LinearRegression", "Linear Regression"),
            ("LogisticRegression", "Logistic Regression"),
            ("DecisionTreeClassifier", "Decision Tree Classifier"),
            ("DecisionTreeRegressor", "Decision Tree Regressor"),
        ],
        validators=[DataRequired()],
    )
    test_size = FloatField(
        "Test Size",
        default=0.2,
        validators=[NumberRange(min=0.1, max=0.5, message="Test size must be between 0.1 and 0.5")],
    )
    email = StringField("Email", validators=[Optional(), Email()])
    test_data = FileField("Test Data")


def init_database():
    with app.app_context():
        db.create_all()
        admin_username = os.getenv("ADMIN_USERNAME", "admin")
        admin_password = os.getenv("ADMIN_PASSWORD")
        admin_email = os.getenv("ADMIN_EMAIL", "")
        if admin_password and not User.query.filter_by(username=admin_username).first():
            user = User(username=admin_username, email=admin_email or None)
            user.set_password(admin_password)
            db.session.add(user)
            db.session.commit()
            app.logger.info("Created bootstrap admin user '%s'.", admin_username)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "ml-model-training-dashboard"}), 200


@app.route("/register", methods=["GET", "POST"])
def register():
    if not env_bool("ALLOW_SELF_REGISTRATION", True):
        abort(403)

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""

        if len(username) < 3:
            flash("Username must be at least 3 characters.")
            return redirect(url_for("register"))

        if len(password) < 8:
            flash("Password must be at least 8 characters.")
            return redirect(url_for("register"))

        existing_user = User.query.filter_by(username=username).first()
        if existing_user:
            flash("Username already exists.")
            return redirect(url_for("register"))

        if email and User.query.filter_by(email=email).first():
            flash("Email already exists.")
            return redirect(url_for("register"))

        user = User(username=username, email=email or None)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        flash("Registration successful. Please login.")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            session.clear()
            session.permanent = True
            session["user_id"] = user.id
            session["username"] = user.username
            return redirect(url_for("index"))

        flash("Invalid username or password.")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out.")
    return redirect(url_for("login"))


@app.route("/admin")
@login_required
def admin():
    logs = []
    if log_file.exists():
        with log_file.open("r", encoding="utf-8", errors="ignore") as handle:
            logs = handle.readlines()[-100:][::-1]
    return render_template("admin.html", logs=logs)


@app.route("/clear_logs", methods=["POST"])
@login_required
def clear_logs():
    log_file.write_text("", encoding="utf-8")
    flash("Logs cleared.")
    return redirect(url_for("admin"))


@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    form = TrainForm()
    result = None
    preview = None
    plot_url = None
    metrics = None
    prediction = None

    if form.validate_on_submit():
        dataset = request.files.get("dataset")
        model_type = form.model_type.data
        test_size = form.test_size.data or 0.2
        email = (form.email.data or "").strip()
        test_data = request.files.get("test_data")

        if not dataset or not dataset.filename:
            flash("Dataset upload is required.")
            return render_template(
                "index.html",
                form=form,
                result=result,
                preview=preview,
                plot_url=plot_url,
                metrics=metrics,
                prediction=prediction,
            )

        if not allowed_csv(dataset.filename):
            flash("Only CSV datasets are allowed.")
            return render_template(
                "index.html",
                form=form,
                result=result,
                preview=preview,
                plot_url=plot_url,
                metrics=metrics,
                prediction=prediction,
            )

        dataset_filename = f"{uuid.uuid4()}_{secure_filename(dataset.filename)}"
        dataset_path = os.path.join(app.config["UPLOAD_FOLDER"], dataset_filename)
        dataset.save(dataset_path)

        try:
            df = pd.read_csv(dataset_path)
            preview = df.head().to_html(classes="data", header=True)
            if df.shape[1] < 2:
                result = "Dataset must have at least 2 columns."
            else:
                x_value = df.iloc[:, :-1]
                y_value = df.iloc[:, -1]
                x_train, x_test, y_train, y_test = train_test_split(
                    x_value,
                    y_value,
                    test_size=test_size,
                    random_state=42,
                )

                if model_type == "LinearRegression":
                    model = LinearRegression()
                    model.fit(x_train, y_train)
                    y_pred = model.predict(x_test)
                    score = r2_score(y_test, y_pred)
                    result = f"Linear Regression R² score: {score:.2f}"
                    metrics = f"R²: {score:.2f}"

                    plt.figure(figsize=(6, 4))
                    plt.scatter(y_test, y_pred, alpha=0.7)
                    plt.xlabel("Actual")
                    plt.ylabel("Predicted")
                    plt.title("Actual vs Predicted")

                elif model_type == "LogisticRegression":
                    model = LogisticRegression(max_iter=1000)
                    model.fit(x_train, y_train)
                    y_pred = model.predict(x_test)
                    acc = accuracy_score(y_test, y_pred)
                    cm = confusion_matrix(y_test, y_pred)
                    cr = classification_report(y_test, y_pred)
                    result = f"Logistic Regression Accuracy: {acc:.2f}"
                    metrics = (
                        f"Accuracy: {acc:.2f}\n\nConfusion Matrix:\n{cm}\n\n"
                        f"Classification Report:\n{cr}"
                    )

                    plt.figure(figsize=(6, 4))
                    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
                    plt.xlabel("Predicted")
                    plt.ylabel("Actual")
                    plt.title("Confusion Matrix")

                elif model_type == "DecisionTreeClassifier":
                    model = DecisionTreeClassifier()
                    model.fit(x_train, y_train)
                    y_pred = model.predict(x_test)
                    acc = accuracy_score(y_test, y_pred)
                    cm = confusion_matrix(y_test, y_pred)
                    cr = classification_report(y_test, y_pred)
                    result = f"Decision Tree Classifier Accuracy: {acc:.2f}"
                    metrics = (
                        f"Accuracy: {acc:.2f}\n\nConfusion Matrix:\n{cm}\n\n"
                        f"Classification Report:\n{cr}"
                    )

                    plt.figure(figsize=(6, 4))
                    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens")
                    plt.xlabel("Predicted")
                    plt.ylabel("Actual")
                    plt.title("Confusion Matrix")

                elif model_type == "DecisionTreeRegressor":
                    model = DecisionTreeRegressor()
                    model.fit(x_train, y_train)
                    y_pred = model.predict(x_test)
                    score = r2_score(y_test, y_pred)
                    result = f"Decision Tree Regressor R² score: {score:.2f}"
                    metrics = f"R²: {score:.2f}"

                    plt.figure(figsize=(6, 4))
                    plt.scatter(y_test, y_pred, alpha=0.7, color="orange")
                    plt.xlabel("Actual")
                    plt.ylabel("Predicted")
                    plt.title("Actual vs Predicted")

                else:
                    flash("Invalid model type selected.")
                    return redirect(url_for("index"))

                plot_path = os.path.join(tempfile.gettempdir(), f"plot_{uuid.uuid4()}.png")
                plt.savefig(plot_path)
                plt.close()
                plot_url = f"/plot/{os.path.basename(plot_path)}"

                model_id = str(uuid.uuid4())
                model_path = os.path.join(tempfile.gettempdir(), f"model_{model_id}.pkl")
                joblib.dump(model, model_path)

                report_path = os.path.join(tempfile.gettempdir(), f"metrics_{model_id}.txt")
                with open(report_path, "w", encoding="utf-8") as report_file:
                    report_file.write(metrics)

                session["model_path"] = model_path
                session["report_path"] = report_path

                history_items = session.get("history", [])
                history_items.insert(
                    0,
                    {
                        "model_path": model_path,
                        "report_path": report_path,
                        "result": result,
                        "metrics": metrics,
                    },
                )
                session["history"] = history_items[:20]
                session.modified = True

                if email:
                    if app.config["MAIL_SERVER"] and app.config["MAIL_DEFAULT_SENDER"]:
                        try:
                            msg = Message(
                                "Your ML Model Training Report",
                                recipients=[email],
                                sender=app.config["MAIL_DEFAULT_SENDER"],
                            )
                            msg.body = metrics
                            with open(report_path, "rb") as report_file:
                                msg.attach("metrics_report.txt", "text/plain", report_file.read())
                            if plot_path and os.path.exists(plot_path):
                                with open(plot_path, "rb") as image_file:
                                    msg.attach("result_plot.png", "image/png", image_file.read())
                            mail.send(msg)
                            flash("Report sent to your email.")
                        except Exception:
                            app.logger.exception("Email send failed")
                            flash("Could not send email. Please verify SMTP settings.")
                    else:
                        flash("Email is not configured on this server.")

                if test_data and test_data.filename:
                    if not allowed_csv(test_data.filename):
                        prediction = "Test data must be a CSV file."
                    else:
                        test_filename = f"{uuid.uuid4()}_{secure_filename(test_data.filename)}"
                        test_path = os.path.join(app.config["UPLOAD_FOLDER"], test_filename)
                        test_data.save(test_path)
                        try:
                            test_df = pd.read_csv(test_path)
                            pred = model.predict(test_df)
                            prediction = f"Predictions for uploaded test data:\n{pred}"
                        except Exception as error:
                            prediction = f"Error predicting on test data: {error}"
                        finally:
                            if os.path.exists(test_path):
                                os.remove(test_path)

                app.logger.info(
                    "Model trained user=%s model=%s result=%s email=%s",
                    session.get("username", "unknown"),
                    model_type,
                    result,
                    email or "N/A",
                )
        except Exception as error:
            app.logger.exception("Training workflow failed")
            result = f"Error: {error}"
        finally:
            if os.path.exists(dataset_path):
                os.remove(dataset_path)

    elif request.method == "POST":
        flash("Invalid input. Please verify file type and values.")

    return render_template(
        "index.html",
        form=form,
        result=result,
        preview=preview,
        plot_url=plot_url,
        metrics=metrics,
        prediction=prediction,
    )


@app.route("/plot/<filename>")
@login_required
def plot(filename):
    if filename != os.path.basename(filename):
        abort(400)

    plot_path = os.path.join(tempfile.gettempdir(), filename)
    if os.path.exists(plot_path):
        return send_file(plot_path, mimetype="image/png")

    flash("Plot not found.")
    return redirect(url_for("index"))


def resolve_download_path(current_key, history_key):
    requested = request.args.get("path")
    if requested:
        allowed_paths = {
            entry.get(history_key)
            for entry in session.get("history", [])
            if entry.get(history_key)
        }
        if requested in allowed_paths and os.path.exists(requested):
            return requested
        return None

    existing = session.get(current_key)
    if existing and os.path.exists(existing):
        return existing
    return None


@app.route("/download_model")
@login_required
def download_model():
    model_path = resolve_download_path("model_path", "model_path")
    if model_path:
        return send_file(model_path, as_attachment=True, download_name="trained_model.pkl")

    flash("No model available.")
    return redirect(url_for("index"))


@app.route("/download_report")
@login_required
def download_report():
    report_path = resolve_download_path("report_path", "report_path")
    if report_path:
        return send_file(report_path, as_attachment=True, download_name="metrics_report.txt")

    flash("No report available.")
    return redirect(url_for("index"))


@app.route("/history")
@login_required
def history():
    return render_template("history.html", history=session.get("history", []))


@app.route("/add_history", methods=["POST"])
@login_required
def add_history():
    entry = {
        "model_path": session.get("model_path"),
        "report_path": session.get("report_path"),
        "result": request.form.get("result"),
        "metrics": request.form.get("metrics"),
    }
    history_items = session.get("history", [])
    history_items.insert(0, entry)
    session["history"] = history_items[:20]
    session.modified = True
    return ("", 204)


@app.route("/reset_session", methods=["POST"])
@login_required
def reset_session():
    for key in ["model_path", "report_path", "history"]:
        session.pop(key, None)
    flash("Session training data reset.")
    return redirect(url_for("index"))


@app.route("/api/train", methods=["POST"])
def api_train():
    dataset = request.files.get("dataset")
    model_type = request.form.get("model_type")
    test_data = request.files.get("test_data")

    try:
        test_size = float(request.form.get("test_size", 0.2))
    except ValueError:
        return jsonify({"error": "test_size must be a valid float."}), 400

    if test_size < 0.1 or test_size > 0.5:
        return jsonify({"error": "test_size must be between 0.1 and 0.5."}), 400

    if not dataset or not dataset.filename or not model_type:
        return jsonify({"error": "dataset and model_type are required."}), 400

    if not allowed_csv(dataset.filename):
        return jsonify({"error": "dataset must be a CSV file."}), 400

    dataset_filename = f"{uuid.uuid4()}_{secure_filename(dataset.filename)}"
    dataset_path = os.path.join(app.config["UPLOAD_FOLDER"], dataset_filename)
    dataset.save(dataset_path)

    try:
        df = pd.read_csv(dataset_path)
        if df.shape[1] < 2:
            return jsonify({"error": "Dataset must have at least 2 columns."}), 400

        x_value = df.iloc[:, :-1]
        y_value = df.iloc[:, -1]
        x_train, x_test, y_train, y_test = train_test_split(
            x_value,
            y_value,
            test_size=test_size,
            random_state=42,
        )

        result = {}
        if model_type == "LinearRegression":
            model = LinearRegression()
            model.fit(x_train, y_train)
            y_pred = model.predict(x_test)
            result["metrics"] = {"r2": r2_score(y_test, y_pred)}
        elif model_type == "LogisticRegression":
            model = LogisticRegression(max_iter=1000)
            model.fit(x_train, y_train)
            y_pred = model.predict(x_test)
            result["metrics"] = {
                "accuracy": accuracy_score(y_test, y_pred),
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
                "classification_report": classification_report(y_test, y_pred, output_dict=True),
            }
        elif model_type == "DecisionTreeClassifier":
            model = DecisionTreeClassifier()
            model.fit(x_train, y_train)
            y_pred = model.predict(x_test)
            result["metrics"] = {
                "accuracy": accuracy_score(y_test, y_pred),
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
                "classification_report": classification_report(y_test, y_pred, output_dict=True),
            }
        elif model_type == "DecisionTreeRegressor":
            model = DecisionTreeRegressor()
            model.fit(x_train, y_train)
            y_pred = model.predict(x_test)
            result["metrics"] = {"r2": r2_score(y_test, y_pred)}
        else:
            return jsonify({"error": "Invalid model_type."}), 400

        if test_data and test_data.filename:
            if not allowed_csv(test_data.filename):
                return jsonify({"error": "test_data must be a CSV file."}), 400

            test_filename = f"{uuid.uuid4()}_{secure_filename(test_data.filename)}"
            test_path = os.path.join(app.config["UPLOAD_FOLDER"], test_filename)
            test_data.save(test_path)
            try:
                test_df = pd.read_csv(test_path)
                pred = model.predict(test_df)
                result["predictions"] = pred.tolist()
            except Exception as error:
                result["predictions"] = f"Error: {error}"
            finally:
                if os.path.exists(test_path):
                    os.remove(test_path)

        return jsonify(result)
    except Exception as error:
        app.logger.exception("API training failed")
        return jsonify({"error": str(error)}), 500
    finally:
        if os.path.exists(dataset_path):
            os.remove(dataset_path)


@app.errorhandler(413)
def file_too_large(_error):
    flash(f"File too large. Max size is {max_upload_mb} MB.")
    return redirect(url_for("index"))


@app.errorhandler(403)
def forbidden(_error):
    return "Forbidden", 403


init_database()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=env_int("PORT", 5000), debug=env_bool("FLASK_DEBUG", False))

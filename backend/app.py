
from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.security import generate_password_hash, check_password_hash
from database import get_connection
from ml_service import predict
import traceback
import json

from datetime import date, timedelta

app = Flask(
    __name__,
    template_folder="../frontend/templates",
    static_folder="../frontend/static"
)

app.secret_key = "healthai_secret_key_change_later"


# HOME
@app.route("/")
def home():
    return render_template("home.html")


# REGISTER
@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form["username"].strip()
        email = request.form["email"].strip().lower()
        password = request.form["password"]

        hashed_password = generate_password_hash(password)

        connection = None
        cursor = None

        try:
            connection = get_connection()
            cursor = connection.cursor()

            cursor.execute("""
                INSERT INTO users (username, email, password, role)
                VALUES (%s, %s, %s, 'user')
            """, (username, email, hashed_password))

            connection.commit()

            flash("Account created successfully! You can now login.", "success")
            return redirect(url_for("login"))

        except Exception as e:
            if connection:
                connection.rollback()

            print("Registration error:", e)

            flash(
                "Registration failed. This email may already exist.",
                "error"
            )

        finally:
            if cursor:
                cursor.close()
            if connection:
                connection.close()

    return render_template("register.html")


# LOGIN
@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form["email"].strip().lower()
        password = request.form["password"]

        connection = None
        cursor = None

        try:
            connection = get_connection()
            cursor = connection.cursor(dictionary=True)

            cursor.execute(
                "SELECT * FROM users WHERE email = %s",
                (email,)
            )

            user = cursor.fetchone()

            if user and check_password_hash(user["password"], password):

                session["user_id"] = user["id"]
                session["username"] = user["username"]
                session["role"] = user["role"]

                flash("Login successful!", "success")

                if user["role"] == "admin":
                    return redirect(url_for("admin_dashboard"))

                return redirect(url_for("user_dashboard"))

            flash("Invalid email or password.", "error")

        except Exception as e:
            print("Login error:", e)
            flash("An error occurred. Please try again.", "error")

        finally:
            if cursor:
                cursor.close()
            if connection:
                connection.close()

    return render_template("login.html")


# USER DASHBOARD
@app.route("/user_dashboard")
def user_dashboard():

    if "user_id" not in session or session.get("role") != "user":
        return redirect(url_for("login"))

    return render_template("user_dashboard.html")


# USER PROFILE
@app.route("/user/profile", methods=["GET", "POST"])
def user_profile():

    if "user_id" not in session or session.get("role") != "user":
        return redirect(url_for("login"))

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute(
            "SELECT id, username, email, password FROM users WHERE id = %s",
            (session["user_id"],)
        )

        user = cursor.fetchone()

        if not user:
            session.clear()
            return redirect(url_for("login"))

        if request.method == "POST":

            username = request.form.get("username", "").strip()
            email = request.form.get("email", "").strip().lower()

            current_password = request.form.get("current_password", "")
            new_password = request.form.get("new_password", "")
            confirm_password = request.form.get("confirm_password", "")

            if not username or not email:
                flash("Username and email are required.", "error")

            else:
                cursor.execute("""
                    SELECT id FROM users
                    WHERE email = %s AND id != %s
                """, (email, session["user_id"]))

                existing_email = cursor.fetchone()

                if existing_email:
                    flash(
                        "This email is already used by another account.",
                        "error"
                    )

                elif new_password and not check_password_hash(
                    user["password"], current_password
                ):
                    flash("Your current password is incorrect.", "error")

                elif new_password and new_password != confirm_password:
                    flash("The new passwords do not match.", "error")

                elif new_password and len(new_password) < 8:
                    flash(
                        "Your new password must contain at least 8 characters.",
                        "error"
                    )

                else:
                    if new_password:
                        hashed_password = generate_password_hash(new_password)

                        cursor.execute("""
                            UPDATE users
                            SET username = %s, email = %s, password = %s
                            WHERE id = %s
                        """, (
                            username,
                            email,
                            hashed_password,
                            session["user_id"]
                        ))

                    else:
                        cursor.execute("""
                            UPDATE users
                            SET username = %s, email = %s
                            WHERE id = %s
                        """, (
                            username,
                            email,
                            session["user_id"]
                        ))

                    connection.commit()

                    session["username"] = username

                    flash(
                        "Your profile has been updated successfully!",
                        "success"
                    )

                    return redirect(url_for("user_profile"))

        cursor.execute(
            "SELECT id, username, email FROM users WHERE id = %s",
            (session["user_id"],)
        )

        user = cursor.fetchone()

        return render_template("user_profile.html", user=user)

    except Exception as e:
        if connection:
            connection.rollback()

        print("Profile error:", e)
        traceback.print_exc()

        flash(
            "An error occurred while updating your profile.",
            "error"
        )

        return redirect(url_for("user_profile"))

    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()




# USER HISTORY
@app.route("/user/history")
def user_history():

    if "user_id" not in session or session.get("role") != "user":
        return redirect(url_for("login"))

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute("""
            SELECT id, disease, result, created_at
            FROM predictions
            WHERE user_id = %s
            ORDER BY created_at DESC
        """, (session["user_id"],))

        predictions = cursor.fetchall()

        for prediction in predictions:

            result = prediction["result"] or ""
            details = {}

            # LIVER DISEASE
            if prediction["disease"] == "Liver Disease":

                for item in result.split(" | "):

                    if ":" not in item:
                        continue

                    key, value = item.split(":", 1)
                    key = key.strip()
                    value = value.strip()

                    if key == "Binary Classification":
                        details["binary"] = value

                    elif key == "Disease probability":
                        details["probability"] = value

                    elif key == "Multiclass Classification":
                        details["level"] = value

                    elif key == "Class probabilities":
                        details["class_probabilities"] = value

                    elif key == "Segmentation Group":
                        details["group"] = value

                prediction["summary"] = details
                prediction["short_result"] = details.get(
                    "binary", "Result unavailable"
                )

            # HEART DISEASE
            elif prediction["disease"] == "Heart Disease":

                for item in result.split(" | "):

                    if ":" not in item:
                        continue

                    key, value = item.split(":", 1)
                    key = key.strip()
                    value = value.strip()

                    if key == "Binary Classification":
                        details["binary"] = value

                    elif key == "Disease probability":
                        details["probability"] = value

                    elif key == "Multiclass Classification":
                        details["level"] = value

                    elif key == "Class probabilities":
                        details["class_probabilities"] = value

                    elif key == "Segmentation Group":
                        details["group"] = value

                prediction["summary"] = details
                prediction["short_result"] = details.get(
                    "binary", "Result unavailable"
                )

            # KIDNEY DISEASE
            elif prediction["disease"] == "Kidney Disease":

                try:
                    kidney_data = json.loads(result)

                    details["binary"] = kidney_data.get(
                        "Binary Classification", "Result unavailable"
                    )

                    details["probability"] = kidney_data.get(
                        "Disease Probability", "--"
                    )

                    details["level"] = kidney_data.get(
                        "Multiclass Classification", "--"
                    )

                    details["class_probabilities"] = kidney_data.get(
                        "Class Probabilities", {}
                    )

                    details["group"] = kidney_data.get(
                        "Segmentation Group", "--"
                    )

                except (json.JSONDecodeError, TypeError):
                    details["binary"] = "Result unavailable"

                prediction["summary"] = details
                prediction["short_result"] = details.get(
                    "binary", "Result unavailable"
                )

            # OTHER DISEASES
            else:

                prediction["summary"] = {"result": result}
                prediction["short_result"] = result

        total_predictions = len(predictions)

        total_diseases = len(set(
            p["disease"] for p in predictions
        ))

        return render_template(
            "user_history.html",
            predictions=predictions,
            total_predictions=total_predictions,
            total_diseases=total_diseases
        )

    except Exception as e:

        print("\n========== USER HISTORY ERROR ==========")
        print("ERROR:", repr(e))
        traceback.print_exc()
        print("========================================\n")

        flash("Unable to load your prediction history.", "error")
        return redirect(url_for("user_dashboard"))

    finally:
        if cursor:
            cursor.close()

        if connection:
            connection.close()



# USER PREDICTIONS
@app.route("/user/predictions")
def user_predictions():

    if "user_id" not in session or session.get("role") != "user":
        return redirect(url_for("login"))

    diseases = [
        {
            "name": "Diabetes",
            "description": "Evaluate your risk of diabetes using health indicators.",
            "icon": "fa-droplet",
            "color": "diabetes"
        },
        {
            "name": "Heart Disease",
            "description": "Evaluate your heart health using medical indicators.",
            "icon": "fa-heart-pulse",
            "color": "heart"
        },
        {
            "name": "Breast Cancer",
            "description": "Analyze medical features related to breast cancer.",
            "icon": "fa-ribbon",
            "color": "cancer"
        },
        {
            "name": "Kidney Disease",
            "description": "Evaluate indicators related to kidney health.",
            "icon": "fa-notes-medical",
            "color": "kidney"
        },
        {
            "name": "Liver Disease",
            "description": "Evaluate liver health indicators.",
            "icon": "fa-flask",
            "color": "liver"
        }
    ]

    return render_template(
        "user_predictions.html",
        diseases=diseases
    )


# LIVER DISEASE PREDICTION


# LIVER DISEASE PREDICTION

@app.route("/user/predictions/liver", methods=["GET", "POST"])
def liver_prediction():

    if "user_id" not in session or session.get("role") != "user":
        return redirect(url_for("login"))

    prediction = None

    if request.method == "POST":

        connection = None
        cursor = None

        try:
            print("\n========== LIVER PREDICTION START ==========")

            # STEP 1: Run all three ML models
            print("STEP 1: Running ML models...")

            prediction = predict("liver", request.form)

            print("ML PREDICTION SUCCESS:")
            print(prediction)

            # STEP 2: Prepare results for database
            print("STEP 2: Preparing database result...")

            saved_result = (
                f"Binary Classification: {prediction['binary_result']}"
                f" | Disease probability: {prediction['binary_probability']}%"
                f" | Multiclass Classification: {prediction['level_result']}"
                f" | Class probabilities: {prediction['level_probabilities']}"
                f" | Segmentation Group: {prediction['segmentation_group']}"
            )

            # STEP 3: Connect to MySQL
            print("STEP 3: Connecting to MySQL...")

            connection = get_connection()
            cursor = connection.cursor()

            # STEP 4: Save all three results
            print("STEP 4: Saving prediction...")

            cursor.execute("""
                INSERT INTO predictions (user_id, disease, result)
                VALUES (%s, %s, %s)
            """, (
                session["user_id"],
                "Liver Disease",
                saved_result
            ))

            connection.commit()

            print("DATABASE SAVE SUCCESS!")
            print("========== LIVER PREDICTION END ==========\n")

            flash(
                "Liver Disease predictions completed successfully!",
                "success"
            )

        except ValueError as e:

            print("VALIDATION ERROR:", e)
            flash(str(e), "error")

        except Exception as e:

            print("\n========== LIVER PREDICTION ERROR ==========")
            print("ERROR:", e)
            traceback.print_exc()
            print("============================================\n")

            if connection:
                connection.rollback()

            prediction = None

            flash(
                "An error occurred during prediction. Please try again.",
                "error"
            )

        finally:

            if cursor:
                cursor.close()

            if connection:
                connection.close()

    return render_template(
        "liver_prediction.html",
        prediction=prediction
    )

# ==========================================
# HEART DISEASE PREDICTION
# ==========================================

@app.route("/user/predictions/heart", methods=["GET", "POST"])
def heart_prediction():

    if "user_id" not in session or session.get("role") != "user":
        return redirect(url_for("login"))

    prediction = None

    if request.method == "POST":

        connection = None
        cursor = None

        try:
            print("\n========== HEART PREDICTION START ==========")

            # STEP 1: Run all three ML models
            print("STEP 1: Running ML models...")

            prediction = predict("heart", request.form)

            print("ML PREDICTION SUCCESS:")
            print(prediction)

            # STEP 2: Prepare results for database
            print("STEP 2: Preparing database result...")

            saved_result = (
                f"Binary Classification: {prediction['binary_result']}"
                f" | Disease probability: {prediction['binary_probability']}%"
                f" | Multiclass Classification: {prediction['level_result']}"
                f" | Class probabilities: {prediction['level_probabilities']}"
                f" | Segmentation Group: {prediction['segmentation_group']}"
            )

            # STEP 3: Connect to MySQL
            print("STEP 3: Connecting to MySQL...")

            connection = get_connection()
            cursor = connection.cursor()

            # STEP 4: Save prediction
            print("STEP 4: Saving prediction...")

            cursor.execute("""
                INSERT INTO predictions (user_id, disease, result)
                VALUES (%s, %s, %s)
            """, (
                session["user_id"],
                "Heart Disease",
                saved_result
            ))

            connection.commit()

            print("DATABASE SAVE SUCCESS!")
            print("========== HEART PREDICTION END ==========\n")

            flash(
                "Heart Disease predictions completed successfully!",
                "success"
            )

        except ValueError as e:

            print("VALIDATION ERROR:", e)
            prediction = None
            flash(str(e), "error")

        except Exception as e:

            print("\n========== HEART PREDICTION ERROR ==========")
            print("ERROR:", repr(e))
            traceback.print_exc()
            print("============================================\n")

            if connection:
                connection.rollback()

            prediction = None

            flash(
                "An error occurred during prediction. Please try again.",
                "error"
            )

        finally:

            if cursor:
                cursor.close()

            if connection:
                connection.close()

    return render_template(
        "heart_prediction.html",
        prediction=prediction
    )


@app.route("/user/predictions/kidney", methods=["GET", "POST"])
def kidney_prediction():

    if "user_id" not in session:
        return redirect(url_for("login"))

    prediction = None

    if request.method == "POST":
        conn = None
        cursor = None

        try:
            # Appel du modèle Kidney
            prediction = predict("kidney", request.form)

            # Préparer les résultats à sauvegarder
            saved_result = {
                "Binary Classification": prediction.get("binary_result"),
                "Disease Probability": prediction.get("binary_probability"),
                "Multiclass Classification": prediction.get("level_result"),
                "Class Probabilities": prediction.get("level_probabilities"),
                "Segmentation Group": prediction.get("segmentation_group")
            }

            import json

            conn = get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO predictions
                (user_id, disease, result)
                VALUES (%s, %s, %s)
            """, (
                session["user_id"],
                "Kidney Disease",
                json.dumps(saved_result)
            ))

            conn.commit()
            flash("Kidney prediction completed successfully!", "success")

        except ValueError as e:
            flash(str(e), "danger")

        except Exception as e:
            if conn:
                conn.rollback()

            traceback.print_exc()
            flash("An error occurred during Kidney prediction.", "danger")
            prediction = None

        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    return render_template(
        "kidney_prediction.html",
        prediction=prediction
    )


# ADMIN DASHBOARD
@app.route("/admin_dashboard")
def admin_dashboard():

    if "user_id" not in session or session.get("role") != "admin":
        return redirect(url_for("login"))

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        # 1. TOTAL USERS
        cursor.execute("""
            SELECT COUNT(*) AS total
            FROM users
        """)
        total_users = cursor.fetchone()["total"]

        # 2. TOTAL PREDICTIONS
        cursor.execute("""
            SELECT COUNT(*) AS total
            FROM predictions
        """)
        total_predictions = cursor.fetchone()["total"]

        # 3. TOTAL ADMINS
        cursor.execute("""
            SELECT COUNT(*) AS total
            FROM users
            WHERE role = 'admin'
        """)
        total_admins = cursor.fetchone()["total"]

        # 4. RECENT USERS - LAST 5 REGISTERED
        cursor.execute("""
            SELECT username, email, role, created_at
            FROM users
            ORDER BY created_at DESC
            LIMIT 5
        """)
        recent_users = cursor.fetchall()

        # 5. PREDICTION ACTIVITY - LAST 7 DAYS

        today = date.today()
        start_date = today - timedelta(days=6)
        end_date = today + timedelta(days=1)

        cursor.execute("""
            SELECT
                DATE(created_at) AS prediction_date,
                COUNT(*) AS total
            FROM predictions
            WHERE created_at >= %s
              AND created_at < %s
            GROUP BY DATE(created_at)
            ORDER BY prediction_date
        """, (start_date, end_date))

        results = cursor.fetchall()

        daily_predictions = {
            row["prediction_date"]: row["total"]
            for row in results
        }

        chart_labels = []
        chart_values = []

        for i in range(7):
            current_day = start_date + timedelta(days=i)

            chart_labels.append(current_day.strftime("%d/%m"))
            chart_values.append(
                daily_predictions.get(current_day, 0)
            )

        # 6. AI MODEL CATEGORIES
        ai_models = [
            {
                "name": "Diabetes",
                "icon": "fa-solid fa-droplet",
                "icon_class": "diabetes-model",
                "status": "Planned"
            },
            {
                "name": "Heart Disease",
                "icon": "fa-solid fa-heart-pulse",
                "icon_class": "heart-model",
    "status": "Available"
            },
            {
                "name": "Breast Cancer",
                "icon": "fa-solid fa-ribbon",
                "icon_class": "cancer-model",
                "status": "Planned"
            },
            {
                "name": "Kidney Disease",
                "icon": "fa-solid fa-droplet",
                "icon_class": "kidney-model",
                "status": "Planned"
            },
            {
                "name": "Liver Disease",
                "icon": "fa-solid fa-notes-medical",
                "icon_class": "liver-model",
                "status": "Available"
            }
        ]

        # 7. SEND DATA TO HTML
        return render_template(
            "admin_dashboard.html",
            total_users=total_users,
            total_predictions=total_predictions,
            total_admins=total_admins,
            recent_users=recent_users,
            chart_labels=chart_labels,
            chart_values=chart_values,
            ai_models=ai_models,
            total_ai_categories=len(ai_models)
        )

    except Exception as e:
        print("ADMIN DASHBOARD ERROR:", e)
        traceback.print_exc()
        flash("Unable to load the admin dashboard.", "error")
        return redirect(url_for("login"))

    finally:
        if cursor:
            cursor.close()

        if connection:
            connection.close()


# USER MANAGEMENT
@app.route("/admin/users")
def admin_users():

    if "user_id" not in session or session.get("role") != "admin":
        return redirect(url_for("login"))

    search = request.args.get("search", "").strip()

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        if search:
            cursor.execute("""
                SELECT id, username, email, role, created_at
                FROM users
                WHERE username LIKE %s OR email LIKE %s
                ORDER BY created_at DESC
            """, (f"%{search}%", f"%{search}%"))

        else:
            cursor.execute("""
                SELECT id, username, email, role, created_at
                FROM users
                ORDER BY created_at DESC
            """)

        users = cursor.fetchall()

        return render_template(
            "admin_users.html",
            users=users,
            search=search
        )

    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()


# ==========================================
# ADD USER
# ==========================================
@app.route("/admin/users/add", methods=["GET", "POST"])
def admin_add_user():

    if "user_id" not in session or session.get("role") != "admin":
        return redirect(url_for("login"))

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        role = request.form.get("role", "user")

        if not username or not email or not password:
            flash("Please fill in all required fields.", "error")

        elif len(password) < 8:
            flash("Password must contain at least 8 characters.", "error")

        elif role not in ["user", "admin"]:
            flash("Invalid role.", "error")

        else:
            connection = None
            cursor = None

            try:
                connection = get_connection()
                cursor = connection.cursor()

                cursor.execute("""
                    INSERT INTO users (username, email, password, role)
                    VALUES (%s, %s, %s, %s)
                """, (
                    username,
                    email,
                    generate_password_hash(password),
                    role
                ))

                connection.commit()

                flash("User added successfully!", "success")
                return redirect(url_for("admin_users"))

            except Exception as e:
                if connection:
                    connection.rollback()

                print("ADD USER ERROR:", repr(e))
                flash("Unable to add user. Email may already exist.", "error")

            finally:
                if cursor:
                    cursor.close()
                if connection:
                    connection.close()

    return render_template(
        "admin_user_form.html",
        mode="add",
        user=None
    )


# ==========================================
# EDIT USER
# ==========================================
@app.route("/admin/users/edit/<int:user_id>", methods=["GET", "POST"])
def admin_edit_user(user_id):

    if "user_id" not in session or session.get("role") != "admin":
        return redirect(url_for("login"))

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute("""
            SELECT id, username, email, role
            FROM users
            WHERE id = %s
        """, (user_id,))

        user = cursor.fetchone()

        if not user:
            flash("User not found.", "error")
            return redirect(url_for("admin_users"))

        if request.method == "POST":

            username = request.form.get("username", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            role = request.form.get("role", "user")

            if not username or not email:
                flash("Username and email are required.", "error")

            elif role not in ["user", "admin"]:
                flash("Invalid role.", "error")

            elif password and len(password) < 8:
                flash("Password must contain at least 8 characters.", "error")

            else:

                cursor.execute("""
                    SELECT id FROM users
                    WHERE email = %s AND id != %s
                """, (email, user_id))

                if cursor.fetchone():
                    flash("This email is already used.", "error")

                else:

                    if password:
                        cursor.execute("""
                            UPDATE users
                            SET username = %s,
                                email = %s,
                                password = %s,
                                role = %s
                            WHERE id = %s
                        """, (
                            username,
                            email,
                            generate_password_hash(password),
                            role,
                            user_id
                        ))

                    else:
                        cursor.execute("""
                            UPDATE users
                            SET username = %s,
                                email = %s,
                                role = %s
                            WHERE id = %s
                        """, (
                            username,
                            email,
                            role,
                            user_id
                        ))

                    connection.commit()

                    # Update current admin session if editing own account
                    if user_id == session["user_id"]:
                        session["username"] = username
                        session["role"] = role

                    flash("User updated successfully!", "success")
                    return redirect(url_for("admin_users"))

                user["username"] = username
                user["email"] = email
                user["role"] = role

        return render_template(
            "admin_user_form.html",
            mode="edit",
            user=user
        )

    except Exception as e:
        if connection:
            connection.rollback()

        print("EDIT USER ERROR:", repr(e))
        flash("Unable to update user.", "error")
        return redirect(url_for("admin_users"))

    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()


# ==========================================
# DELETE USER
# ==========================================
@app.route("/admin/users/delete/<int:user_id>", methods=["POST"])
def admin_delete_user(user_id):

    if "user_id" not in session or session.get("role") != "admin":
        return redirect(url_for("login"))

    if user_id == session["user_id"]:
        flash("You cannot delete your own account.", "error")
        return redirect(url_for("admin_users"))

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute("""
            SELECT id, role
            FROM users
            WHERE id = %s
        """, (user_id,))

        user = cursor.fetchone()

        if not user:
            flash("User not found.", "error")
            return redirect(url_for("admin_users"))

        if user["role"] == "admin":

            cursor.execute("""
                SELECT COUNT(*) AS total
                FROM users
                WHERE role = 'admin'
            """)

            admin_count = cursor.fetchone()["total"]

            if admin_count <= 1:
                flash("You cannot delete the last administrator.", "error")
                return redirect(url_for("admin_users"))

        # Delete user's predictions first because of the foreign key
        cursor.execute("""
            DELETE FROM predictions
            WHERE user_id = %s
        """, (user_id,))

        cursor.execute("""
            DELETE FROM users
            WHERE id = %s
        """, (user_id,))

        connection.commit()

        flash("User deleted successfully!", "success")

    except Exception as e:
        if connection:
            connection.rollback()

        print("DELETE USER ERROR:", repr(e))
        flash("Unable to delete user.", "error")

    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()

    return redirect(url_for("admin_users"))

# PREDICTIONS MANAGEMENT
@app.route("/admin/predictions")
def admin_predictions():

    if "user_id" not in session or session.get("role") != "admin":
        return redirect(url_for("login"))

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute("""
            SELECT
                predictions.id,
                users.username,
                users.email,
                predictions.disease,
                predictions.result,
                predictions.created_at
            FROM predictions
            JOIN users ON predictions.user_id = users.id
            ORDER BY predictions.created_at DESC
        """)

        predictions = cursor.fetchall()

        return render_template(
            "admin_predictions.html",
            predictions=predictions
        )

    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()


# AI MODELS MANAGEMENT

# AI MODELS MANAGEMENT
@app.route("/admin/models")
def admin_models():

    if "user_id" not in session or session.get("role") != "admin":
        return redirect(url_for("login"))

    models = [
        {
            "name": "Diabetes",
            "description": "Prediction of diabetes using Machine Learning.",
            "icon": "fa-droplet",
            "status": "Planned"
        },
        {
            "name": "Heart Disease",
            "description": "Prediction of cardiovascular diseases.",
            "icon": "fa-heart",
            "status": "Planned"
        },
        {
            "name": "Breast Cancer",
            "description": "Classification of breast tumors.",
            "icon": "fa-ribbon",
            "status": "Planned"
        },
        {
            "name": "Kidney Disease",
            "description": "Prediction of kidney disease.",
            "icon": "fa-kidneys",
            "status": "Planned"
        },
        {
            "name": "Liver Disease",
            "description": "Liver disease prediction and patient segmentation.",
            "icon": "fa-liver",
            "status": "Available"
        }
    ]

    # MODEL STATISTICS
    total_models = len(models)

    available_models = sum(
        1 for model in models
        if model["status"] == "Available"
    )

    pending_models = total_models - available_models

    ml_tasks = 3

    # PREDICTION STATISTICS
    chart_labels = []
    chart_values = []

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute("""
            SELECT disease, COUNT(*) AS total
            FROM predictions
            GROUP BY disease
            ORDER BY disease
        """)

        prediction_stats = cursor.fetchall()

        chart_labels = [
            item["disease"] for item in prediction_stats
        ]

        chart_values = [
            item["total"] for item in prediction_stats
        ]

    except Exception as e:
        print("ADMIN MODELS ERROR:", e)
        traceback.print_exc()

    finally:
        if cursor:
            cursor.close()

        if connection:
            connection.close()

    # SEND DATA TO HTML
    return render_template(
        "admin_models.html",
        models=models,
        total_models=total_models,
        available_models=available_models,
        pending_models=pending_models,
        ml_tasks=ml_tasks,
        chart_labels=chart_labels,
        chart_values=chart_values
    )



# LOGOUT
@app.route("/logout")
def logout():

    session.clear()

    flash("You have successfully logged out.", "success")

    return redirect(url_for("home"))


if __name__ == "__main__":
    app.run(debug=True)

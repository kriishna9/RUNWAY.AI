from pathlib import Path
import sqlite3
from datetime import datetime

# pyrefly: ignore [missing-import]
import bcrypt


# =====================================================
# DATABASE PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DB_PATH = RESULT_DIR / "inspection_history.db"


# =====================================================
# FIXED ADMIN CREDENTIALS
# =====================================================

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"


# =====================================================
# CONNECTION
# =====================================================

def connect():

    conn = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

    conn.row_factory = sqlite3.Row

    return conn


# =====================================================
# CREATE TABLES
# =====================================================

def create_tables():

    conn = connect()

    cur = conn.cursor()


    # =================================================
    # USERS
    # =================================================

    cur.execute("""
    CREATE TABLE IF NOT EXISTS users(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        username TEXT UNIQUE NOT NULL,

        password_hash BLOB NOT NULL,

        role TEXT DEFAULT 'inspector',

        created_at TEXT

    )
    """)


    # =================================================
    # INSPECTIONS
    # =================================================

    cur.execute("""
    CREATE TABLE IF NOT EXISTS inspections(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        user_id INTEGER,

        video_name TEXT,

        crack INTEGER DEFAULT 0,

        debris INTEGER DEFAULT 0,

        water INTEGER DEFAULT 0,

        pavement_damage INTEGER DEFAULT 0,

        total_defects INTEGER DEFAULT 0,

        health_score INTEGER DEFAULT 100,

        health_status TEXT,

        severity TEXT,

        runway_status TEXT,

        pdf_path TEXT,

        created_at TEXT,

        FOREIGN KEY(user_id)
        REFERENCES users(id)

    )
    """)


    conn.commit()

    conn.close()


# =====================================================
# CREATE FIXED ADMIN
# =====================================================

def create_admin():

    conn = connect()

    cur = conn.cursor()


    # -------------------------------------------------
    # Check admin
    # -------------------------------------------------

    cur.execute(
        """
        SELECT id
        FROM users
        WHERE username=?
        """,
        (
            ADMIN_USERNAME,
        )
    )


    user = cur.fetchone()


    # -------------------------------------------------
    # Create admin if missing
    # -------------------------------------------------

    if user is None:

        hashed = bcrypt.hashpw(
            ADMIN_PASSWORD.encode("utf-8"),
            bcrypt.gensalt()
        )


        cur.execute(
            """
            INSERT INTO users
            (
                username,
                password_hash,
                role,
                created_at
            )

            VALUES (?, ?, ?, ?)
            """,
            (
                ADMIN_USERNAME,
                hashed,
                "admin",
                str(datetime.now())
            )
        )


    else:

        # ---------------------------------------------
        # Make sure admin can NEVER become inspector
        # ---------------------------------------------

        cur.execute(
            """
            UPDATE users

            SET role='admin'

            WHERE username=?
            """,
            (
                ADMIN_USERNAME,
            )
        )


    conn.commit()

    conn.close()


# =====================================================
# SIGNUP INSPECTOR
# =====================================================

def create_user(
    username,
    password
):

    username = username.strip()


    # -------------------------------------------------
    # Basic validation
    # -------------------------------------------------

    if not username:

        return False, "Username is required."


    if not password:

        return False, "Password is required."


    # -------------------------------------------------
    # ADMIN PROTECTION
    # -------------------------------------------------

    if username.lower() == ADMIN_USERNAME.lower():

        return (
            False,
            "Admin account creation is denied."
        )


    conn = connect()

    cur = conn.cursor()


    try:

        # ---------------------------------------------
        # Extra role protection
        # ---------------------------------------------

        hashed = bcrypt.hashpw(
            password.encode("utf-8"),
            bcrypt.gensalt()
        )


        cur.execute(
            """
            INSERT INTO users
            (
                username,
                password_hash,
                role,
                created_at
            )

            VALUES (?, ?, ?, ?)
            """,
            (
                username,
                hashed,
                "inspector",
                str(datetime.now())
            )
        )


        conn.commit()

        conn.close()


        return (
            True,
            "Inspector account created successfully."
        )


    except sqlite3.IntegrityError:

        conn.close()


        return (
            False,
            "Username already exists."
        )


    except Exception as error:

        conn.close()


        return (
            False,
            f"Signup failed: {error}"
        )


# =====================================================
# LOGIN VERIFY
# =====================================================

def verify_user(
    username,
    password
):

    username = username.strip()


    if not username or not password:

        return None


    conn = connect()

    cur = conn.cursor()


    cur.execute(
        """
        SELECT
            id,
            username,
            password_hash,
            role,
            created_at

        FROM users

        WHERE username=?
        """,
        (
            username,
        )
    )


    user = cur.fetchone()


    conn.close()


    if user is None:

        return None


    try:

        password_correct = bcrypt.checkpw(
            password.encode("utf-8"),
            user["password_hash"]
        )

    except Exception:

        return None


    if not password_correct:

        return None


    return {

        "id":
            user["id"],

        "username":
            user["username"],

        "role":
            user["role"],

        "created_at":
            user["created_at"]

    }


# =====================================================
# SAVE INSPECTION
# =====================================================

def save_inspection(
    user_id,
    summary
):

    if not user_id:

        raise ValueError(
            "Cannot save inspection: user_id is missing."
        )


    conn = connect()

    cur = conn.cursor()


    # -------------------------------------------------
    # Verify user exists
    # -------------------------------------------------

    cur.execute(
        """
        SELECT id
        FROM users
        WHERE id=?
        """,
        (
            user_id,
        )
    )


    user = cur.fetchone()


    if user is None:

        conn.close()

        raise ValueError(
            f"User ID {user_id} does not exist."
        )


    # -------------------------------------------------
    # Defects
    # -------------------------------------------------

    defects = summary.get(
        "unique_defects",
        {}
    )


    # -------------------------------------------------
    # Save
    # -------------------------------------------------

    cur.execute(
        """
        INSERT INTO inspections

        (
            user_id,

            video_name,

            crack,

            debris,

            water,

            pavement_damage,

            total_defects,

            health_score,

            health_status,

            severity,

            runway_status,

            pdf_path,

            created_at
        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

        """,
        (

            user_id,

            summary.get(
                "video",
                "unknown"
            ),

            defects.get(
                "crack",
                0
            ),

            defects.get(
                "debris",
                0
            ),

            defects.get(
                "water",
                0
            ),

            defects.get(
                "pavement_damage",
                0
            ),

            summary.get(
                "total_unique_defects",
                0
            ),

            summary.get(
                "health_score",
                0
            ),

            summary.get(
                "health_status",
                "UNKNOWN"
            ),

            summary.get(
                "highest_severity",
                "UNKNOWN"
            ),

            summary.get(
                "runway_status",
                "UNKNOWN"
            ),

            summary.get(
                "pdf_path",
                None
            ),

            str(datetime.now())

        )
    )


    inspection_id = cur.lastrowid


    conn.commit()

    conn.close()


    return inspection_id


# =====================================================
# GET USER HISTORY
# =====================================================

def get_user_history(
    user_id
):

    conn = connect()


    data = conn.execute(
        """
        SELECT *

        FROM inspections

        WHERE user_id=?

        ORDER BY id DESC

        """,
        (
            user_id,
        )
    ).fetchall()


    conn.close()


    return data


# =====================================================
# GET ALL INSPECTION HISTORY
# ADMIN ONLY
# =====================================================

def get_all_history():

    conn = connect()


    data = conn.execute(
        """
        SELECT

            inspections.*,

            users.username

        FROM inspections

        LEFT JOIN users

            ON inspections.user_id = users.id

        ORDER BY inspections.id DESC

        """
    ).fetchall()


    conn.close()


    return data


# =====================================================
# GET ALL INSPECTORS
# ADMIN ONLY
# =====================================================

def get_all_inspectors():

    conn = connect()


    data = conn.execute(
        """
        SELECT

            id,

            username,

            role,

            created_at

        FROM users

        WHERE role='inspector'

        ORDER BY id DESC

        """
    ).fetchall()


    conn.close()


    return data


# =====================================================
# GET PROFILE DATA
# =====================================================

def get_user_profile(
    user_id
):

    conn = connect()


    user = conn.execute(
        """
        SELECT *

        FROM users

        WHERE id=?

        """,
        (
            user_id,
        )
    ).fetchone()


    conn.close()


    return user


# =====================================================
# COUNT USER INSPECTIONS
# =====================================================

def get_user_inspection_count(
    user_id
):

    conn = connect()


    result = conn.execute(
        """
        SELECT COUNT(*) AS total

        FROM inspections

        WHERE user_id=?

        """,
        (
            user_id,
        )
    ).fetchone()


    conn.close()


    return result["total"]


# =====================================================
# COUNT ALL INSPECTIONS
# ADMIN
# =====================================================

def get_total_inspection_count():

    conn = connect()


    result = conn.execute(
        """
        SELECT COUNT(*) AS total

        FROM inspections
        """
    ).fetchone()


    conn.close()


    return result["total"]


# =====================================================
# INITIALIZE DATABASE
# =====================================================

create_tables()

create_admin()
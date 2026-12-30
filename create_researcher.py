"""Create a researcher account without exposing role selection publicly."""

import getpass
import re
import sqlite3

from werkzeug.security import generate_password_hash

from app import get_db


def main():
    username = input("Researcher username: ").strip()
    email = input("Researcher email: ").strip().lower()
    if not username or len(username) > 100:
        raise SystemExit("Username is required and must be at most 100 characters.")
    if len(email) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise SystemExit("Enter a valid email address (maximum 254 characters).")

    password = getpass.getpass("Researcher password (minimum 8 characters): ")
    confirmation = getpass.getpass("Confirm password: ")
    if len(password) < 8:
        raise SystemExit("Password must contain at least 8 characters.")
    if password != confirmation:
        raise SystemExit("Passwords do not match.")

    connection = get_db()
    try:
        connection.execute(
            "INSERT INTO users (name, email, password, role) VALUES (?, ?, ?, 'researcher')",
            (username, email, generate_password_hash(password)),
        )
        connection.commit()
    except sqlite3.IntegrityError as error:
        connection.rollback()
        # Do not leak database details or expose credentials in the error.
        if "UNIQUE constraint failed: users.email" in str(error):
            raise SystemExit("An account with that email already exists.") from None
        raise
    finally:
        connection.close()

    print(f"Researcher account created for {email}.")


if __name__ == "__main__":
    main()

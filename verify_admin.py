from getpass import getpass
from app import app, User

with app.app_context():
    print("DATABASE:", app.config["SQLALCHEMY_DATABASE_URI"])

    email = input("Enter admin email: ").strip().lower()
    password = getpass("Enter admin password: ")

    user = User.query.filter_by(email=email).first()

    print("\n--- ADMIN DIAGNOSTIC ---")
    print("USER FOUND:", bool(user))

    if user:
        print("ROLE:", user.role)
        print("ACTIVE:", user.is_active)
        print("PASSWORD MATCH:", user.check_password(password))

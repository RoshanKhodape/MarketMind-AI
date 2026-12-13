from getpass import getpass
from app import app, db, User

with app.app_context():
    old_email = input("Enter current admin email: ").strip().lower()
    user = User.query.filter_by(email=old_email).first()

    if not user or user.role != "admin":
        print("Admin account not found.")
    else:
        new_email = input("Enter NEW admin email: ").strip().lower()
        new_password = getpass("Enter NEW admin password: ")

        if not new_email or "@" not in new_email:
            print("Invalid email.")

        elif User.query.filter_by(email=new_email).first() and new_email != old_email:
            print("Email already exists.")

        elif len(new_password) < 14:
            print("Password must be at least 14 characters.")

        else:
            user.email = new_email
            user.set_password(new_password)
            db.session.commit()
            print("Admin email and password updated successfully!")

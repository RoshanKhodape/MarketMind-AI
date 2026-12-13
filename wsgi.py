"""WSGI entry point for Gunicorn and PythonAnywhere."""
from app import app

application = app

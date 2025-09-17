"""Main entry point for the Streamlit frontend application."""

from dotenv import load_dotenv

from frontend.app import render_app

if __name__ == "__main__":
    load_dotenv()

    render_app()

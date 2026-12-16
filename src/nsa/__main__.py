"""Allow ``python -m nsa`` (the nsa.exe launcher is blocked by Smart App Control on the dev box)."""

from nsa.cli import app

if __name__ == "__main__":
    app(prog_name="nsa")

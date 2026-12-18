"""Register/unregister the local, on-demand native messaging host for this user."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import winreg

NAME = "com.codevision.plus"
BROWSERS = (r"Google\Chrome", r"Microsoft\Edge")
HERE = Path(__file__).resolve().parent
HOST = Path(os.environ["LOCALAPPDATA"]) / "CodeVisionPlus" / "native-host.json"


def origin():
    config = json.loads((HERE / "extension" / "manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(base64.b64decode(config["key"], validate=True)).hexdigest()
    identifier = "".join(chr(97 + int(c, 16)) for c in digest[:32])
    return f"chrome-extension://{identifier}/"


def main(remove):
    paths = [rf"Software\{vendor}\NativeMessagingHosts\{NAME}" for vendor in BROWSERS]
    registered = []
    for path in paths:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as key:
                value = winreg.QueryValueEx(key, "")[0]
                if Path(value) != HOST:
                    raise SystemExit("A different installation already owns this entry.")
                registered.append(path)
        except FileNotFoundError:
            pass
    if remove:
        for path in registered:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, path)
        HOST.unlink(missing_ok=True)
        print("Removed the local connection. Remove the extension in your browser.")
        return

    for filename in (".venv/Scripts/python.exe", "models/code_character_classifier.keras",
                     "models/grid_v2_character_classifier.keras", "browser/launch.cmd"):
        if not (HERE.parent / filename).is_file():
            raise SystemExit("Missing file: " + filename)
    config = {"name": NAME, "type": "stdio", "description": "CodeVision Plus offline OCR",
              "path": str(HERE / "launch.cmd"), "allowed_origins": [origin()]}
    HOST.parent.mkdir(parents=True, exist_ok=True)
    HOST.write_text(json.dumps(config, indent=2), encoding="utf-8")
    for path in paths:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, path) as key:
            winreg.SetValueEx(key, "", 0, winreg.REG_SZ, str(HOST))
    print("Local OCR is ready for Chrome and Edge. Load the extension folder:")
    print(HERE / "extension")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remove", action="store_true")
    main(parser.parse_args().remove)

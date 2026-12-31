"""Open the FiftyOne App with this folder's panel and buttons: python app.py [port]. Stop it with Ctrl+C."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["FIFTYONE_PLUGINS_DIR"] = str(HERE / "plugins")
os.environ.setdefault("FIFTYONE_DO_NOT_TRACK", "true")
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH")]))     # for the App's server

import fiftyone as fo

if __name__ == "__main__":
    port = int(sys.argv[1]) if sys.argv[1:] else 5151
    datasets = fo.list_datasets()           # before the App, or both start a database and one of them fails
    session = fo.launch_app(remote=True, port=port)
    print("\nOpen one of these (forward the port first if the browser runs elsewhere):")
    for name in datasets:
        print(f"  http://localhost:{port}/datasets/{name}?workspace=look")
    session.wait(-1)

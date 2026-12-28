from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
def read(p): return json.loads(Path(p).read_text())
def save_json(p,data): Path(p).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

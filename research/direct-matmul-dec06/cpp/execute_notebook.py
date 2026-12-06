import contextlib
import io
import json
import traceback
from pathlib import Path


source = Path("qwen_w4a8_end_to_end_walkthrough.ipynb")
target = Path("qwen_w4a8_end_to_end_walkthrough.executed.ipynb")
notebook = json.loads(source.read_text(encoding="utf-8"))
namespace = {"__name__": "__notebook__"}
count = 0

for index, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] != "code":
        continue
    count += 1
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            exec("".join(cell["source"]), namespace)
        cell["execution_count"] = count
        cell["outputs"] = [{"name": "stdout", "output_type": "stream", "text": output.getvalue()}]
        print(f"cell {index}: ok")
    except Exception:
        text = output.getvalue() + traceback.format_exc()
        cell["execution_count"] = count
        cell["outputs"] = [{"name": "stdout", "output_type": "stream", "text": text}]
        target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
        raise

target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(target)

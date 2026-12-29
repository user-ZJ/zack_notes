"""Compare the chapter's documented output with its compiled examples."""

from difflib import unified_diff
from pathlib import Path
import re
import subprocess
import sys
from textwrap import dedent


def read_examples(root):
    """Read the output block belonging to each literalinclude, in document order."""
    examples = {}
    for page in sorted(root.glob("*.rst")):
        parts = re.split(r"(?m)^\.\. literalinclude:: examples/(\w+)\.cpp$",
                         page.read_text(encoding="utf-8"))
        for name, section in zip(parts[1::2], parts[2::2]):
            blocks = re.findall(r"(?m)^预期输出::\n\n((?:[ \t]+[^\n]+\n)+)", section)
            if len(blocks) != 1 or name in examples:
                raise ValueError(f"{page.name}: expected one example/output pair for {name}")
            examples[name] = (page.name, dedent(blocks[0]))
    return examples


def main():
    examples = read_examples(Path(__file__).resolve().parent)
    binaries = {Path(arg).stem: Path(arg) for arg in sys.argv[1:]}
    if not examples or binaries.keys() != examples.keys():
        sys.exit(f"Missing source or documentation: {binaries.keys() ^ examples.keys()}")

    failed = []
    for name, (page, expected) in examples.items():
        run = subprocess.run([str(binaries[name])], stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, encoding="utf-8", timeout=10)
        if run.returncode or run.stdout != expected:
            failed.append(name)
            print(f"{page} / {name} exited with {run.returncode}")
            print("".join(unified_diff(expected.splitlines(True), run.stdout.splitlines(True),
                                       fromfile="documented", tofile="actual")))
    if failed:
        sys.exit("Mismatches: " + ", ".join(failed))
    print(f"Verified {len(examples)} documented outputs.")


if __name__ == "__main__":
    main()

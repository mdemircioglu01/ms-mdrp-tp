"""
Diagnostic script: inspect a Grubhub instance folder.

Prints the file names and the first 5 lines of each .txt file so
we can adapt the loader to the actual file structure.

USAGE
    python diagnose_grubhub.py
"""
import os

INSTANCE_DIR = r"C:\Python Workspace\mdrplib\public_instances\0o50t75s1p100"

def main():
    if not os.path.isdir(INSTANCE_DIR):
        print(f"ERROR: directory not found: {INSTANCE_DIR}")
        return

    print(f"Directory: {INSTANCE_DIR}")
    print()
    files = sorted(os.listdir(INSTANCE_DIR))
    print(f"Files ({len(files)}):")
    for f in files:
        path = os.path.join(INSTANCE_DIR, f)
        size = os.path.getsize(path)
        print(f"  {f}  ({size} bytes)")
    print()

    # Show first 5 lines of every .txt file
    for f in files:
        if not f.endswith(".txt"):
            continue
        path = os.path.join(INSTANCE_DIR, f)
        print(f"=== {f} ===")
        try:
            with open(path, "r") as fp:
                for i, line in enumerate(fp):
                    if i >= 8:
                        print("    ... (truncated)")
                        break
                    print(f"    {line.rstrip()}")
        except Exception as e:
            print(f"    ERROR reading: {e}")
        print()


if __name__ == "__main__":
    main()

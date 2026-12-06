import os
import re
import sys

ODOMETRY_TO_RAW = {
    "00": "2011_10_03_drive_0027", "01": "2011_10_03_drive_0042", "02": "2011_10_03_drive_0034",
    "03": "2011_09_26_drive_0067", "04": "2011_09_30_drive_0016", "05": "2011_09_30_drive_0018",
    "06": "2011_09_30_drive_0020", "07": "2011_09_30_drive_0027", "08": "2011_09_30_drive_0028",
    "09": "2011_09_30_drive_0033", "10": "2011_09_30_drive_0034",
}
TEST = ["01", "03", "04", "05", "06", "07", "10"]


def main():
    roots = sys.argv[1:] or ["src/dataset"]
    pattern = re.compile(r"(20\d\d_\d\d_\d\d_drive_\d{4})")
    drives = set()
    for root in roots:
        for dirpath, dirnames, _ in os.walk(root):
            for name in dirnames:
                m = pattern.search(name)
                if m:
                    drives.add(m.group(1))
    if not drives:
        print(f"no folders named like 2011_09_26_drive_0001 under {roots}")
        return
    raw_to_seq = {v: k for k, v in ODOMETRY_TO_RAW.items()}
    print(f"drives found under {roots}:")
    leaks = []
    for d in sorted(drives):
        seq = raw_to_seq.get(d)
        note = "" if seq is None else f"= odometry sequence {seq} ({'TEST' if seq in TEST else 'train'})"
        print(f"  {d} {note}")
        if seq in TEST:
            leaks.append((d, seq))
    if leaks:
        print("\nLEAKAGE: these drives are VO test sequences. Remove them and retrain the MAE:")
        for d, s in leaks:
            print(f"  {d} (sequence {s})")
    else:
        print("\nOK: no MAE pretraining drive overlaps a VO test sequence.")


if __name__ == "__main__":
    main()

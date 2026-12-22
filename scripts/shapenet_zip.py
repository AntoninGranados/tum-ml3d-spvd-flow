"""Inspect or partially extract ShapeNetCore.v2.PC15k.zip without unpacking all of it.

    python scripts/shapenet_zip.py check ZIP
        verify every CRC and print the number of shapes per category and split
    python scripts/shapenet_zip.py extract ZIP DEST CATEGORY [CATEGORY ...]
        extract only the given categories (names such as chair, or synset ids)
        and print the data folder to pass to SPVD (root_dir / DATA_DIR)

Needs third_party/SPVD on PYTHONPATH (for the category <-> synset id table).
"""
import argparse
import collections
import os
import sys
import zipfile

from datasets.shapenet_pointflow import cate_to_synsetid, synsetid_to_cate


def parts_of(name):
    """Path components of a zip member (the zip has double slashes: 02691156//test/x.npy)."""
    return [p for p in name.split("/") if p]


def synset_of(name):
    """Synset id in a member path such as ShapeNetCore.v2.PC15k/03001627/train/x.npy."""
    return next((p for p in parts_of(name) if p in synsetid_to_cate), None)


def check(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        if bad is not None:
            sys.exit(f"corrupt member: {bad}")
        names = [n for n in z.namelist() if n.endswith(".npy")]
    print(f"zip OK: {len(names)} point clouds, e.g. {names[0]}")
    counts = collections.Counter()
    for n in names:
        sid = synset_of(n)
        parts = parts_of(n)
        counts[(sid, parts[parts.index(sid) + 1])] += 1
    print("%-14s %-9s %6s %6s %6s" % ("category", "synset", "train", "val", "test"))
    for sid in sorted({s for s, _ in counts}, key=lambda s: synsetid_to_cate[s]):
        print("%-14s %-9s %6d %6d %6d" % (synsetid_to_cate[sid], sid,
              counts[(sid, "train")], counts[(sid, "val")], counts[(sid, "test")]))


def extract(zip_path, dest, categories):
    sids = {c if c in synsetid_to_cate else cate_to_synsetid[c] for c in categories}
    with zipfile.ZipFile(zip_path) as z:
        members = [n for n in z.namelist() if synset_of(n) in sids]
        z.extractall(dest, members)
    # Data folder = the parent of the synset folders.
    first = parts_of(next(n for n in members if n.endswith(".npy")))
    root = os.path.join(dest, *first[:first.index(synset_of("/".join(first)))])
    print(f"extracted {len(members)} files of {sorted(synsetid_to_cate[s] for s in sids)} to {root}",
          file=sys.stderr)
    print(root)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("zip")
    e = sub.add_parser("extract"); e.add_argument("zip"); e.add_argument("dest"); e.add_argument("categories", nargs="+")
    args = ap.parse_args()
    check(args.zip) if args.cmd == "check" else extract(args.zip, args.dest, args.categories)

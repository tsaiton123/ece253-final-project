"""Connect local/downloaded Drive data to data/road_v1 without copying media."""
from __future__ import annotations

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LINKS = ROOT / "data/road_v1/linked"
NAMES = ("frames", "tracking", "processed", "raw")


def link_directory(name: str, target: Path, links: Path = LINKS) -> Path:
    if name not in NAMES:
        raise ValueError(f"Unknown data role: {name}")
    target = target.expanduser().resolve(strict=True)
    if not target.is_dir():
        raise ValueError(f"Expected a local directory: {target}")
    links = links.resolve()
    # A parent of links would create recursive directory traversal.
    if links.is_relative_to(target) or target.is_relative_to(links):
        raise ValueError("Target must be outside linked/ and must not contain it")
    destination = links / name
    if destination.is_symlink() and destination.resolve() == target:
        return destination
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to replace existing path: {destination}")
    links.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(target, target_is_directory=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="Show local links; does not access Google Drive")
    link = commands.add_parser("link", help="Create a local symlink; never overwrites a path")
    link.add_argument("name", choices=NAMES)
    link.add_argument("directory", type=Path, help="Existing local directory, not a Drive URL")
    args = parser.parse_args()
    try:
        if args.command == "link":
            path = link_directory(args.name, args.directory)
            print(f"{path.relative_to(ROOT)} -> {path.resolve()}")
        else:
            for name in NAMES:
                path = LINKS / name
                if path.is_symlink():
                    state = "ready" if path.is_dir() else "broken"
                    print(f"{name}: {state} -> {path.resolve()}")
                elif path.exists():
                    print(f"{name}: occupied (not a managed link)")
                else:
                    print(f"{name}: not linked")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"Data link failed: {exc}\n")


if __name__ == "__main__":
    main()

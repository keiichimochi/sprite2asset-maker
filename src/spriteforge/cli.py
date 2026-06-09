from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import analyze_sheet


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="sprite-forge",
        description="Analyze sprite sheets and generate action patterns plus a preview UI.",
    )
    sub = parser.add_subparsers(dest="command")

    analyze = sub.add_parser("analyze", help="Run slicing, clustering, packaging, and preview generation.")
    analyze.add_argument("input", type=Path, help="Input PNG sprite sheet")
    analyze.add_argument("--out", type=Path, default=None, help="Output directory")
    analyze.add_argument("--bg-threshold", type=int, default=30)
    analyze.add_argument("--dilate-size", type=int, default=7)
    analyze.add_argument("--dilate-iter", type=int, default=2)
    analyze.add_argument("--min-area-ratio", type=float, default=0.0005)
    analyze.add_argument("--cluster-threshold", type=float, default=0.42)
    analyze.add_argument("--single-character", action="store_true")

    args = parser.parse_args()
    if args.command in (None, "analyze"):
        if args.command is None:
            parser.print_help()
            return
        result = analyze_sheet(
            args.input,
            args.out,
            bg_threshold=args.bg_threshold,
            dilate_size=args.dilate_size,
            dilate_iter=args.dilate_iter,
            min_area_ratio=args.min_area_ratio,
            cluster_threshold=args.cluster_threshold,
            single_character=args.single_character,
        )
        print(f"Generated: {result.output_dir}")
        print(f"Frames: {result.frame_count}")
        print(f"Entities: {result.entity_count}")
        print(f"Preview: {result.preview_html}")


if __name__ == "__main__":
    main()


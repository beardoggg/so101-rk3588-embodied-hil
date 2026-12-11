"""Phase 2 Closed-Loop Evaluation (Real Zero-Training YOLOE-11s-seg SAVPE + 4-ch ACT):
Tests container-to-container immediate re-transfer AND container-to-tabletop unloading!

Covers:
1. Immediate 0-cm-hover re-transfer (exact user scenario):
   - put red cube in white plate -> IMMEDIATELY move red cube from white plate to cardboard box
   - put green cube in blue bowl -> IMMEDIATELY move green cube from blue bowl to white plate
   - put yellow cube on cardboard box -> IMMEDIATELY move yellow cube from cardboard box to blue bowl
2. Direct container-to-tabletop unloading (with YOLOE distance-transform open table spot Mask):
   - pick from blue bowl -> place on table
   - pick from white plate -> place on table
   - pick from cardboard box -> place on table
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np

DUAL_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = DUAL_DIR.parent
for p in (str(ROOT_DIR), str(DUAL_DIR), str(DUAL_DIR / "system2")):
  if p not in sys.path:
    sys.path.insert(0, p)

import eval_pc_closed_loop as ev  # noqa: E402
import scene_textured as st  # noqa: E402


def build_phase2_cases() -> list[dict[str, Any]]:
  cases: list[dict[str, Any]] = []
  # Group A: Two-stage immediate re-transfer (table -> cont1 -> IMMEDIATELY cont2 without Home!)
  retransfers = [
      (23001, "red cube", "white plate", "cardboard box", "把红方块放到白盘子里，然后把白盘子里的红方块放到纸箱上"),
      (23002, "green cube", "blue bowl", "white plate", "把绿方块放到蓝色盘子里，然后把蓝碗里的绿方块放到白盘子里"),
      (23003, "yellow cube", "cardboard box", "blue bowl", "把黄方块放到纸箱上，然后把纸箱上的黄方块放到蓝碗里"),
      (23004, "red cube", "blue bowl", "cardboard box", "pick the red cube and place it into the blue bowl; then pick the red cube from the blue bowl and put it on the cardboard box"),
      (23005, "green cube", "cardboard box", "white plate", "pick the green cube and place it on the cardboard box; then put the green cube into the white plate"),
      (23006, "yellow cube", "white plate", "cardboard box", "把黄方块放到白盘子里，然后把黄方块放到纸箱上"),
  ]
  for seed, cube, c1, c2, instr in retransfers:
    cases.append({
        "group": "A_immediate_retransfer",
        "seed": seed,
        "instruction": instr,
        "expected_pairs": [(cube, c2)],
        "tag": f"P2A_{seed}_{c1.split()[-1]}_to_{c2.split()[-1]}",
    })

  # Group B: Place into container -> IMMEDIATELY unload back onto wooden tabletop!
  unloads = [
      (23101, "red cube", "blue bowl", "把红方块放到蓝碗里，然后把蓝碗里的红方块放到桌子上"),
      (23102, "green cube", "white plate", "把绿方块放到白盘子里，然后把白盘子里的绿方块放到桌面上"),
      (23103, "yellow cube", "cardboard box", "把黄方块放到纸箱上，然后把纸箱上的黄方块放到桌子上"),
      (23104, "red cube", "white plate", "pick the red cube and place it into the white plate; then put the red cube on the table"),
      (23105, "green cube", "cardboard box", "pick the green cube and place it on the cardboard box; then put the green cube on the table"),
      (23106, "yellow cube", "blue bowl", "pick the yellow cube and place it into the blue bowl; then place the yellow cube on the table"),
  ]
  for seed, cube, c1, instr in unloads:
    cases.append({
        "group": "B_unload_to_table",
        "seed": seed,
        "instruction": instr,
        "expected_pairs": [(cube, "table")],
        "tag": f"P2B_{seed}_{c1.split()[-1]}_to_table",
    })
  return cases


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--host", type=str, default="127.0.0.1")
  ap.add_argument("--port", type=int, default=18555)
  ap.add_argument("--mask_mode", type=str, choices=["yoloe", "gt"], default="yoloe")
  ap.add_argument("--out_dir", type=pathlib.Path, default=DUAL_DIR / "audit_out" / "phase2_eval")
  ap.add_argument("--record_video", action="store_true")
  args = ap.parse_args()

  args.out_dir.mkdir(parents=True, exist_ok=True)
  cases = build_phase2_cases()
  runner = ev.DualVlaClosedLoopRunner(
      args.host,
      args.port,
      mask_mode=args.mask_mode,
      exec_steps=4,
      temporal_ensemble=0.01,
      max_pick_retries=1,
  )

  writer = ev.FfmpegWriter(args.out_dir / f"audit_phase2_{args.mask_mode}.mp4") if args.record_video else None
  rec_tags = {
      "P2A_23001_plate_to_box",
      "P2A_23002_bowl_to_plate",
      "P2A_23003_box_to_bowl",
      "P2B_23101_bowl_to_table",
      "P2B_23102_plate_to_table",
      "P2B_23103_box_to_table",
  }

  t0 = time.perf_counter()
  rows: list[dict[str, Any]] = []
  try:
    print(f"=== [Phase 2 Eval] mask_mode={args.mask_mode} | {len(cases)} multi-stage cases ===", flush=True)
    for c in cases:
      rec = writer if (writer is not None and c["tag"] in rec_tags) else None
      r = runner.run_instruction_episode(
          seed=c["seed"],
          instruction=c["instruction"],
          expected_pairs=c["expected_pairs"],
          record_writer=rec,
          title_tag=c["tag"],
      )
      r["group"] = c["group"]
      r["tag"] = c["tag"]
      rows.append(r)
      print(
          f"  [{c['tag']}] ok={r['all_pairs_success']} | skills={r['pick_done_count']}P/{r['place_done_count']}L | "
          f"disp={r['max_other_disp_mm']:.1f}mm | steps={r['total_steps']} | "
          f"src={r['mask_sources']} | {r['failed_reason'] or 'OK'}",
          flush=True,
      )
  finally:
    if writer is not None:
      writer.close()
    runner.close()

  ga = [r for r in rows if r["group"] == "A_immediate_retransfer"]
  gb = [r for r in rows if r["group"] == "B_unload_to_table"]
  summary = {
      "mask_mode": args.mask_mode,
      "elapsed_s": round(time.perf_counter() - t0, 1),
      "group_A_immediate_retransfer": {
          "success": sum(1 for r in ga if r["all_pairs_success"]),
          "total": len(ga),
          "rate_pct": round(100.0 * sum(1 for r in ga if r["all_pairs_success"]) / max(len(ga), 1), 1),
      },
      "group_B_unload_to_table": {
          "success": sum(1 for r in gb if r["all_pairs_success"]),
          "total": len(gb),
          "rate_pct": round(100.0 * sum(1 for r in gb if r["all_pairs_success"]) / max(len(gb), 1), 1),
      },
      "overall": {
          "success": sum(1 for r in rows if r["all_pairs_success"]),
          "total": len(rows),
          "rate_pct": round(100.0 * sum(1 for r in rows if r["all_pairs_success"]) / max(len(rows), 1), 1),
      },
      "details": rows,
  }
  out_json = args.out_dir / f"eval_phase2_{args.mask_mode}.json"
  out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
  print("\n==================================================================", flush=True)
  print(f"[PHASE 2 SUMMARY] {summary['overall']['success']}/{summary['overall']['total']} ({summary['overall']['rate_pct']}%)", flush=True)
  print(f"  Group A (container -> container immediate): {summary['group_A_immediate_retransfer']['success']}/{summary['group_A_immediate_retransfer']['total']} ({summary['group_A_immediate_retransfer']['rate_pct']}%)", flush=True)
  print(f"  Group B (container -> tabletop unload)    : {summary['group_B_unload_to_table']['success']}/{summary['group_B_unload_to_table']['total']} ({summary['group_B_unload_to_table']['rate_pct']}%)", flush=True)
  print("==================================================================", flush=True)


if __name__ == "__main__":
  main()

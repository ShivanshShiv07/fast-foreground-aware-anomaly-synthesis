import argparse
import os
import subprocess
import sys
from pathlib import Path


def _list_mvtec_jobs(data_root: Path):
    jobs = []
    for category_dir in sorted(data_root.iterdir()):
        if not category_dir.is_dir():
            continue
        if category_dir.name in ("btad", "__pycache__"):
            continue
        gt_dir = category_dir / "ground_truth"
        if not gt_dir.is_dir():
            continue
        if not (category_dir / "test").is_dir():
            continue
        for defect_dir in sorted(gt_dir.iterdir()):
            if not defect_dir.is_dir():
                continue
            if defect_dir.name in ("good", "ok"):
                continue
            jobs.append(
                {
                    "dataset": "mvtec",
                    "category": category_dir.name,
                    "defect": defect_dir.name,
                    "mask_dir": defect_dir,
                }
            )
    return jobs


def _list_btad_jobs(btad_root: Path):
    jobs = []
    if not btad_root.exists():
        return jobs
    for category_dir in sorted(btad_root.iterdir()):
        if not category_dir.is_dir():
            continue
        gt_dir = category_dir / "ground_truth"
        if not gt_dir.is_dir():
            continue
        for defect_dir in sorted(gt_dir.iterdir()):
            if not defect_dir.is_dir():
                continue
            jobs.append(
                {
                    "dataset": "btad",
                    "category": category_dir.name,
                    "defect": defect_dir.name,
                    "mask_dir": defect_dir,
                }
            )
    return jobs


def _build_command(job, args, resume_dir=None):
    config_path = args.config_mvtec if job["dataset"] == "mvtec" else args.config_btad
    log_folder = f'{job["dataset"]}_{job["category"]}_{job["defect"]}'

    cmd = [
        sys.executable,
        "libs/fast_anomaly_synthesis/main.py",
        "--actual_resume",
        args.ckpt,
        "--mvtec_path",
        str(job["mask_dir"]),
        "--log_folder",
        log_folder,
    ]

    if resume_dir:
        cmd += ["--resume", str(resume_dir)]
    else:
        cmd += ["--base", config_path, "-t"]

    if args.init_word:
        cmd += ["--init_word", args.init_word]
    else:
        if job["dataset"] == "btad":
            cmd += ["--init_word", "broken"]
        else:
            cmd += ["--init_word", job["defect"]]

    if args.gpus:
        cmd += [f"--lightning.trainer.gpus={args.gpus}"]
    if args.max_steps is not None:
        cmd += [f"--lightning.trainer.max_steps={args.max_steps}"]
    if args.batch_size is not None:
        cmd += [f"--data.params.batch_size={args.batch_size}"]
    if args.num_workers is not None:
        cmd += [f"--data.params.num_workers={args.num_workers}"]

    return cmd, log_folder


def _run_job(job, args, project_root: Path):
    logs_root = project_root / args.log_root
    log_folder = f'{job["dataset"]}_{job["category"]}_{job["defect"]}'
    resume_dir = logs_root / log_folder
    resume_ckpt = resume_dir / "checkpoints" / "last.ckpt"

    cmd, log_folder = _build_command(job, args, resume_dir if resume_ckpt.exists() else None)
    cmd_display = " ".join(cmd)
    print(f"\n=== {job['dataset']} | {job['category']} | {job['defect']} ===")
    print(cmd_display)
    if args.dry_run:
        return

    env = os.environ.copy()
    result = subprocess.run(cmd, cwd=str(project_root), env=env)
    if result.returncode != 0:
        raise RuntimeError(f"Training failed for {log_folder} (exit {result.returncode})")


def main():
    parser = argparse.ArgumentParser(description="Train FAST on all MVTec/BTAD defects sequentially.")
    parser.add_argument("--dataset", choices=["mvtec", "btad", "both"], default="both")
    parser.add_argument("--data_root", default="data", help="Root containing MVTec categories.")
    parser.add_argument("--btad_root", default="data/btad/BTech_Dataset_transformed", help="BTAD root directory.")
    parser.add_argument("--config_mvtec", default="libs/fast_anomaly_synthesis/configs/latent-diffusion/txt2img-1p4B-finetune-encoder-mvtec.yaml")
    parser.add_argument("--config_btad", default="libs/fast_anomaly_synthesis/configs/latent-diffusion/txt2img-1p4B-finetune-encoder+btad.yaml")
    parser.add_argument("--ckpt", default="libs/fast_anomaly_synthesis/pretrained_models/ldm_base.ckpt")
    parser.add_argument("--log_root", default="logs")
    parser.add_argument("--gpus", default="0,", help="GPU list string (Lightning format), e.g. '0,'")
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--init_word", default=None, help="Override init_word for all jobs.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of jobs (for testing).")
    parser.add_argument("--dry_run", action="store_true", help="Print commands without running.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    data_root = project_root / args.data_root
    btad_root = project_root / args.btad_root

    jobs = []
    if args.dataset in ("mvtec", "both"):
        if not data_root.exists():
            raise FileNotFoundError(f"MVTec data root not found: {data_root}")
        jobs.extend(_list_mvtec_jobs(data_root))
    if args.dataset in ("btad", "both"):
        if not btad_root.exists():
            raise FileNotFoundError(f"BTAD root not found: {btad_root}")
        jobs.extend(_list_btad_jobs(btad_root))

    if not jobs:
        raise RuntimeError("No training jobs found. Check dataset paths.")

    if args.limit is not None:
        jobs = jobs[: args.limit]

    print(f"Found {len(jobs)} training jobs.")
    for job in jobs:
        _run_job(job, args, project_root)


if __name__ == "__main__":
    main()

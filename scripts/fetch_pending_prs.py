"""Forecasts submitted to a hub in open pull requests that passed the hub's validation.

They are written apart from the hub's own files, to <output>/<dataset>/pending/, one
JSON per location with only the `forecasts` (and `peaks`) keys. Each forecast carries
`pending: {pr, url}`; the frontend overlays them on the merged data (a PR's forecast
replaces the merged one for the same date, target and model) and marks them.

Nothing here may break the build: every failure is logged and leaves no pending files.
"""

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from hubdata import connect_hub, connect_target_data
from hubdata.create_target_data_schema import TargetType

from helper import clean_nan_values, hubverse_df_preprocessor
from processors import (
    COVIDDataProcessor,
    FluMetrocastDataProcessor,
    FlusightDataProcessor,
    RSVDataProcessor,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pending_prs")

SCRIPT_LOCATION = Path(__file__).resolve().parent
LOCATIONS_DATA = pd.read_csv(SCRIPT_LOCATION / "locations.csv")

VALIDATION_CHECK = "validate-submission"
# model-output/<model_id>/<round_id>-<model_id>.<ext>
MODEL_OUTPUT_FILE = re.compile(r"^model-output/([^/]+)/(\d{4}-\d{2}-\d{2})-[^/]+\.(csv|parquet)$")

HUBS = {
    "flusight": {
        "repo": "cdcepi/FluSight-forecast-hub",
        "processor": FlusightDataProcessor,
        "directory": "flusight",
    },
    "rsv": {
        "repo": "CDCgov/rsv-forecast-hub",
        "processor": RSVDataProcessor,
        "directory": "rsvforecasthub",
    },
    "covid": {
        "repo": "CDCgov/covid19-forecast-hub",
        "processor": COVIDDataProcessor,
        "directory": "covid19forecasthub",
    },
    "metrocast": {
        "repo": "reichlab/flu-metrocast",
        "processor": FluMetrocastDataProcessor,
        "directory": "flumetrocast",
    },
}


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, **kwargs)


def list_validated_prs(repo: str, merged_since: str | None = None) -> list[dict]:
    """Open PRs that only add or change model output (and model metadata), whose
    validation passed, and with `merged_since`, those merged since then too: the
    site's merged data doesn't have them yet. Each is
    {number, url, sha, merged, files: [(path, model, round)]}."""
    fields = ["--limit", "200", "--json", "number,url,headRefOid,files,statusCheckRollup"]
    listed = [(pr, False) for pr in json.loads(
        run(["gh", "pr", "list", "--repo", repo, "--state", "open", *fields]).stdout
    )]
    if merged_since:
        listed += [(pr, True) for pr in json.loads(run([
            "gh", "pr", "list", "--repo", repo, "--state", "merged",
            "--search", f"merged:>={merged_since}", *fields,
        ]).stdout)]
    prs = []
    for pr, merged in listed:
        checks = {
            (check.get("name") or check.get("context")): (check.get("conclusion") or check.get("state"))
            for check in pr.get("statusCheckRollup") or []
        }
        if checks.get(VALIDATION_CHECK) != "SUCCESS":
            continue
        paths = [f["path"] for f in pr.get("files") or []]
        if not paths or not all(p.startswith(("model-output/", "model-metadata/")) for p in paths):
            continue
        files = [(p, m.group(1), m.group(2)) for p in paths if (m := MODEL_OUTPUT_FILE.match(p))]
        if files:
            prs.append({
                "number": pr["number"], "url": pr["url"], "sha": pr["headRefOid"],
                "merged": merged, "files": files,
            })
    return prs


def stage_pr_files(hub_path: Path, prs: list[dict], staging: Path) -> dict:
    """Copy each PR's model-output files into a scratch hub (the clone's hub-config,
    no other output). Returns {(model, round): {pr, url}}."""
    shutil.copytree(hub_path / "hub-config", staging / "hub-config")
    pending = {}
    # Oldest first, so a newer PR for the same file wins
    for pr in sorted(prs, key=lambda pr: pr["number"]):
        try:
            run(["git", "-C", str(hub_path), "fetch", "--quiet", "--depth", "1",
                 "origin", f"pull/{pr['number']}/head"])
            for path, model, round_id in pr["files"]:
                destination = staging / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                # Clear an older PR's file for the same model and round
                for other in destination.parent.glob(f"{round_id}-*"):
                    other.unlink()
                destination.write_bytes(run(["git", "-C", str(hub_path), "show", f"{pr['sha']}:{path}"]).stdout)
                pending[(model, round_id)] = {"pr": pr["number"], "url": pr["url"]}
                if pr["merged"]:
                    pending[(model, round_id)]["merged"] = True
        except subprocess.CalledProcessError as error:
            logger.warning("Skipping PR #%s: %s", pr["number"], error.stderr.decode(errors="replace").strip())
    return pending


def build_pending(hub_key: str, hub_path: Path, output_path: Path, merged_since: str | None = None) -> None:
    hub = HUBS[hub_key]
    destination = output_path / hub["directory"] / "pending"
    shutil.rmtree(destination, ignore_errors=True)

    prs = list_validated_prs(hub["repo"], merged_since)
    logger.info("%s: %d PR(s) with validated model output", hub_key, len(prs))
    if not prs:
        return

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        pending = stage_pr_files(hub_path, prs, staging)
        if not pending:
            return

        connection = connect_hub(staging)
        raw = connection.to_table().to_pandas()
        if raw.empty:
            return
        df = clean_nan_values(hubverse_df_preprocessor(raw, filter_nowcasts=False, tasks=connection.tasks))
        if df.empty:
            return

    target_data = clean_nan_values(
        connect_target_data(hub_path=str(hub_path), target_type=TargetType.TIME_SERIES).to_table().to_pandas()
    )
    if hub_key == "metrocast":
        locations = clean_nan_values(pd.read_csv(hub_path / "auxiliary-data" / "locations.csv"))
    else:
        locations = LOCATIONS_DATA
    processor = hub["processor"](data=df, locations_data=locations, target_data=target_data)

    by_model = {}
    for (model, _), info in sorted(pending.items()):
        by_model[model] = info

    written = 0
    destination.mkdir(parents=True, exist_ok=True)
    for filename, payload in processor.output_dict.items():
        if filename == "metadata.json" or not payload.get("forecasts"):
            continue
        for section in ("forecasts", "peaks"):
            for date, targets in (payload.get(section) or {}).items():
                for models in targets.values():
                    for model, forecast in models.items():
                        forecast["pending"] = pending.get((model, date)) or by_model.get(model)
        contents = {key: payload[key] for key in ("forecasts", "peaks") if payload.get(key)}
        (destination / filename).write_text(json.dumps(contents, separators=(",", ":")))
        written += 1

    summary = {
        "last_updated": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pull_requests": [
            {"pr": pr["number"], "url": pr["url"], "merged": pr["merged"],
             "models": sorted({m for _, m, _ in pr["files"]})}
            for pr in prs
        ],
    }
    (destination / "index.json").write_text(json.dumps(summary, separators=(",", ":")))
    logger.info("%s: wrote %d location file(s) from %d PR(s)", hub_key, written, len(prs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecasts from open hub PRs that passed validation.")
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--flusight-hub-path")
    parser.add_argument("--rsv-hub-path")
    parser.add_argument("--covid-hub-path")
    parser.add_argument("--flu-metrocast-hub-path")
    parser.add_argument("--merged-since",
                        help="Also PRs merged since this time (ISO 8601): when the merged data "
                             "being served was cloned, so a PR merged after it doesn't vanish.")
    args = parser.parse_args()

    hub_paths = {
        "flusight": args.flusight_hub_path,
        "rsv": args.rsv_hub_path,
        "covid": args.covid_hub_path,
        "metrocast": args.flu_metrocast_hub_path,
    }
    failed = False
    for hub_key, hub_path in hub_paths.items():
        if not hub_path:
            continue
        try:
            build_pending(hub_key, Path(hub_path), Path(args.output_path), args.merged_since)
        except Exception:  # one hub's trouble must not cost the others
            failed = True
            logger.exception("%s: no pending forecasts this run", hub_key)
            shutil.rmtree(Path(args.output_path) / HUBS[hub_key]["directory"] / "pending", ignore_errors=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

"""What a build has to redo.

Compares what the live site was built from (the build-state the last successful deploy
saved) with where each source is now: every hub's latest commit, the update time of the
CDC datasets, the hubs' open pull requests, and this repository's code. Only what changed
is rebuilt; the rest is taken from that site. A full build redoes everything.

Standard library only (and the gh CLI), so it runs before any dependency is installed.
Writes the current state to --state, and the plan to $GITHUB_OUTPUT when set.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

# dataset: (hub repo, process_RespiLens_data.py flag, output folder)
HUBS = {
    "flusight": ("cdcepi/FluSight-forecast-hub", "--flusight-hub-path", "flusight"),
    "rsv": ("CDCgov/rsv-forecast-hub", "--rsv-hub-path", "rsvforecasthub"),
    "covid": ("CDCgov/covid19-forecast-hub", "--covid-hub-path", "covid19forecasthub"),
    "metrocast": ("reichlab/flu-metrocast", "--flu-metrocast-hub-path", "flumetrocast"),
}
# dataset: (data.cdc.gov datasets it reads, flag, output folder)
CDC = {
    "nhsn": (["ua7e-t2fy", "mpgq-jmmr"], "--NHSN", "nhsn"),
    "nssp": (["rdmq-nq56"], "--NSSP", "nssp"),
}
STATE_ARTIFACT = "build-state"
VALIDATION_CHECK = "validate-submission"


def run(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def hub_version(repo: str) -> str | None:
    try:
        return run("git", "ls-remote", f"https://github.com/{repo}.git", "HEAD").split()[0]
    except (subprocess.CalledProcessError, IndexError):
        return None


def cdc_version(datasets: list[str]) -> str | None:
    """The datasets' last update times (rowsUpdatedAt in the data.cdc.gov metadata)."""
    try:
        stamps = []
        for dataset in datasets:
            with urllib.request.urlopen(f"https://data.cdc.gov/api/views/{dataset}.json", timeout=30) as response:
                stamps.append(f"{dataset}:{json.load(response)['rowsUpdatedAt']}")
        return " ".join(stamps)
    except Exception as error:  # unknown means rebuild
        print(f"Could not read the update time of {datasets}: {error}", file=sys.stderr)
        return None


def pull_requests_version() -> str | None:
    """Each open hub PR's head commit and validation state."""
    jq = (f'.[] | "\\(.number) \\(.headRefOid) \\([.statusCheckRollup[]? | select((.name // .context) == '
          f'"{VALIDATION_CHECK}") | (.conclusion // .state)] | join(","))"')
    try:
        rows = [
            f"{repo} {run('gh', 'pr', 'list', '--repo', repo, '--state', 'open', '--limit', '200', '--json', 'number,headRefOid,statusCheckRollup', '--jq', jq)}"
            for repo, _, _ in HUBS.values()
        ]
    except subprocess.CalledProcessError as error:
        print(f"Could not list the hubs' PRs: {error.stderr}", file=sys.stderr)
        return None
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()[:32]


def current_state() -> dict:
    sources = {dataset: hub_version(repo) for dataset, (repo, _, _) in HUBS.items()}
    sources |= {dataset: cdc_version(datasets) for dataset, (datasets, _, _) in CDC.items()}
    return {
        "code": {folder: run("git", "rev-parse", f"HEAD:{folder}") for folder in ("scripts", "app")},
        "sources": sources,
        "pull_requests": pull_requests_version(),
    }


def previous_build(repository: str) -> tuple[str, dict] | tuple[None, None]:
    """The run behind the live site: the latest successful run that saved a build state."""
    try:
        artifacts = json.loads(run("gh", "api", f"repos/{repository}/actions/artifacts?name={STATE_ARTIFACT}&per_page=20"))
        for artifact in artifacts.get("artifacts", []):
            run_id = str(artifact["workflow_run"]["id"])
            if artifact["expired"] or run("gh", "api", f"repos/{repository}/actions/runs/{run_id}",
                                          "--jq", ".conclusion") != "success":
                continue
            with tempfile.TemporaryDirectory() as tmp:
                run("gh", "run", "download", run_id, "--repo", repository, "--name", STATE_ARTIFACT, "--dir", tmp)
                return run_id, json.loads((Path(tmp) / "build-state.json").read_text())
    except (subprocess.CalledProcessError, json.JSONDecodeError, KeyError, FileNotFoundError) as error:
        print(f"No previous build to start from: {error}", file=sys.stderr)
    return None, None


def plan(state: dict, previous: dict | None, full: bool) -> dict:
    if previous is None:
        reason = "no previous build"
    elif state["code"]["scripts"] != previous["code"]["scripts"]:
        reason = "the data scripts changed"
    else:
        reason = "nightly or requested" if full else None
    full = reason is not None

    def changed(version, before):
        return full or version is None or version != before

    before = (previous or {}).get("sources", {})
    rebuild = [dataset for dataset, version in state["sources"].items() if changed(version, before.get(dataset))]
    website = changed(state["code"]["app"], (previous or {}).get("code", {}).get("app"))
    pull_requests = changed(state["pull_requests"], (previous or {}).get("pull_requests"))
    return {
        "full": full,
        "reason": reason or "",
        "rebuild": rebuild,
        "website": website,
        "pull_requests": pull_requests,
        "deploy": bool(rebuild) or website or pull_requests,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--full", default="false", help="true to rebuild everything")
    parser.add_argument("--state", required=True, help="Where to write the current state")
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY"))
    args = parser.parse_args()

    state = current_state()
    Path(args.state).write_text(json.dumps(state, indent=2))
    base_run, previous = previous_build(args.repository) if args.repository else (None, None)
    decided = plan(state, previous, args.full == "true")

    rebuild = decided["rebuild"]
    hubs = [dataset for dataset in HUBS if dataset in rebuild]
    outputs = {
        "deploy": str(decided["deploy"]).lower(),
        "website": str(decided["website"]).lower(),
        "base_run": "" if decided["full"] else base_run,
        "rebuild": " ".join(rebuild),
        # Hubs to clone whole (rebuilt) or only their config, data and metadata
        "clone_whole": " ".join(HUBS[d][0] for d in hubs),
        "clone_light": " ".join(HUBS[d][0] for d in HUBS if d not in hubs),
        # Hub clones are in the working directory (hubdata wants absolute paths)
        "process_args": " ".join(
            [f"{HUBS[d][1]} {Path.cwd() / HUBS[d][0].split('/')[1]}" for d in hubs]
            + [CDC[d][1] for d in CDC if d in rebuild]
        ),
        # Folders of the previous site that the rebuild replaces
        "stale_dirs": " ".join(
            [f"{HUBS[d][2]} forecastchecker/{HUBS[d][2]}" for d in hubs] + [CDC[d][2] for d in CDC if d in rebuild]
        ),
    }

    summary = [
        f"**{'Full build' if decided['full'] else 'Update'}**"
        + (f" ({decided['reason']})" if decided["reason"] else f" from run {base_run}"),
        "",
        "| Source | Version | Redone |",
        "|---|---|---|",
        *[f"| {dataset} | `{version}` | {'yes' if dataset in rebuild else ''} |"
          for dataset, version in state["sources"].items()],
        f"| open PRs | `{state['pull_requests']}` | {'yes' if decided['deploy'] else ''} |",
        f"| website | `{state['code']['app']}` | {'yes' if decided['website'] else ''} |",
        "",
        "Deploying." if decided["deploy"] else "Nothing changed: not deploying.",
    ]
    print("\n".join(summary))
    for key, value in outputs.items():
        print(f"{key}={value}")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("\n".join(summary) + "\n")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.writelines(f"{key}={value}\n" for key, value in outputs.items())


if __name__ == "__main__":
    main()

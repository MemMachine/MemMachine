# /// script
# requires-python = ">=3.10"
# dependencies = ["memmachine-client"]
# ///
"""Create a project on a MemMachine server, if it does not exist."""

import argparse

from memmachine_client import MemMachineClient

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base_url", help="for example http://localhost:8080")
parser.add_argument("org_id")
parser.add_argument("project_id")
args = parser.parse_args()

with MemMachineClient(base_url=args.base_url) as client:
    project = client.get_or_create_project(args.org_id, args.project_id)
    print(f"Project {project.org_id}/{project.project_id} exists.")

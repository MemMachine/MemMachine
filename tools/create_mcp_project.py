"""
Create the project that a standalone MCP server uses.

Takes the environment variables of the MCP server: MEMORY_CONFIG, and
MM_USER_ID, MM_ORG_ID, and MM_PROJ_ID where they are set.
"""

import asyncio

from memmachine_common.api.spec import CreateProjectSpec
from memmachine_server.server.api_v2.mcp import Params, initialize_resource
from memmachine_server.server.api_v2.router import create_project


async def main() -> None:
    ids = Params()
    spec = CreateProjectSpec(org_id=ids.org_id, project_id=ids.proj_id)
    mem_machine = await initialize_resource()
    await mem_machine.start()
    try:
        await create_project(spec, mem_machine)
        print(f"Project {spec.org_id}/{spec.project_id} exists.")
    finally:
        await mem_machine.stop()


asyncio.run(main())

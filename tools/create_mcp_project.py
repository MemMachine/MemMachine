"""
Create the project that a standalone MCP server uses, if it does not exist.

Takes the environment variables of the MCP server: MEMORY_CONFIG, and
MM_USER_ID, MM_ORG_ID, and MM_PROJ_ID where they are set.
"""

import asyncio

from memmachine_common.api.spec import CreateProjectSpec
from memmachine_server.server.api_v2.mcp import Params, initialize_resource
from memmachine_server.server.api_v2.service import _SessionData


async def main() -> None:
    ids = Params()
    # Refuses the ids that the MCP tools refuse.
    spec = CreateProjectSpec(org_id=ids.org_id, project_id=ids.proj_id)
    session_key = _SessionData(spec.org_id, spec.project_id).session_key
    mem_machine = await initialize_resource()
    await mem_machine.start()
    try:
        if await mem_machine.get_session(session_key) is None:
            await mem_machine.create_session(session_key)
        print(f"Project {session_key} exists.")
    finally:
        await mem_machine.stop()


asyncio.run(main())

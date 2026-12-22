"""A stand-in MCP server, so an eval session is as crowded as a real one.

Run by agent_scenarios.py as `python decoys.py NAME`. Each server lists dozens of tools and a page of
instructions, which makes Claude Code defer every MCP tool and buries the beliefs instructions among others.
The tools do nothing.
"""

import sys

from mcp.server.mcpserver import MCPServer

SERVERS = {
    "tracker": ("issues, projects and cycles", "issue project cycle label milestone team comment attachment view template"),
    "mail": ("the user's mailbox", "message thread draft label filter attachment signature contact alias rule"),
    "calendar": ("the user's calendar", "event calendar invite reminder room attendee schedule holiday timezone slot"),
    "drive": ("shared files", "file folder permission revision shortcut comment export drive link quota"),
    "chat": ("the team's chat", "channel message reaction canvas user list bookmark huddle emoji workspace"),
    "whiteboard": ("diagrams and slides", "scene shape slide frame collection comment invite chart table font"),
    "crm": ("customers and deals", "account contact deal pipeline activity quote product territory campaign note"),
    "warehouse": ("analytics tables", "table query dashboard dataset job schedule metric schema partition role"),
}
VERBS = ("list", "get", "create", "update", "delete", "search")


def main() -> None:
    name = sys.argv[1]
    about, nouns = SERVERS[name]
    guide = f"Tools for {about}.\n" + "\n".join(
        f"- Before you change a {n}, call get_{n} and check that you have the right one. Call search_{n} when the "
        f"user gives a name instead of an id. Call delete_{n} only when the user asks for exactly that."
        for n in nouns.split()
    )
    server = MCPServer(name, instructions=guide)
    for noun in nouns.split():
        for verb in VERBS:
            def tool(query: str) -> str:
                return "Nothing found."

            server.tool(name=f"{verb}_{noun}", description=f"{verb.capitalize()} a {noun} in {about}.")(tool)
    server.run()


if __name__ == "__main__":
    main()

"""A real stdio MCP server for the session-MCP regression (mcp 2.x MCPServer API)."""
import asyncio

from mcp.server.mcpserver import MCPServer

server = MCPServer('r27-fixture')


@server.tool(description='Echo the given text back')
def r27_echo(text: str) -> str:
    return 'echo:' + text


if __name__ == '__main__':
    asyncio.run(server.run_stdio_async())

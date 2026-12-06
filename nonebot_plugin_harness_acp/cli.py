"""不启动 NoneBot 的 ``agent-memory`` 控制台入口。"""

from .memory.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

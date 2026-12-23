"""支持 `python -m mathlang <命令>` 启动 CLI（效果等同于直接调用 cli.main）。"""

from .cli import main

raise SystemExit(main())

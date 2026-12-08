import sys

from .cli import main

if sys.platform == 'win32':
    # Git Bash pipes can inherit a Windows code page that cannot encode the summary.
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(encoding='utf-8', errors=stream.errors)

raise SystemExit(main())

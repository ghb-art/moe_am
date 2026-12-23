"""The current dual-model campaign accepts WildChat only. Default is read-only."""
import sys

if len(sys.argv)>1 and sys.argv[1]=='legacy':
    sys.argv.pop(1)
    if len(sys.argv)<2 or sys.argv[1] not in {'status','analyze'}:
        raise SystemExit('Legacy entry supports historical status/analyze only')
    from .pipeline import main
else:
    from .wc_queue import main
main()

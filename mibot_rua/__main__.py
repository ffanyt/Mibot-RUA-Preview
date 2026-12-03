"""One command line for the harness: python -m mibot_rua <command> [arguments]. Development only.

  check-config, video, import-video, develop,   one task's exploration, as python -m mibot_rua.run <command>
  curate, evaluate, episode, stop
  general <sources|extract|curate|review|snapshot|status>   as python -m mibot_rua.general_campaign
  pipeline <explore|general|package|all|status|stop>        as python -m mibot_rua.pipeline
  freeze, probe, smoke, report                              as python -m mibot_rua.<command>

Each command takes the arguments of the module it names; `python -m mibot_rua <command> --help` lists them.
"""
import importlib
import sys

RUN_COMMANDS = ('check-config', 'video', 'import-video', 'develop', 'curate', 'evaluate', 'episode', 'stop')
MODULES = {'general': 'mibot_rua.general_campaign', 'pipeline': 'mibot_rua.pipeline', 'freeze': 'mibot_rua.freeze',
           'probe': 'mibot_rua.probe', 'smoke': 'mibot_rua.smoke', 'report': 'mibot_rua.report'}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0 if argv else 2
    if argv[0] in RUN_COMMANDS:
        return importlib.import_module('mibot_rua.run').main(argv)
    if argv[0] in MODULES:
        return importlib.import_module(MODULES[argv[0]]).main(argv[1:])
    print(f'unknown command {argv[0]!r}\n\n{__doc__}', file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main())

import sys
from .cli import main as run

def main(argv=None):
    return run(['train', *(sys.argv[1:] if argv is None else argv)])

if __name__ == '__main__':
    raise SystemExit(main())

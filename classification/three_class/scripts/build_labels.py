from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osteocls.labels import build_labels

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build minimal class CSVs from reviewed report workbooks.')
    parser.add_argument('--sources', nargs='+', required=True)
    parser.add_argument('--output', default='labels')
    args = parser.parse_args()
    print(json.dumps(build_labels(args.sources, args.output), ensure_ascii=False, indent=2))

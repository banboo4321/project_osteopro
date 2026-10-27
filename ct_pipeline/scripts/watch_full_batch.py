"""Observe the active authorized batch and keep Windows awake during this run."""
from datetime import datetime, timezone
import ctypes
import json
import os
import sys
from pathlib import Path
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / '全量处理中间结果_26年1-4月pdf6' / '批处理状态.json'
if len(sys.argv)>1:
    STATUS=Path(sys.argv[1]).resolve()
awake = False
try:
    if os.name == 'nt':
        # Temporary request bound to this observer thread; never changes a power plan.
        awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    while True:
        state = json.loads(STATUS.read_text(encoding='utf-8-sig'))
        case = state.get('current_case')
        stage = state.get('current_stage')
        log = STATUS.parent / '批处理日志' / (str(case) + '.log')
        if case and log.exists():
            lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
            stage = lines[-1] if lines else stage
        process_alive = psutil.pid_exists(state['pid'])
        rss = 0
        if process_alive:
            try:
                parent = psutil.Process(state['pid'])
                for process in [parent] + parent.children(recursive=True):
                    try:
                        rss += process.memory_info().rss
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
        elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(state['started_utc'])).total_seconds()
        info = {'state':state['state'],'finished':len(state['results'])+len(state.get('previously_completed_cases',[])),'total':state['total_cases'],
                'npy':state['upload_npy_count'],'GB':round(state['upload_bytes']/1e9,3),
                'current':case,'stage':stage,'elapsed_minutes':round(elapsed/60,1),
                'process_tree_RSS_GiB':round(rss/2**30,2),'process_alive':process_alive,
                'temporary_keep_awake':awake,
                'failures':[r for r in state['results'] if r['state']!='verified_and_exported']}
        print(json.dumps(info,ensure_ascii=False),flush=True)
        if state['state'] not in ['running','waiting_for_available_memory'] or not process_alive:
            break
        time.sleep(30)
finally:
    if awake:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

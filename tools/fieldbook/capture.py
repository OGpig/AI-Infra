"""RK3576-only probe for the existing resident-vs-rk8 deployment. No pip dependencies."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import shlex
import subprocess
import tempfile
import time

DEFAULT = Path('/userdata/ai-infra/research/resident-vs-rk8')
CLOCK = time.monotonic_ns
DISK = Path('/sys/block/mmcblk0/mmcblk0p8/stat')
LOAD = Path('/sys/kernel/debug/rknpu/load')
FREQ = Path('/sys/class/devfreq/27700000.npu/cur_freq')


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ''


def disk_sectors():
    fields = read(DISK).split()
    return int(fields[2]) if len(fields) >= 3 else None


def stat_fields(path):
    # The final ')' terminates comm, which may contain spaces or parentheses.
    return path.read_text().rsplit(')', 1)[1].split()


def snapshot(pid):
    start = CLOCK()
    root = Path('/proc') / str(pid)
    stat = stat_fields(root / 'stat')
    status = dict(line.split(':', 1) for line in read(root/'status').splitlines() if ':' in line)
    if 'VmRSS' not in status:
        return None
    thread_states = []
    for task in sorted((root/'task').iterdir()):
        try:
            s = stat_fields(task / 'stat')
            thread_states.append([int(task.name), s[0], int(s[36]), int(s[11])+int(s[12]),
                                  read(task/'wchan') if s[0] != 'R' else ''])
        except (OSError, IndexError):
            continue
    loads = list(map(int, re.findall(r'(\d+)\s*%', read(LOAD))))
    hz = read(FREQ)
    sectors = disk_sectors()
    return dict(ns=start, span_ns=CLOCK()-start, state=stat[0], minflt=int(stat[7]),
                majflt=int(stat[9]), ticks=int(stat[11])+int(stat[12]),
                allowed=status.get('Cpus_allowed_list','').strip(),
                rss_kib=int(status['VmRSS'].split()[0]), locked_kib=int(status['VmLck'].split()[0]),
                file_kib=int(status['RssFile'].split()[0]), anon_kib=int(status['RssAnon'].split()[0]),
                shm_kib=int(status['RssShmem'].split()[0]), threads=thread_states,
                npu=loads if len(loads)==2 else None, hz=int(hz) if hz.isdigit() else None,
                sectors=sectors)


def command(root, engine):
    ids = json.loads((root/'../int8-mixed/cases.json').read_bytes())['long']
    assert len(ids) == 103
    csv = ','.join(map(str, ids))
    if engine == 'rk8':
        return ['./rk', '../../models/qwen2.5-0.5b_w8a8.rkllm', csv, '24']
    return ('taskset -c 4-7 ./infer ../../models/Qwen2.5-0.5B-Instruct --steps 24 '
            '--pack ../int8-mixed/w60.pack --bits 8 --mode npu-all --kbatch 64 --head-threads 4 '
            '--drop-pack-pages --reuse-workers --split-cores --threads 4 --decode-m1 '
            '--kv-mode gqa+neon+head+paged --attention-threads 2 --attention npu-resident --ids').split()+[csv]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New file. Never overwrites an existing capture.')
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--engine', choices=('resident', 'rk8'), default='resident')
    parser.add_argument('--mode', choices=('sample', 'trace', 'plain'), default='sample')
    parser.add_argument('--ms', type=int, default=50)
    args = parser.parse_args()
    if args.ms < 10:
        parser.error('use an interval of at least 10 ms')
    root = args.root.resolve()
    cmd = command(root, args.engine)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('OMP_', 'GOMP_'))}
    overrides = {'INT8_EVAL':'1', 'EVAL_RK_CONTEXT':'512'}
    env.update(overrides)
    samples = []
    trace = args.output.resolve().with_suffix('.strace')
    if args.mode == 'trace':
        if trace.exists() or args.output.resolve() == trace:
            raise FileExistsError(trace)
        cmd = ['strace','-f','-c','-w','-e',
               'trace=ioctl,futex,mmap,munmap,madvise,mlock,read,pread64,openat,clone,clone3,sched_setaffinity',
               '-o',str(trace)] + cmd
    print(shlex.join(cmd), flush=True)
    with args.output.open('x', encoding='utf-8') as out, tempfile.TemporaryFile() as log:
        before = disk_sectors()
        launch = CLOCK()
        with subprocess.Popen(cmd, cwd=root, env=env, stdout=log, stderr=log) as proc:
            print('pid', proc.pid, flush=True)
            if args.mode == 'sample':
                while proc.poll() is None:
                    try:
                        sample = snapshot(proc.pid)
                        if sample:
                            samples.append(sample)
                    except (OSError, IndexError):
                        pass
                    time.sleep(args.ms/1000)
        end = CLOCK()
        after = disk_sectors()
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        log.seek(0)
        lines = log.read().decode('utf-8', 'replace').replace('\r','\n')
        marks = [[key,int(ns),float(cpu),int(rss)] for key,ns,cpu,rss in
                 re.findall(r'^EVAL (\S+) (\d+) ([0-9.]+) (\d+)',lines,re.M)]
        meta = [s for s in lines.splitlines() if s.startswith(
            ('KV_STATS ', 'NATIVE_KV ', 'ATTN_NPU ', 'RK_RESULT ', '[prefetch]', '[qwen_cpu] warmup done:',
             '[qwen_cpu] topk ->', 'BACKBONE ', 'KV_MODE '))]
        record = dict(mode=args.mode, engine=args.engine, pid=proc.pid, root=str(root), command=shlex.join(cmd),
                      overrides=overrides, rc=proc.returncode, kernel=os.uname().release, clk_tck=os.sysconf('SC_CLK_TCK'),
                      interval_ms=args.ms if args.mode=='sample' else None, launch=launch, end=end, marks=marks,
                      sectors_before=before, sectors_after=after, children={k:getattr(usage,k) for k in
                      ['ru_minflt','ru_majflt','ru_inblock','ru_oublock','ru_nvcsw','ru_nivcsw','ru_maxrss']},
                      samples=samples, meta=meta)
        json.dump(record, out, separators=(',',':'), ensure_ascii=False)
        out.write('\n')
    if proc.returncode or len(marks)!=26 or [m[0] for m in marks[:2]]!=['main','ready']:
        raise RuntimeError(lines[-1400:])
    print('ready -> first ms', (marks[2][1]-marks[1][1])/1e6, 'TPOT ms', (marks[-1][1]-marks[2][1])/23e6)


if __name__ == '__main__':
    main()

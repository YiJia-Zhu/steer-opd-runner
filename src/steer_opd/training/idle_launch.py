"""Admit the complete GPU allocation for one training job."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from steer_opd.resumable_core import ROOT,atomic_json,read_json
from steer_opd.experiment_runtime import child_environment
from steer_opd.training.process_cleanup import cleanup_api
from steer_opd.training.telemetry import event,phase
from steer_opd.training.paths import training_path
from steer_opd.training.verl_plan import gpu_ids


class IdleStreak:
    def __init__(self, seconds):
        self.seconds = seconds
        self.devices = ()
        self.started = None
        self.last_poll = None

    def observe(self, devices, now):
        stale = self.last_poll is not None and now - self.last_poll > 15
        if not devices or devices != self.devices or stale:
            self.started = now if devices else None
        self.devices = devices
        self.last_poll = now
        elapsed = now - self.started if self.started is not None else 0
        return elapsed, bool(devices) and (self.seconds == 0 or elapsed > self.seconds)


def snapshot_with_timeout(api, seconds):
    def expired(signum, frame):
        raise TimeoutError('nvidia-smi did not finish the GPU observation')

    handler = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(seconds, 0.001))
    try:
        return api.snapshot()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-ids',required=True);parser.add_argument('--run-dir',required=True)
    parser.add_argument('--teacher-gpu',type=int)
    parser.add_argument('--wait-seconds',type=int,default=3600)
    parser.add_argument('--idle-seconds', type=int, default=0,
                        help='Require the same complete idle GPU pool for more than this many seconds')
    parser.add_argument('--space-gib', type=int, default=0, help='Recheck training output capacity at admission')
    parser.add_argument('command',nargs=argparse.REMAINDER);args=parser.parse_args()
    students=gpu_ids(args.gpu_ids)
    dedicated=args.teacher_gpu is not None
    if len(students) not in ((2, 4) if dedicated else (1, 2, 4)):
        raise ValueError('Use one, two or four shared GPUs, or two or four student GPUs with a dedicated teacher')
    pool=list(gpu_ids((args.teacher_gpu,*students)) if dedicated else students)
    command=args.command[1:] if args.command[:1]==['--'] else args.command
    if not command:raise ValueError('Missing training command')
    if min(args.idle_seconds, args.wait_seconds, args.space_gib) < 0:
        parser.error('Waiting, idle duration, and output capacity must be nonnegative')
    folder=training_path(args.run_dir)
    folder.mkdir(parents=True,exist_ok=True);record_path=folder/'process.json'
    if record_path.exists():raise FileExistsError('Use a new immutable run identity')
    api=cleanup_api();queued_at=time.monotonic();deadline=queued_at+args.wait_seconds;child=None;birth=None
    streak = IdleStreak(args.idle_seconds)
    run_root=folder.parent.parent if folder.parent.name=='shared_gpu_admission' else folder.parent
    logs=run_root/'logs';log=None
    def interrupted(signum,frame):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupted)
    try:
        queue_phase={1:'queue_for_one_idle_gpu',2:'queue_for_two_idle_gpus',3:'queue_for_three_idle_gpus',4:'queue_for_four_idle_gpus',
                     5:'queue_for_five_idle_gpus'}[len(pool)]
        with phase(logs,queue_phase,gpu_ids=pool):
            while True:
                with (ROOT/'.runtime/gpu_admission.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    lease_path=ROOT/'.runtime/gpu_leases.json'
                    leases=read_json(lease_path) if lease_path.exists() else []
                    leases=[l for l in leases if l['start_ticks'] is not None and api.process_ticks(l['pid'])==l['start_ticks']]
                    try:
                        if args.idle_seconds:
                            first = snapshot_with_timeout(api, min(5, deadline-time.monotonic()))
                            time.sleep(min(2, max(0, deadline-time.monotonic())))
                            second = snapshot_with_timeout(api, min(5, deadline-time.monotonic()))
                        else:
                            first=api.snapshot();time.sleep(2);second=api.snapshot()
                        selected=api.select_idle(first,second,{u for l in leases for u in l['uuids']},len(pool),pool)
                    except (OSError, subprocess.SubprocessError) as exc:
                        if not args.idle_seconds:
                            raise
                        print(f'GPU observation failed; restarting the idle timer: {exc}', flush=True)
                        selected = []
                    now = time.monotonic()
                    devices = tuple(g['uuid'] for g in selected) if len(selected) == len(pool) else ()
                    idle_seconds, ready = streak.observe(devices, now)
                    if args.idle_seconds:
                        atomic_json(folder/'queue.json', {
                            'gpu_ids': pool, 'idle_gpu_ids': [gpu['index'] for gpu in selected],
                            'idle_seconds': idle_seconds, 'required_idle_seconds': args.idle_seconds,
                            'wait_seconds_remaining': max(0, deadline - now),
                            'status': ('timeout' if now >= deadline else 'ready' if ready else 'waiting'),
                        })
                    if ready and (not args.idle_seconds or now < deadline):
                        if args.space_gib:
                            from steer_opd.training.storage import require_training_space
                            require_training_space(run_root, args.space_gib * 1024**3)
                        if args.idle_seconds and time.monotonic() >= deadline:
                            progress = read_json(folder/'queue.json')
                            atomic_json(folder/'queue.json', {**progress, 'status':'timeout', 'wait_seconds_remaining':0})
                            raise TimeoutError(f'The GPU wait budget expired for {pool}')
                        student_gpus=selected[1:] if dedicated else selected
                        record={'gpus':selected,'before':[first,second],'command':command,'cwd':str(ROOT),
                                'supervisor_pid':os.getpid(),'scope':'one user-authorized training job',
                                'queue_wait_seconds':now-queued_at, 'idle_seconds':idle_seconds}
                        if dedicated:
                            record.update(teacher_gpu=selected[0],student_gpus=student_gpus)
                        log=(logs/'console.log').open('ab')
                        record['log_offsets']={'console.log':os.fstat(log.fileno()).st_size,
                                               'training_events.jsonl':(logs/'training_events.jsonl').stat().st_size}
                        record['rollout_token_trace_enabled']=os.environ.get('STEER_OPD_TRACE_ROLLOUT_TOKENS')=='1'
                        atomic_json(record_path,record)
                        env=child_environment(sys.executable)
                        env.update(CUDA_VISIBLE_DEVICES=','.join(g['uuid'] for g in student_gpus),
                                   STEER_OPD_GPU_ADMISSION=str(record_path))
                        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        birth=api.process_ticks(child.pid)
                        record.update(pid=child.pid,start_ticks=birth);atomic_json(record_path,record)
                        leases.append({'pid':child.pid,'start_ticks':birth,'uuids':[g['uuid'] for g in selected]})
                        atomic_json(lease_path,leases)
                        break
                if time.monotonic()>=deadline:raise TimeoutError(f'The specified GPU pool {pool} stayed busy')
                time.sleep(min(5, max(0, deadline - time.monotonic())))
        event(logs,'admitted',pid_child=child.pid,gpus=selected)
        code=child.wait();event(logs,'child_exit',exit_code=code)
        atomic_json(folder/'exit.json',{'exit_code':code,'pid':child.pid,'start_ticks':birth})
        if code:
            try:
                from steer_opd.training.failure_report import save_failure_report
                save_failure_report(folder,logs,record,code)
            except Exception as error:
                print(f'Could not save training failure report in {folder}: {error}',file=sys.stderr,flush=True)
            raise SystemExit(code)
    finally:
        if child is not None:api.stop_owned_group(child,birth)
        if log:log.close()


if __name__=='__main__':main()

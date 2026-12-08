"""Prepare/check a VERL recipe; training requires --run and a matching GPU receipt."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from importlib.util import find_spec

from steer_opd.resumable_core import ROOT, atomic_json, digest, read_json
from steer_opd.training.config import TrainingLossConfig
from steer_opd.training.rollout_logprobs import SOURCE as STUDENT_LOGPROB_SOURCE
from steer_opd.training.verl_plan import (DEDICATED_GPU_PROFILES,MIXED_GPU_PROFILES,SHARED_GPU_MODE,SINGLE_GPU_PROFILE,
    VERL_ARCHIVE_SHA256,VERL_REVISION,VERL_SOURCE,VerlSettings,build_verl_plan,gpu_ids,verl_overrides)


def bootstrap_source():
    parent=ROOT/'.runtime/verl_training';parent.mkdir(parents=True,exist_ok=True)
    archive=parent/(VERL_REVISION+'.tar.gz')
    if not archive.exists():
        with urllib.request.urlopen('https://codeload.github.com/volcengine/verl/tar.gz/'+VERL_REVISION,timeout=60) as response:
            data=response.read()
        if hashlib.sha256(data).hexdigest()!=VERL_ARCHIVE_SHA256:raise ValueError('VERL source archive checksum changed')
        archive.write_bytes(data)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=VERL_ARCHIVE_SHA256:raise ValueError('Pinned VERL archive changed')
    target=ROOT/VERL_SOURCE
    if not target.exists():
        with tarfile.open(archive) as tar:tar.extractall(parent,filter='data')
    return target


def activate_verl():
    source=ROOT/VERL_SOURCE
    if not source.is_dir():raise FileNotFoundError('Prepare pinned VERL source with --bootstrap-source')
    archive=ROOT/'.runtime/verl_training'/(VERL_REVISION+'.tar.gz')
    if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest()!=VERL_ARCHIVE_SHA256:
        raise ValueError('Pinned VERL archive is missing or changed')
    # Verify actual extracted source, not only the archive's label.
    with tarfile.open(archive) as tar:
        for item in tar.getmembers():
            if item.isfile() and (item.name.endswith(('.py','.yaml')) or item.name.endswith('/version/version')):
                expected=tar.extractfile(item).read()
                actual=source.parent/item.name
                if not actual.is_file() or actual.read_bytes()!=expected:raise ValueError(f'Pinned VERL source changed: {item.name}')
    sys.path.insert(0,str(source))
    os.environ['PYTHONPATH']=os.pathsep.join([str(source),str(ROOT/'src'),os.environ.get('PYTHONPATH','')])
    return source


def compose_verl(plan):
    activate_verl()
    from hydra import compose,initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(ROOT/VERL_SOURCE/'verl/trainer/config'),version_base=None):
        config=compose(config_name='ppo_trainer',overrides=['model_engine=dp'])
    for key,value in verl_overrides(plan).items():OmegaConf.update(config,key,value,merge=False,force_add=True)
    OmegaConf.update(config,'steer_opd',plan,merge=False,force_add=True)
    # Canonical runtime configs are materialized by Hydra; force resolved values
    # before any Ray workers start so a missing/renamed upstream field fails here.
    OmegaConf.resolve(config)
    from verl.utils.config import validate_config
    validate_config(config=config,use_reference_policy=False,use_critic=False)
    return config


def prepare_data(plan):
    import pandas as pd
    from steer_opd.math_data import TASK_SUFFIX
    root=ROOT/plan['output'];source=ROOT/plan['input_data_dir']
    questions={str(q['id']):q for q in read_json(source/'questions_source.json')}
    if (len(questions)!=plan['train_questions'] or digest(list(questions))!=plan['training_ids_sha256']
            or plan.get('data_policy')!='all_train'):
        raise ValueError('Training parquet must contain the complete frozen question pool')
    for name,ids in [('train.parquet',list(questions))]:
        records=[]
        for qid in ids:
            row=questions[str(qid)]
            records.append({'data_source':'steer_opd','prompt':[{'role':'user','content':row['question']+TASK_SUFFIX}],
                'ability':'math','reward_model':{'style':'rule','ground_truth':''},
                'extra_info':{'question_id':str(qid),'question':row['question']}})
        output=root/'data'/name
        output.parent.mkdir(parents=True,exist_ok=True)
        if output.exists():
            old=pd.read_parquet(output).to_json(orient='records')
            if json.loads(old)!=json.loads(pd.DataFrame(records).to_json(orient='records')):
                raise ValueError('Frozen training dataset changed')
        else:pd.DataFrame(records).to_parquet(output,index=False)
    files={name:hashlib.sha256((root/'data'/name).read_bytes()).hexdigest()
           for name in ('train.parquet',)}
    if plan.get('evaluation'):
        from steer_opd.training.benchmarks import benchmark_rows
        records,evaluation=benchmark_rows(list(questions.values()))
        if plan.get('p0_training'):
            from steer_opd.training.p0_protocol import evaluation_rows
            records, evaluation = evaluation_rows(records, evaluation)
        if evaluation!=plan['evaluation']:raise ValueError('Frozen benchmark identities changed')
        path=root/'data/benchmarks.parquet';frame=pd.DataFrame(records)
        if path.exists():
            if json.loads(pd.read_parquet(path).to_json(orient='records'))!=json.loads(frame.to_json(orient='records')):
                raise ValueError('Frozen benchmark parquet changed')
        else:frame.to_parquet(path,index=False)
        files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest={'source_sha256':plan['input_sha256'],'files':files,'train_questions':plan['train_questions'],
              'data_policy':'all_train','training_ids_sha256':plan['training_ids_sha256']}
    dest=root/'metadata/data_manifest.json'
    if dest.exists() and read_json(dest)!=manifest:raise ValueError('Frozen training data manifest changed')
    atomic_json(dest,manifest)
    return root


def freeze_prepare(plan):
    root=ROOT/plan['output'];path=root/'metadata/plan.json'
    if path.exists() and read_json(path)!=plan:raise ValueError('Use a new training run name; prepared plan is immutable')
    prepare_data(plan)
    atomic_json(path,plan)
    config=compose_verl(plan)
    from omegaconf import OmegaConf
    atomic_json(root/'metadata/verl_config.json',OmegaConf.to_container(config,resolve=True))
    return path


def validate_plan(plan):
    if plan['binding']!=digest({k:v for k,v in plan.items() if k!='binding'}):
        raise ValueError('Frozen training plan content identity changed')
    for name,expected in plan['input_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Frozen source questions or split changed')
    for name,expected in plan['implementation_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Training implementation changed: {name}; prepare a new run identity')


def validate_receipt(plan,path):
    validate_plan(plan)
    if not path:raise RuntimeError('Training GPU acceptance is pending; --run requires --acceptance-receipt')
    receipt=read_json(Path(path))
    roles=['student_fsdp_rollout','teacher_scoring']
    if plan['training_loss']['loss_type']=='compass_opd':roles+=['reference_scoring','student_anchor_scoring']
    if (receipt.get('status')!='passed' or receipt.get('plan_binding')!=plan['binding']
            or receipt.get('roles')!=roles
            or receipt.get('loss_type')!=plan['training_loss']['loss_type']
            or receipt.get('student_logprob_source')!=plan.get('student_logprob_source')
            or receipt.get('resource_mode')!=plan.get('resource_mode',SHARED_GPU_MODE)
            or receipt.get('phase_handover_test')!='passed'):
        raise ValueError('Training GPU receipt must match this exact plan, roles and loss')
    return receipt


def admitted_pool(plan,visible,token):
    """Resolve UUID visibility against the outer launcher's physical GPU receipt."""
    if not token:raise RuntimeError('Whole-job GPU admission is missing')
    record=read_json(Path(token));gpus=record.get('gpus',[])
    student_ids=list(plan['settings']['gpu_pool'])
    teacher_gpu=plan['settings'].get('teacher_gpu')
    expected=[teacher_gpu,*student_ids] if teacher_gpu is not None else student_ids
    if [r['index'] for r in gpus]!=expected:
        raise RuntimeError('The outer admission selected different physical GPUs')
    uuids=[r['uuid'] for r in gpus]
    if len(set(uuids))!=len(uuids):
        raise RuntimeError('The outer admission contains duplicate GPU UUIDs')
    admission={'token':token,'gpu_ids':expected,'gpu_uuids':uuids}
    values=visible.split(',')
    if teacher_gpu is not None:
        if values!=uuids[1:]:raise RuntimeError('CUDA visibility must match the admitted student GPU UUIDs')
        admission['teacher_gpu_uuid']=uuids[0]
    elif values not in ([str(i) for i in student_ids],uuids):
        raise RuntimeError('CUDA visibility does not match the admitted GPU UUIDs')
    return admission


def check_a100_3090(pool,profile):
    inventory = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader,nounits',
    ], text=True)
    cards = {}
    for line in inventory.splitlines():
        index, name, memory = (field.strip() for field in line.split(','))
        cards[int(index)] = name, int(memory)
    first,*remaining = pool
    teacher, memory = cards.get(first, ('unavailable', 0))
    student_cards=[(i,*cards.get(i,('unavailable',0))) for i in remaining]
    if ('A100' not in teacher or memory < 78 * 1024
            or any('RTX 3090' not in name or size < 23 * 1024 for _,name,size in student_cards)):
        raise ValueError(
            f'{profile} needs an 80 GB A100 first, followed by {len(remaining)} RTX 3090 GPU(s) in GPU_IDS. '
            f'Selected GPU {first} ({teacher}, {memory} MiB) and {student_cards}'
        )
    students=remaining if profile in DEDICATED_GPU_PROFILES else pool
    print(f'Teacher TP1 on GPU {first} ({teacher}). Student FSDP2 on GPUs {list(students)} with CPU offload.',
          file=sys.stderr, flush=True)


def validate_acceptance_plan(plan):
    validate_plan(plan)
    s=plan['settings']
    if (plan.get('run_purpose')!='two_step_gpu_acceptance' or s['total_steps']!=2
            or s['train_batch_size']!=len(s['gpu_pool']) or plan['training_loss']['loss_type']!='traditional_opd'):
        raise ValueError('Bounded acceptance requires two steps, one question per student rank and traditional OPD')


def validate_formal_plan(plan):
    """Explicit --run authorizes this formal recipe; GPU success is recorded at runtime."""
    validate_plan(plan);s=plan['settings']
    if (plan.get('run_purpose')!='formal_training' or not 1<=s['total_steps']<=64
            or s['train_batch_size']!=32 or s['rollout_n']!=4 or not s['monitor_evaluation']
            or plan.get('data_policy')!='all_train' or plan.get('train_questions')!=1024
            or plan['training_loss']['loss_type']!='traditional_opd'):
        raise ValueError('Fresh formal start requires the authorized 1024-question pool, at most 64 steps and batch32 x4 OPD recipe')


def check_flash_attention_runtime():
    """Reject a CUDA major-version mismatch before the model processes start."""
    from torch.version import cuda

    if cuda is None:
        return {'torch_cuda': None, 'elf_inspected': False}
    extension = find_spec('flash_attn_2_cuda')
    if extension is None or extension.origin is None:
        raise RuntimeError('FlashAttention 2 CUDA extension is missing from the OPD training environment')
    inspector = shutil.which('readelf')
    details = {'torch_cuda': cuda, 'flash_extension': extension.origin, 'elf_inspected': inspector is not None}
    if inspector is None:
        return details
    dynamic = subprocess.check_output([inspector, '-d', extension.origin], text=True, env={**os.environ, 'LC_ALL': 'C'})
    dependencies = re.findall(r'Shared library: \[(libcudart\.so\.(\d+)[^\]]*)\]', dynamic)
    details['flash_cudart_sonames'] = [name for name, _ in dependencies]
    if any(major != cuda.split('.')[0] for _, major in dependencies):
        raise RuntimeError(f'FlashAttention CUDA runtime mismatch: PyTorch uses CUDA {cuda} '
                           f'and {extension.origin} links {details["flash_cudart_sonames"]}')
    return details


def commit_acceptance(plan):
    """Only produce a passed receipt after the actual trainer and checkpoint complete."""
    root=ROOT/plan['output'];events=[json.loads(s) for s in (root/'logs/training_events.jsonl').read_text().splitlines()]
    updates=[e['step'] for e in events if e['event']=='optimizer_update_committed']
    phases=[e for e in events if e['event']=='phase_end' and e['status']=='completed']
    def count(name):return sum(e['phase']==name for e in phases)
    ranks=len(plan.get('settings',{}).get('gpu_pool',(0,1)))
    tracker=root/'checkpoints/latest_checkpointed_iteration.txt'
    if (updates!=[1,2] or count('teacher_scoring_phase')!=2
            or count('student_rollout_logprob_reuse')!=2 or count('student_logprob')!=0
            or plan.get('student_logprob_source')!=STUDENT_LOGPROB_SOURCE
            or count('student_rollout_weight_sync')<2 or count('teacher_sleep_ack')!=2
            or not tracker.is_file() or tracker.read_text().strip()!='2'
            or not all((root/f'checkpoints/global_step_2/actor/optim_world_size_{ranks}_rank_{rank}.pt').is_file()
                       for rank in range(ranks))):
        raise RuntimeError('Full two-step handover/checkpoint evidence is incomplete')
    receipt={'status':'passed','plan_binding':plan['binding'],'roles':['student_fsdp_rollout','teacher_scoring'],
             'loss_type':'traditional_opd','resource_mode':plan.get('resource_mode',SHARED_GPU_MODE),'phase_handover_test':'passed',
             'actual_optimizer_updates':2,'checkpoint_step':2,'run_purpose':plan['run_purpose']}
    receipt['student_logprob_source']=STUDENT_LOGPROB_SOURCE
    atomic_json(root/'metadata/acceptance_receipt.json',receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true');mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--acceptance-run',action='store_true',help='Run exactly two small real OPD batches and save a checkpoint')
    parser.add_argument('--bootstrap-source',action='store_true')
    parser.add_argument('--config',default='configs/ablation.json')
    parser.add_argument('--loss',choices=['traditional_opd','compass_opd','self_contrastive_opd'],default='traditional_opd')
    parser.add_argument('--gpu-ids',default='0,1',help='Physical GPU IDs in profile order, A100 first for a mixed profile')
    parser.add_argument('--gpu-profile', choices=(*MIXED_GPU_PROFILES, SINGLE_GPU_PROFILE),
                        help='Choose a mixed card layout or share a single GPU with CPU offload')
    parser.add_argument('--student-vllm-runner', choices=('v1','v2'),
                        help='Override the student vLLM model runner for this frozen run')
    parser.add_argument('--rollout-memory', type=float, default=VerlSettings.rollout_memory,
                        help='GPU memory fraction for student vLLM only')
    parser.add_argument('--student-vllm-sync-scheduling',action='store_true',
                        help='Disable asynchronous scheduling in student vLLM')
    parser.add_argument('--student-rollout-exclude-gpus',type=gpu_ids,default=(),
                        help='Physical GPUs kept in FSDP but excluded from the student rollout router')
    parser.add_argument('--split-a100-rollout', action='store_true',
                        help='Split rollout by question between A100 TP1 and RTX 3090 DP4')
    parser.add_argument('--no-actor-activation-offload',action='store_true',
                        help='Keep checkpointed actor activations on GPU and retain FSDP2 CPU parameter offload')
    parser.add_argument('--keep-teacher-resident',action='store_true',
                        help='Keep frozen teacher weights on the exclusive teacher GPU between requests')
    parser.add_argument('--wait-seconds',type=int,default=3600,help='Maximum wait for the specified GPU pool; 0 fails immediately if busy')
    parser.add_argument('--run-name');parser.add_argument('--teacher-layer',type=int,default=29)
    parser.add_argument('--train-output-root',help='Training output root; default project outputs/, other stages stay in outputs/')
    parser.add_argument('--operator',choices=['slerp','additive'],default='slerp')
    parser.add_argument('--alpha',type=float,default=.1);parser.add_argument('--sv-bank')
    from steer_opd.generation_policy import DEFAULT_MAX_GENERATION_LENGTH,DEFAULT_STUDENT_PRESENCE_PENALTY
    parser.add_argument('--presence-penalty',type=float,default=DEFAULT_STUDENT_PRESENCE_PENALTY,help='Student generation penalty for training rollouts and validation; OPD and Top16 use raw model probabilities')
    parser.add_argument('--anchor-coef',type=float,default=.5)
    parser.add_argument('--reference-model',default='assets/models/Qwen3.5-0.8B')
    parser.add_argument('--batch-size',type=int);parser.add_argument('--total-steps',type=int)
    parser.add_argument('--score-max-model-len', type=int, default=VerlSettings.score_max_model_len,
                        help='Context limit for frozen scorers including their native prompt and re-tokenized answer')
    parser.add_argument('--evaluation-freq',type=int,default=16,help='Evaluate the bare student every N updates and at the final step')
    parser.add_argument('--save-freq',type=int,default=16,help='Archive model weights every N updates and at the final step')
    from steer_opd.training.checkpoint_policy import CHECKPOINT_POLICIES
    parser.add_argument('--checkpoint-retention',choices=CHECKPOINT_POLICIES,default=VerlSettings.checkpoint_retention,
        help='Commit a full resume checkpoint each step and keep periodic model archives by default')
    parser.add_argument('--acceptance-receipt')
    parser.add_argument('--overlap-metrics',action='store_true')
    parser.add_argument('--resume-from')
    parser.add_argument('--learning-rate', type=float, default=VerlSettings.learning_rate)
    parser.add_argument('--max-response-length', type=int, default=VerlSettings.max_response_length)
    parser.add_argument('--evaluation-max-response-length', type=int, default=DEFAULT_MAX_GENERATION_LENGTH,
                        help='Maximum new tokens for bare-student evaluation (default: %(default)s)')
    parser.add_argument('--plan-only', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--execute-prepared',help=argparse.SUPPRESS)
    parser.add_argument('--formal-start',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.execute_prepared:
        plan=read_json(args.execute_prepared)
        if args.acceptance_run:validate_acceptance_plan(plan)
        elif args.formal_start:validate_formal_plan(plan)
        else:validate_receipt(plan,args.acceptance_receipt)
        data_manifest=read_json(ROOT/plan['output']/'metadata/data_manifest.json')
        for name,expected in data_manifest['files'].items():
            if hashlib.sha256((ROOT/plan['output']/'data'/name).read_bytes()).hexdigest()!=expected:
                raise ValueError('Prepared training parquet changed')
        if data_manifest['source_sha256']!=plan['input_sha256']:raise ValueError('Training data source binding changed')
        from steer_opd.training.resume_handover import validate_resume_source
        validate_resume_source(plan)
        token=os.environ.get('STEER_OPD_GPU_ADMISSION')
        admission=admitted_pool(plan,os.environ.get('CUDA_VISIBLE_DEVICES',''),token)
        plan={**plan,'explicit_training_run':True,'shared_admission':admission}
        from steer_opd.training.scoring import validate_assets
        if validate_assets(plan)!=plan['assets']:raise ValueError('Weights or steering bank changed')
        config=compose_verl(plan)
        if os.environ.get('STEER_OPD_TRACE_ROLLOUT_TOKENS')=='1':
            from steer_opd.training.failure_report import configure_token_trace
            configure_token_trace(config,token)
        from steer_opd.training.verl_trainer import task_runner_class
        from verl.trainer.main_ppo import run_ppo
        import ray
        from steer_opd.training.telemetry import ResourceMonitor,event,phase
        logs=ROOT/plan['output']/'logs'
        with ResourceMonitor(logs,admission['gpu_ids'],tensorboard_dir=logs/'tensorboard/system'):
            try:
                with phase(logs,'verl_training_job'):
                    attention = config.actor_rollout_ref.model.override_config.get('attn_implementation', 'flash_attention_2')
                    if attention == 'flash_attention_2':
                        with phase(logs, 'actor_flash_attention_runtime_check'):
                            event(logs, 'actor_flash_attention_runtime', **check_flash_attention_runtime())
                    run_ppo(config,task_runner_class=task_runner_class())
                if args.acceptance_run:commit_acceptance(plan)
            finally:
                with phase(logs,'ray_model_process_shutdown'):ray.shutdown()
        return
    if args.bootstrap_source:bootstrap_source()
    pool=gpu_ids(args.gpu_ids)
    dedicated=args.gpu_profile in DEDICATED_GPU_PROFILES
    students=pool[1:] if dedicated else pool
    layout=f'dedicated{len(pool)}' if dedicated else f'shared{len(pool)}'
    if args.gpu_profile == SINGLE_GPU_PROFILE:
        layout += '_policy0'
    if args.rollout_memory != VerlSettings.rollout_memory:
        layout += f'_rollout{args.rollout_memory:g}'
    settings=VerlSettings(gpu_pool=students, gpu_profile=args.gpu_profile, teacher_gpu=pool[0] if dedicated else None,
        rollout_memory=args.rollout_memory,
        student_vllm_runner=args.student_vllm_runner,
        student_vllm_sync_scheduling=args.student_vllm_sync_scheduling,
        student_rollout_exclude_gpus=args.student_rollout_exclude_gpus,
        actor_activation_offload=not args.no_actor_activation_offload,
        keep_teacher_resident=args.keep_teacher_resident,
        split_a100_rollout=args.split_a100_rollout,
        learning_rate=args.learning_rate, max_response_length=args.max_response_length,
        score_max_model_len=args.score_max_model_len,
        evaluation_max_response_length=args.evaluation_max_response_length,
        train_batch_size=args.batch_size if args.batch_size is not None else (len(students) if args.acceptance_run else 32),
        total_steps=args.total_steps if args.total_steps is not None else (2 if args.acceptance_run else 64),teacher_layer=args.teacher_layer,
        operator=args.operator,alpha=args.alpha,
        presence_penalty=args.presence_penalty,gpu_wait_seconds=args.wait_seconds,
        monitor_evaluation=not args.acceptance_run,monitor_overlap=args.overlap_metrics,evaluation_freq=args.evaluation_freq,
        save_freq=args.save_freq,checkpoint_retention=args.checkpoint_retention,
        run_name=args.run_name or f'verl_{args.loss}_st_T{args.teacher_layer}_{args.operator}{args.alpha:g}_pp{args.presence_penalty:g}_len{args.max_response_length}_seed42_{layout}_{"acceptance_minimal_v1" if args.acceptance_run else "formal_minimal_v1"}')
    if settings.gpu_profile in MIXED_GPU_PROFILES and not args.plan_only:
        check_a100_3090(pool,settings.gpu_profile)
    if args.sv_bank:settings=replace(settings,sv_bank=args.sv_bank)
    loss=TrainingLossConfig(loss_type=args.loss,anchor_coef=args.anchor_coef,reference_model=args.reference_model)
    experiment=read_json(ROOT/args.config)
    if args.train_output_root:experiment['train_output_root']=args.train_output_root
    plan=build_verl_plan(experiment,settings,loss)
    if args.acceptance_run:plan['run_purpose']='two_step_gpu_acceptance'
    else:plan['run_purpose']='formal_training'
    if args.plan_only:
        if not args.check:
            parser.error('--plan-only requires --check')
        plan['binding']=digest({k:v for k,v in plan.items() if k!='binding'})
        validate_formal_plan(plan)
        print(json.dumps({'plan':plan,'verl_overrides':verl_overrides(plan)},ensure_ascii=False,indent=2))
        return
    from steer_opd.training.scoring import validate_assets
    plan['assets']=validate_assets(plan)
    if args.resume_from:
        from steer_opd.training.resume_handover import bind_resume_source
        bind_resume_source(plan,ROOT/args.resume_from)
    plan['binding']=digest({k:v for k,v in plan.items() if k!='binding'})
    config=compose_verl(plan)
    print(json.dumps({'plan':plan,'verl_overrides':verl_overrides(plan)},ensure_ascii=False,indent=2),flush=True)
    if not (args.prepare or args.run or args.acceptance_run):return
    if args.run:
        if args.acceptance_receipt:validate_receipt(plan,args.acceptance_receipt)
        else:validate_formal_plan(plan)
    if args.acceptance_run:validate_acceptance_plan(plan)
    if args.acceptance_run or args.run:
        from steer_opd.training.storage import require_training_space
        resuming=bool(plan.get('resume_source')) or (ROOT/plan['output']/'checkpoints/latest_checkpointed_iteration.txt').is_file()
        require_training_space(ROOT/plan['output'],(48 if args.acceptance_run or resuming else 96)*1024**3)
    planfile=freeze_prepare(plan)
    if args.run or args.acceptance_run:
        from steer_opd.experiment_runtime import child_environment
        import uuid
        admission_dir=ROOT/plan['output']/'shared_gpu_admission'/('launch_'+uuid.uuid4().hex[:12])
        command=[sys.executable,'-m','steer_opd.training.idle_launch',
            '--gpu-ids',','.join(str(i) for i in settings.gpu_pool),'--wait-seconds',str(settings.gpu_wait_seconds),
            '--run-dir',str(admission_dir)]
        if settings.teacher_gpu is not None:
            command+=['--teacher-gpu',str(settings.teacher_gpu)]
        command+=['--',sys.executable,'-m',
            'steer_opd.training.verl_entry','--execute-prepared',str(planfile)]
        command+=(['--acceptance-run'] if args.acceptance_run else
                  ['--acceptance-receipt',str(Path(args.acceptance_receipt).resolve())] if args.acceptance_receipt else ['--formal-start'])
        subprocess.run(command,cwd=ROOT,env=child_environment(sys.executable),check=True)


if __name__=='__main__':main()

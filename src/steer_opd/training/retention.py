"""Bound transient batch storage and rotate only fully committed checkpoints."""
from pathlib import Path
import os
import re
import shutil
import uuid

from steer_opd.direction_bank import file_sha256
from steer_opd.resumable_core import atomic_json, digest, read_json
from steer_opd.retention import MINIMAL, minimal
from steer_opd.training.checkpoint_policy import checkpoint_each_step, checkpoint_policy, keep_model_history

MODEL_RECEIPT='model_checkpoint.complete.json'
STATE_RETIREMENT='state_retirement.json'
CHECKPOINT_OWNER='checkpoint.owner.json'
CHECKPOINT_METADATA={'checkpoint.complete.json',MODEL_RECEIPT,STATE_RETIREMENT,CHECKPOINT_OWNER}
SFT_LAYOUT = 'verl_sft_spmd_v1'


def _resume_only(name, plan):
    if plan.get('checkpoint_layout') == SFT_LAYOUT:
        return re.fullmatch(r'(?:data_[0-9]+|(?:optim|extra_state)_world_size_[0-9]+_rank_[0-9]+)\.pt', name) is not None
    return name=='data.pt' or re.fullmatch(r'actor/(?:optim|extra_state)_world_size_[0-9]+_rank_[0-9]+\.pt',name) is not None


def _checkpoint_shards(plan, kind):
    ranks = len(plan['settings']['gpu_pool'])
    prefix = '' if plan.get('checkpoint_layout') == SFT_LAYOUT else 'actor/'
    return {f'{prefix}{kind}_world_size_{ranks}_rank_{rank}.pt' for rank in range(ranks)}


def _archive_model(plan, step):
    if not keep_model_history(plan):
        return False
    if not checkpoint_each_step(plan):
        return True
    settings = plan['settings']
    return step == settings['total_steps'] or step % settings['save_freq'] == 0


def _checkpoint_owner(plan, step):
    return {'plan_binding': plan['binding'], 'step': step}


def prepare_step_checkpoint(root, step, plan):
    """Mark the target before upstream starts writing its full checkpoint."""
    folder = Path(root) / f'global_step_{step}'
    folder.mkdir(parents=True, exist_ok=True)
    if folder.is_symlink():
        raise ValueError('Checkpoint target contains data')
    leftovers = tuple(folder.iterdir())
    owner_temporary = re.compile(r'checkpoint\.owner\.json\.tmp\.[0-9]+')
    if any(not owner_temporary.fullmatch(path.name) or path.is_symlink() or not path.is_file()
           for path in leftovers):
        raise ValueError('Checkpoint target contains data')
    for path in leftovers:
        path.unlink()
    atomic_json(folder / CHECKPOINT_OWNER, _checkpoint_owner(plan, step))
    _sync_directory(folder)
    _sync_directory(folder.parent)


def _checkpoint_garbage_prefix(plan):
    return f'.checkpoint_gc_{digest(plan["binding"])}_'


def _remove_step_checkpoint(path, step, plan):
    trash = path.with_name(_checkpoint_garbage_prefix(plan) + str(step))
    if trash.exists() or trash.is_symlink():
        raise ValueError('Previous checkpoint cleanup is unfinished')
    path.rename(trash)
    _sync_directory(trash.parent)
    shutil.rmtree(trash)
    _sync_directory(trash.parent)


def restore_step_checkpoint_history(root, saved, plan):
    """Finish cleanup of prior saves only after the restore point is verified."""
    root = Path(root)
    prefix = _checkpoint_garbage_prefix(plan)
    for path in root.glob(prefix + '*'):
        if path.name.removeprefix(prefix).isdecimal() and path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
    current_step = int(saved.name.removeprefix('global_step_')) if saved is not None else 0
    for path in root.glob('global_step_*'):
        suffix = path.name.removeprefix('global_step_')
        owner = path / CHECKPOINT_OWNER
        if (suffix.isdecimal() and int(suffix) > current_step and not path.is_symlink()
                and owner.is_file() and not owner.is_symlink()
                and read_json(owner) == _checkpoint_owner(plan, int(suffix))):
            _remove_step_checkpoint(path, int(suffix), plan)
    if saved is not None:
        prune_checkpoints(root, current_step, plan, committed=_read_full_receipt(saved, plan))


def batch_root(folder, plan):
    return Path(folder) / 'batch' if minimal(plan) else Path(folder)


def _owner(plan):
    return {'schema': 'opd_batch_workspace_v1', 'retention_policy': MINIMAL,
            'plan_binding': plan['binding']}


def reset_batch_workspace(folder, plan):
    """Call only with the client lock held and all scorers asleep/stopped.

    Failed batch contents survive until retry/restart. Once an update succeeds,
    atomically detach its workspace before deleting it. A crash during deletion
    leaves a recognized, owned garbage directory that the next reset finishes.
    """
    if not minimal(plan):return {'files': 0, 'bytes': 0}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    workspace = batch_root(folder, plan)
    candidates = list(folder.glob('.batch_gc_*'))
    if workspace.exists() or workspace.is_symlink():candidates.append(workspace)
    # Validate every candidate before any mutation. Never follow external links.
    for path in candidates:
        if path.is_symlink() or not path.is_dir():raise ValueError('Unsafe batch workspace')
        if not (path/'owner.json').exists() and not any(path.iterdir()):continue
        if read_json(path / 'owner.json') != _owner(plan):
            raise ValueError('Batch workspace belongs to another plan')
        for item in path.rglob('*'):
            if item.is_symlink():raise ValueError('Symlink inside batch workspace')
    stats = {'files': 0, 'bytes': 0}
    if workspace.exists():
        garbage = folder / ('.batch_gc_' + uuid.uuid4().hex)
        workspace.rename(garbage)
        candidates = [garbage if p == workspace else p for p in candidates]
    workspace.mkdir()
    atomic_json(workspace / 'owner.json', _owner(plan))
    for path in candidates:
        for item in path.rglob('*'):
            if item.is_file():
                stats['files'] += 1
                stats['bytes'] += item.stat().st_size
        shutil.rmtree(path)
    return stats


def _checkpoint_entries(folder,*,sync=False,model_plan=None):
    if folder.is_symlink():raise ValueError('Symlinked training checkpoint')
    files = {};directories={folder}
    for path in sorted(folder.rglob('*')):
        if path.is_symlink():raise ValueError('Symlink inside training checkpoint')
        name=str(path.relative_to(folder))
        if (path.is_file() and name not in CHECKPOINT_METADATA
                and (model_plan is None or not _resume_only(name, model_plan))):
            if sync:
                with path.open('rb') as stream:os.fsync(stream.fileno())
                parent=path.parent
                while parent!=folder:
                    directories.add(parent);parent=parent.parent
            files[name] = {'bytes': path.stat().st_size,
                                                   'sha256': file_sha256(path)}
    if sync:
        for directory in sorted(directories,key=lambda p:len(p.parts),reverse=True):_sync_directory(directory)
    return files


def validate_checkpoint(folder, plan):
    folder = Path(folder)
    receipt = read_json(folder / 'checkpoint.complete.json')
    if (receipt.get('schema') != 'opd_checkpoint_v1' or receipt.get('plan_binding') != plan['binding']
            or receipt.get('binding') != digest({k: v for k, v in receipt.items() if k != 'binding'})
            or receipt.get('files') != _checkpoint_entries(folder)):
        raise ValueError('Training checkpoint identity or files changed')
    return receipt


def _read_full_receipt(folder,plan):
    saved=read_json(folder/'checkpoint.complete.json')
    if (folder.is_symlink() or saved.get('schema')!='opd_checkpoint_v1'
            or saved.get('plan_binding')!=plan['binding']
            or saved.get('binding')!=digest({k:v for k,v in saved.items() if k!='binding'})):
        raise ValueError('Checkpoint receipt identity changed')
    return saved


def _model_receipt(folder,full,plan):
    return {'schema':'opd_model_checkpoint_v1','plan_binding':plan['binding'],'step':full['step'],
        'checkpoint_retention':checkpoint_policy(plan),
        'source_receipt_sha256':file_sha256(folder/'checkpoint.complete.json'),
        'files':{name:item for name,item in full['files'].items() if not _resume_only(name, plan)}}


def _commit_model_receipt(folder,full,plan):
    packet=_model_receipt(folder,full,plan)
    packet['binding']=digest(packet)
    atomic_json(folder/MODEL_RECEIPT,packet)
    _sync_directory(folder)
    return packet


def validate_model_checkpoint(folder,plan):
    """Validate retained model shards/config without requiring retired optimizer state."""
    folder=Path(folder);full=_read_full_receipt(folder,plan)
    packet=read_json(folder/MODEL_RECEIPT)
    expected=_model_receipt(folder,full,plan)
    expected['binding']=digest(expected)
    required = _checkpoint_shards(plan, 'model')
    if (not _archive_model(plan,full['step']) or full.get('checkpoint_retention')!=checkpoint_policy(plan) or packet!=expected
            or not required.issubset(packet['files'])
            or packet['files']!=_checkpoint_entries(folder,model_plan=plan)):
        raise ValueError('Retained model checkpoint identity or files changed')
    if (folder/STATE_RETIREMENT).exists():_retirement_receipt(folder,plan,packet)
    return packet


def _retirement_receipt(folder,plan,model):
    full=_read_full_receipt(folder,plan)
    removed={name:item for name,item in full['files'].items() if _resume_only(name, plan)}
    packet=read_json(folder/STATE_RETIREMENT)
    if (packet.get('schema')!='opd_checkpoint_state_retirement_v1'
            or packet.get('plan_binding')!=plan['binding'] or packet.get('step')!=model['step']
            or packet.get('model_receipt_sha256')!=file_sha256(folder/MODEL_RECEIPT)
            or packet.get('source_receipt_sha256')!=model['source_receipt_sha256']
            or packet.get('removed_files')!=removed
            or packet.get('binding')!=digest({k:v for k,v in packet.items() if k!='binding'})):
        raise ValueError('Checkpoint state retirement identity changed')
    return packet


def retire_checkpoint_state(folder,plan,*,replacement):
    """Commit evidence first, then remove only known resume files; retry is idempotent.

    The caller must first validate and publish the newer complete checkpoint.
    All retained model bytes and all still-present state files are checked before
    the first unlink. A failed cleanup leaves the newer restore point intact.
    """
    folder=Path(folder)
    if not keep_model_history(plan):raise ValueError('Model history retention is required')
    model=validate_model_checkpoint(folder,plan)
    full=_read_full_receipt(folder,plan)
    removed={name:item for name,item in full['files'].items() if _resume_only(name, plan)}
    marker=folder/STATE_RETIREMENT
    if marker.exists():packet=_retirement_receipt(folder,plan,model)
    else:
        packet={'schema':'opd_checkpoint_state_retirement_v1','plan_binding':plan['binding'],
            'step':model['step'],'source_receipt_sha256':model['source_receipt_sha256'],
            'model_receipt_sha256':file_sha256(folder/MODEL_RECEIPT),'removed_files':removed,
            'replacement':replacement}
        packet['binding']=digest(packet)
    # Missing files are legitimate only after the durable retirement marker.
    for name,item in removed.items():
        path=folder/name
        if path.is_symlink():raise ValueError('Symlink inside checkpoint state')
        if not path.exists():
            if marker.exists():continue
            raise ValueError('Unexplained missing checkpoint state before retirement')
        if path.stat().st_size!=item['bytes'] or file_sha256(path)!=item['sha256']:
            raise ValueError('Checkpoint state changed before retirement')
    if not marker.exists():
        atomic_json(marker,packet);_sync_directory(folder)
    for name in removed:(folder/name).unlink(missing_ok=True)
    for parent in {folder,(folder/'actor')}:
        if parent.is_dir():_sync_directory(parent)
    return packet


def commit_checkpoint(root, step, plan):
    """Called after upstream's synchronous all-rank save and dataloader save."""
    root = Path(root)
    folder = root / f'global_step_{step}'
    tracker = root / 'latest_checkpointed_iteration.txt'
    if tracker.read_text().strip() != str(step):
        raise ValueError('Upstream did not commit the requested checkpoint step')
    files = _checkpoint_entries(folder,sync=True)
    required = {'data.pt'}
    if plan.get('checkpoint_layout') == SFT_LAYOUT:
        required = {f'data_{rank}.pt' for rank in range(len(plan['settings']['gpu_pool']))}
    for kind in ('model', 'optim', 'extra_state'):
        required.update(_checkpoint_shards(plan, kind))
    if not required.issubset(files) or any(files[name]['bytes'] <= 0 for name in required):
        raise ValueError('Incomplete model/optimizer/RNG/dataloader checkpoint')
    receipt = {'schema': 'opd_checkpoint_v1', 'retention_policy': MINIMAL,
               'plan_binding': plan['binding'], 'step': step, 'files': files}
    if keep_model_history(plan):receipt['checkpoint_retention']=checkpoint_policy(plan)
    receipt['binding'] = digest(receipt)
    atomic_json(folder / 'checkpoint.complete.json', receipt)
    _sync_directory(folder)
    if _archive_model(plan,step):_commit_model_receipt(folder,receipt,plan)
    _publish_latest(root,step,plan)
    return receipt


def prune_checkpoints(root,step,plan,*,committed=None):
    root=Path(root)
    folder=root/f'global_step_{step}'
    if committed is None:
        validate_checkpoint(folder,plan)
    elif read_json(folder/'checkpoint.complete.json')!=committed:
        raise ValueError('New checkpoint commit changed before rotation')
    pointer=read_json(root/'latest_complete.json')
    if (pointer.get('step')!=step or pointer.get('plan_binding')!=plan['binding']
            or pointer.get('receipt_sha256')!=file_sha256(folder/'checkpoint.complete.json')):
        raise ValueError('New checkpoint is not the committed restore point')
    # A new durable receipt exists before any old checkpoint can be removed.
    older = []
    for path in root.glob('global_step_*'):
        match = re.fullmatch(r'global_step_([0-9]+)', path.name)
        if (not match or int(match[1]) >= step or path.is_symlink()
                or not (path / 'checkpoint.complete.json').is_file()):continue
        saved = read_json(path / 'checkpoint.complete.json')
        if saved.get('retention_policy') == MINIMAL and saved.get('plan_binding') == plan['binding']:
            older.append((int(match[1]),path,saved))
    if keep_model_history(plan):
        # Bind retirement to the already durable newest full restore point.
        replacement={'checkpoint':str(folder),'step':step,'plan_binding':plan['binding'],
            'receipt_sha256':file_sha256(folder/'checkpoint.complete.json')}
        if _archive_model(plan,step):
            full=_read_full_receipt(folder,plan)
            expected=_model_receipt(folder,full,plan);expected['binding']=digest(expected)
            if read_json(folder/MODEL_RECEIPT)!=expected:raise ValueError('Newest model receipt changed before rotation')
        for old_step,path,saved in older:
            if saved.get('checkpoint_retention') != checkpoint_policy(plan):
                continue
            if not _archive_model(plan,old_step):
                if _read_full_receipt(path,plan)['step'] != old_step:
                    raise ValueError('Checkpoint step does not match its directory')
                _remove_step_checkpoint(path,old_step,plan)
                continue
            if checkpoint_each_step(plan) and (path/STATE_RETIREMENT).is_file():
                packet=read_json(path/MODEL_RECEIPT)
                retired=_retirement_receipt(path,plan,packet)
                if all(not (path/name).exists() and not (path/name).is_symlink() for name in retired['removed_files']):
                    continue
            retire_checkpoint_state(path,plan,replacement=replacement)
    else:
        for _,path,_ in older:shutil.rmtree(path)


def _sync_directory(folder):
    fd=os.open(folder,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def _publish_latest(root,step,plan):
    atomic_json(root/'latest_complete.json',{'schema':'opd_latest_checkpoint_v1',
        'plan_binding':plan['binding'],'step':step,
        'receipt_sha256':file_sha256(root/f'global_step_{step}'/'checkpoint.complete.json')})
    _sync_directory(root)


def recover_checkpoint(root,plan):
    """An interrupted upstream tracker write must not hide the last valid save."""
    root=Path(root);pointer=root/'latest_complete.json'
    tracker=root/'latest_checkpointed_iteration.txt'
    if pointer.exists():
        saved=read_json(pointer)
        if (saved.get('schema')!='opd_latest_checkpoint_v1'
                or saved.get('plan_binding')!=plan['binding']
                or type(saved.get('step')) is not int or saved['step']<1):
            raise ValueError('Latest checkpoint pointer changed')
        folder=root/f'global_step_{saved["step"]}'
        if file_sha256(folder/'checkpoint.complete.json')!=saved['receipt_sha256']:
            raise ValueError('Latest checkpoint receipt changed')
        validate_checkpoint(folder,plan)
        restore_tracker(root,str(saved['step']).encode())
        return folder
    # First save can crash between its receipt and latest-pointer publication.
    if tracker.exists():
        step=tracker.read_text().strip()
        if not step and checkpoint_each_step(plan):
            restore_tracker(root,None)
            return None
        if not step.isdecimal():raise ValueError('Invalid checkpoint step tracker')
        folder=root/f'global_step_{step}'
        if (folder/'checkpoint.complete.json').exists():
            receipt=validate_checkpoint(folder,plan)
            if checkpoint_each_step(plan) and _archive_model(plan,int(step)) and not (folder/MODEL_RECEIPT).exists():
                _commit_model_receipt(folder,receipt,plan)
            _publish_latest(root,int(step),plan)
            return folder
        restore_tracker(root,None)
    return None


def restore_tracker(root,previous):
    tracker=Path(root)/'latest_checkpointed_iteration.txt'
    if previous is None:
        tracker.unlink(missing_ok=True)
        return
    temporary=tracker.with_name('.latest-'+uuid.uuid4().hex)
    try:
        with temporary.open('xb') as stream:
            stream.write(previous);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,tracker)
        _sync_directory(tracker.parent)
    finally:temporary.unlink(missing_ok=True)

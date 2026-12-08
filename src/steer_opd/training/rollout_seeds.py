"""Assign reproducible trajectory seeds before VERL splits a batch among workers."""
from collections import Counter,defaultdict

import numpy as np

from steer_opd.resumable_core import ROOT,atomic_json
from steer_opd.training.telemetry import event
from steer_opd.generation_policy import PRESENCE_FIELD, REPETITION_DETECTION, student_sampling


SEED_FIELD='steer_opd_rollout_seed'
SEED_POLICY='train_per_question_rollout_slot_base42_eval42_v2'
ROLLOUT_GROUP_FIELD = 'steer_opd_rollout_group'
MAX_NEW_TOKENS_FIELD = 'steer_opd_max_new_tokens'


def question_rollout_groups(question_ids):
    """Keep every trajectory for a question in the same half of the batch."""
    questions = list(dict.fromkeys(question_ids))
    a100_questions = set(questions[(len(questions) + 1) // 2:])
    return np.asarray([int(qid in a100_questions) for qid in question_ids], dtype=np.int64)


def trajectory_seeds(step,count,*,batch_size,rollout_n,base_seed=42,validate=False):
    if validate:return np.full(count,base_seed,dtype=np.int64)
    expected=batch_size*rollout_n
    if step<1 or count!=expected:
        raise ValueError('Training seed allocation requires a positive step and the complete rollout batch')
    return base_seed+np.arange(count,dtype=np.int64)%rollout_n


class SeededRolloutManager:
    def __init__(self,manager,plan,*,prepare_generation=None):
        self.manager=manager;self.plan=plan;self.prepare_generation=prepare_generation

    def __getattr__(self,key):return getattr(self.manager,key)

    def generate_sequences(self,batch):
        validate=bool(batch.meta_info.get('validate',False))
        step=int(batch.meta_info.get('global_steps',-1));s=self.plan['settings']
        seeds=trajectory_seeds(step,len(batch),batch_size=s['train_batch_size'],
            rollout_n=s['rollout_n'],base_seed=self.plan['seed'],validate=validate)
        if validate and self.plan.get('p0_training'):
            from steer_opd.training.p0_protocol import AIME_SAMPLES
            slots = [info['eval_sample_index'] for info in batch.non_tensor_batch['extra_info']]
            if any(type(slot) is not int or not 0 <= slot < AIME_SAMPLES for slot in slots):
                raise ValueError('Invalid P0 evaluation seed slot')
            seeds += np.asarray(slots, dtype=seeds.dtype)
        root=ROOT/self.plan['output'];kind='eval' if validate else 'train'
        path=root/f'metadata/rollout_seeds/{kind}_step_{step:06d}.json'
        ids=[str(info.get('question_id',info.get('index',i)))
             for i,info in enumerate(batch.non_tensor_batch['extra_info'])]
        if not validate:
            allocations=defaultdict(list)
            for qid,seed in zip(ids,seeds):allocations[qid].append(int(seed))
            slots=list(range(self.plan['seed'],self.plan['seed']+s['rollout_n']))
            if len(allocations)!=s['train_batch_size'] or any(sorted(values)!=slots for values in allocations.values()):
                raise ValueError('Each question must receive exactly one request for each rollout seed slot')
        batch.non_tensor_batch[SEED_FIELD]=seeds
        sampling = student_sampling(s)
        penalty = sampling['presence_penalty']
        batch.non_tensor_batch[PRESENCE_FIELD]=np.full(len(batch),penalty,dtype=np.float64)
        record={'status':'allocated','step':step,'kind':kind,'policy':SEED_POLICY,
            'plan_binding':self.plan['binding'],'base_seed':self.plan['seed'],
            'seeds':seeds.tolist(),'question_ids':ids,**sampling,
            'repetition_detection':REPETITION_DETECTION}
        training_length = s.get('max_response_length')
        evaluation_length = s.get('evaluation_max_response_length', training_length)
        max_new_tokens = evaluation_length if validate else training_length
        if max_new_tokens is not None:
            record['max_new_tokens'] = max_new_tokens
        if evaluation_length != training_length:
            batch.non_tensor_batch[MAX_NEW_TOKENS_FIELD] = np.full(len(batch), max_new_tokens, dtype=np.int64)
        routes = None
        if s.get('split_a100_rollout'):
            routes = question_rollout_groups(ids)
            batch.non_tensor_batch[ROLLOUT_GROUP_FIELD] = routes
            record['rollout_groups'] = routes.tolist()
        atomic_json(path,record)
        if self.prepare_generation is not None:
            self.prepare_generation()
        result=self.manager.generate_sequences(batch)
        if routes is not None:
            actual_routes = result.non_tensor_batch.get(ROLLOUT_GROUP_FIELD)
            if actual_routes is None or not np.array_equal(actual_routes, routes):
                raise ValueError('Rollout servers differ from the allocated question split')
        actual=result.non_tensor_batch.get(SEED_FIELD)
        if actual is None or not np.array_equal(np.asarray(actual,dtype=np.int64),seeds):
            raise ValueError('Actual per-request rollout seeds differ from the allocated trajectory order')
        actual_penalties=result.non_tensor_batch.get(PRESENCE_FIELD)
        if actual_penalties is None or not np.array_equal(np.asarray(actual_penalties,dtype=np.float64),batch.non_tensor_batch[PRESENCE_FIELD]):
            raise ValueError('Actual per-request presence penalties differ from the driver-assigned sampling policy')
        if not validate:
            groups=defaultdict(set)
            for qid,tokens in zip(ids,result.batch['responses'].tolist()):groups[qid].add(tuple(tokens))
            counts=dict(Counter(len(values) for values in groups.values()))
            record['unique_responses_per_question']=counts
            record['unique_trajectories']=sum(len(values) for values in groups.values())
            event(root/'logs','student_rollout_diversity',step=step,seeds_min=int(seeds.min()),
                seeds_max=int(seeds.max()),questions=len(groups),trajectories=len(seeds),
                unique_trajectories=record['unique_trajectories'],unique_responses_per_question=counts)
            if s['rollout_n']>1 and all(len(values)==1 for values in groups.values()):
                record['status']='failed_all_questions_have_duplicate_rollouts';atomic_json(path,record)
                raise RuntimeError('All questions still have identical n-way rollouts despite distinct seeds')
        record['status']='completed';atomic_json(path,record)
        return result

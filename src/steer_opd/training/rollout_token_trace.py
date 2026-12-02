"""Opt-in checks for token IDs crossing the student vLLM decode boundary."""

from bisect import bisect_right
from functools import wraps
import json
import os
from pathlib import Path

import torch
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker

from steer_opd.resumable_core import atomic_json
from steer_opd.training.failure_report import TRACE_DIR_ENV


def report_invalid_token(trace_dir, stage, token_id, vocab_size, **details):
    record = {
        'stage': stage, 'token_id': token_id, 'vocab_size': vocab_size,
        'pid': os.getpid(), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'replica_rank': os.environ.get('VERL_REPLICA_RANK'), **details,
    }
    message = 'Invalid rollout token ID: ' + json.dumps(record)
    print(message, flush=True)
    atomic_json(trace_dir / f'worker_{os.getpid()}.json', record)
    raise RuntimeError(message)


def trace_v1_sampling(runner, trace_dir):
    sample = runner.sampler.sample

    @wraps(sample)
    def trace_sample(logits, *args, **kwargs):
        sampled, processed = sample(logits, *args, **kwargs)
        if not (sampled.is_cuda and torch.cuda.is_current_stream_capturing()):
            vocab_size = logits.shape[-1]
            for row, token_id in enumerate(sampled.cpu().tolist()):
                if not 0 <= token_id < vocab_size:
                    requests = runner.input_batch.req_ids
                    report_invalid_token(
                        trace_dir, 'sampler_output_before_logprobs', token_id, vocab_size,
                        runner='v1', sampler_row=row, request_id=requests[row] if row < len(requests) else None,
                    )
        return sampled, processed

    runner.sampler.sample = trace_sample


class TokenTraceModelRunner(GPUModelRunner):
    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        self.trace_dir = Path(os.environ[TRACE_DIR_ENV])
        self.trace_batch = None
        self.trace_sampled = {}

    def invalid_token(self, stage, token_id, **details):
        report_invalid_token(self.trace_dir, stage, token_id, self.vocab_size, runner='v2', **details)

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        if self.sampler is None:
            return
        sample = self.sampler.sample

        @wraps(sample)
        def trace_sample(logits, expanded_idx_mapping, *args, **kwargs):
            sampled, processed = sample(logits, expanded_idx_mapping, *args, **kwargs)
            batch = self.trace_batch
            # During pure decode every sampled row is active. Check before vLLM
            # uses the IDs to index logits, and stay out of CUDA graph capture.
            if (batch is not None and not batch.has_prefill
                    and not (sampled.is_cuda and torch.cuda.is_current_stream_capturing())):
                for row, token_id in enumerate(sampled.cpu().tolist()):
                    if not 0 <= token_id < self.vocab_size:
                        state = int(expanded_idx_mapping[row].item())
                        request = dict(zip(batch.idx_mapping_np, batch.req_ids)).get(state)
                        self.invalid_token('sampler_output_before_logprobs', token_id, request_id=request,
                                           sampler_row=row, request_state=state)
            return sampled, processed

        self.sampler.sample = trace_sample

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
        batch = super().prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras)
        self.trace_batch = batch
        for offset, token_id in enumerate(batch.input_ids.cpu().tolist()):
            if 0 <= token_id < self.vocab_size:
                continue
            row = (bisect_right(batch.query_start_loc_np[:batch.num_reqs + 1], offset) - 1
                   if offset < batch.num_tokens else None)
            request = batch.req_ids[row] if row is not None else None
            self.invalid_token(
                'embedding_input', token_id, request_id=request, batch_offset=offset,
                position=int(batch.positions[offset].item()) if row is not None else None,
                is_padding=row is None, is_prefill=bool(batch.is_prefilling_np[row]) if row is not None else None,
                previous_sampled_token_ids=self.trace_sampled.get(request),
                scheduled_tokens=batch.num_tokens, padded_tokens=batch.num_tokens_after_padding,
                cudagraph_mode=str(batch_desc.cg_mode),
            )
        return batch

    def postprocess_sampled(self, idx_mapping, sampled_tokens, num_sampled, num_rejected, query_start_loc=None):
        batch = self.trace_batch
        requests = dict(zip(batch.idx_mapping_np, batch.req_ids)) if batch is not None else {}
        previous = {}
        for row, (state, tokens, count) in enumerate(zip(idx_mapping.cpu().tolist(),
                                                        sampled_tokens.cpu().tolist(), num_sampled.cpu().tolist())):
            if state < 0 or count == 0:
                continue
            request = requests.get(state)
            active_tokens = tokens[:count]
            for column, token_id in enumerate(active_tokens):
                if not 0 <= token_id < self.vocab_size:
                    self.invalid_token('sampler_output', token_id, request_id=request,
                                       sampler_row=row, sampler_column=column, request_state=state)
            if request is not None:
                previous[request] = active_tokens
        self.trace_sampled = previous
        super().postprocess_sampled(idx_mapping, sampled_tokens, num_sampled, num_rejected, query_start_loc)


class TokenTraceWorker(Worker):
    def _make_model_runner(self):
        if self.model_config.is_multimodal_model:
            raise RuntimeError('Rollout token tracing requires a vLLM text model runner')
        if self.use_v2_model_runner:
            runner = TokenTraceModelRunner(self.vllm_config, self.device)
        else:
            runner = super()._make_model_runner()
            trace_v1_sampling(runner, Path(os.environ[TRACE_DIR_ENV]))
        print(f'Rollout token trace active in vLLM worker {os.getpid()}', flush=True)
        return runner

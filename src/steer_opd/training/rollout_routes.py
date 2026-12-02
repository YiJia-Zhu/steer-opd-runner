"""Keep unreliable inference replicas out of the rollout request router."""

from steer_opd.training.telemetry import event


def configure_rollout_routes(manager, plan, logs):
    import ray

    settings = plan['settings']
    excluded = set(settings['student_rollout_exclude_gpus'])
    admission = plan['shared_admission']
    physical_by_uuid = dict(zip(admission['gpu_uuids'], admission['gpu_ids'], strict=True))
    replicas = manager.get_replicas()
    if any(len(replica.workers) != 1 for replica in replicas):
        raise RuntimeError('Student rollout GPU exclusions require TP1 replicas')

    device_ids = ray.get([
        replica.workers[0].__ray_call__.remote(
            lambda worker: ray.get_runtime_context().get_accelerator_ids().get('GPU', [])
        )
        for replica in replicas
    ])
    if any(len(ids) != 1 or ids[0] not in physical_by_uuid for ids in device_ids):
        raise RuntimeError('Cannot bind the student rollout replicas to their admitted GPU UUIDs')
    physical = [physical_by_uuid[ids[0]] for ids in device_ids]
    if sorted(physical) != sorted(settings['gpu_pool']):
        raise RuntimeError('Student rollout replicas differ from the admitted GPU pool')

    addresses = manager.get_addresses()
    allowed = {address for address, gpu in zip(addresses, physical, strict=True) if gpu not in excluded}
    removed = sorted(set(addresses) - allowed)
    router = manager.global_load_balancer
    ray.get(router.remove_servers.remote(removed))
    if set(ray.get(router.get_all_servers.remote())) != allowed:
        raise RuntimeError('Student rollout router did not apply the GPU exclusions')
    event(logs, 'student_rollout_routes_configured', excluded_gpu_ids=sorted(excluded),
          serving_gpu_ids=sorted(set(physical) - excluded), fsdp_gpu_ids=settings['gpu_pool'])

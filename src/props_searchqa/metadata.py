"""Preserve the NumPy metadata contract used by the existing verl metrics."""
import numpy as np


def normalize_metadata(batch):
    for key in ['rewards','episode_rewards','episode_lengths','tool_callings','success_rate']:
        if key in batch.non_tensor_batch:
            batch.non_tensor_batch[key]=np.asarray(batch.non_tensor_batch[key],dtype=np.float32)
    for key in ['is_action_valid','es_episode_success','active_masks','props_real']:
        if key in batch.non_tensor_batch:
            batch.non_tensor_batch[key]=np.asarray(batch.non_tensor_batch[key],dtype=np.bool_)
    return batch

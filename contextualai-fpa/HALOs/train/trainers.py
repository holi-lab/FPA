# Copyright (c) 2023 Contextual AI, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Modified by the FPA authors (2026); see the repository history for changes.
"""
Extendable Trainer classes for aligning LLMs.
The specific class that should be used should be specified in the loss file under config/loss.

- The BasicTrainer contains the core methods (e.g., sharding, basic training loop, etc.).
- The SFTTrainer, PairedPreferenceTrainer, and UnpairedPreferenceTrainer all subclass BasicTrainer
  and override the get_batch_metrics() and (optionally) forward() methods.

The trainer for most losses should subclass either PairedPreferenceTrainer or UnpairedPreferenceTrainer.
"""
import logging
import os
import sys
from datetime import datetime

# Standard library imports
import contextlib
import functools
import gc
import json
import math
import random
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple, Union

# Third-party imports
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import transformers
import wandb
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm
from transformers import AutoTokenizer

# PyTorch configuration (must come after torch import)
torch.backends.cuda.matmul.allow_tf32 = True

# Local imports
from . import dataloader
from .models import (
    AutoModelForBradleyTerry,
    AutoModelForCausalLM,
    AutoModelForCausalLMWithValueHead,
)
from .utils import (
    delete_dicts,
    entropy_from_logits,
    formatted_dict,
    get_base_model_state_dict_from_peft,
    masked_mean,
    masked_var,
    pad_to_length,
    rowwise_product,
)
class _ChunkedFloat32LogSumExp(torch.autograd.Function):
    """Float32 logsumexp over vocabulary without a full float32 logits copy.

    The original implementation casts the complete [batch, sequence, vocab]
    tensor to float32 before log-softmax, which exceeds A100 memory for Qwen at
    the requested sequence length. Computing the reduction in bfloat16 avoids
    the allocation but changes per-token log probabilities enough to affect a
    sequence-level preference loss. This custom autograd function processes the
    vocabulary in bounded float32 chunks and recomputes each chunk in backward.
    """

    @staticmethod
    def forward(ctx, logits: torch.Tensor, chunk_size: int) -> torch.Tensor:
        chunk_size = int(chunk_size)
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")

        max_logits = logits.amax(dim=-1).float()
        sum_exp = torch.zeros_like(max_logits)
        max_expanded = max_logits.unsqueeze(-1)
        for chunk in logits.split(chunk_size, dim=-1):
            sum_exp = sum_exp + torch.exp(chunk.float() - max_expanded).sum(dim=-1)
        output = max_logits + sum_exp.log()

        ctx.save_for_backward(logits, output)
        ctx.chunk_size = chunk_size
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        logits, log_normalizers = ctx.saved_tensors
        grad_logits = torch.empty_like(logits)
        grad_scale = grad_output.float().unsqueeze(-1)
        normalizers = log_normalizers.unsqueeze(-1)

        for start in range(0, logits.shape[-1], ctx.chunk_size):
            end = min(start + ctx.chunk_size, logits.shape[-1])
            probabilities = torch.exp(logits[..., start:end].float() - normalizers)
            grad_logits[..., start:end] = (probabilities * grad_scale).to(logits.dtype)

        return grad_logits, None


class BasicTrainer(object):
    policy_hf_model_class = AutoModelForCausalLM
    reference_hf_model_class = AutoModelForCausalLM
    use_reference_model = True

    def __init__(self, 
                 tokenizer: AutoTokenizer, 
                 config: DictConfig, 
                 train_iterator: dataloader.DataLoader, 
                 eval_iterator: dataloader.DataLoader, 
                 accelerator: Accelerator,
                 optimizer: torch.optim.Optimizer,
                 scheduler: torch.optim.lr_scheduler.LRScheduler,
                 policy: nn.Module, 
                 reference_model: Optional[nn.Module] = None,
                 num_skip_batches=0,
                 **kwargs):
        """A trainer for a language model, supporting either SFT, HALO, or offline PPO training."""
        self.seed = config.seed
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)

        self.accelerator = accelerator
        
        self.config = config
        self.run_dir = config.local_run_dir

        self.tokenizer = tokenizer
        self.example_counter = 0
        self.batch_counter = 0

        self.policy = policy
        self.policy_dtype = getattr(torch, config.model.policy_dtype)

        self.reference_model = reference_model
        self.train_iterator = train_iterator
        self.eval_iterator = eval_iterator
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.num_skip_batches = num_skip_batches # when loading from checkpoint

        self.reward_model = kwargs.get('reward_model', None)
        self.reward_tokenizer = kwargs.get('reward_tokenizer', None)
        if self.reward_model is not None:
            assert self.reward_tokenizer is not None, "reward_tokenizer must be provided when using reward_model"
            self.reward_model.eval()

        self.prepare_accelerator()

    def prepare_accelerator(self):
        """Prepare the Accelerator."""
        self.policy, self.reference_model, self.optimizer, self.scheduler = self.accelerator.prepare(
            self.policy,
            self.reference_model,
            self.optimizer, 
            self.scheduler
        )

        if self.reward_model:
            self.reward_model = self.accelerator.prepare(self.reward_model)

    def get_batch_logps(self, logits: torch.FloatTensor, labels: torch.LongTensor):
        """Compute the token-level log probabilities of the given labels under the given logits."""
        # ignoring vocab size, batch size x length should be equal
        assert logits.shape[:-1] == labels.shape

        labels = labels[:, 1:].clone()
        logits = logits[:, :-1, :]
        loss_mask = (labels != -100)

        # dummy token; we'll ignore the losses on these tokens later
        labels[labels == -100] = 0

        # We only need the log-probability of each label token. Materializing
        # logits.float().log_softmax(-1) creates a multi-gigabyte float32
        # [batch, sequence, vocabulary] tensor for Qwen/Llama. Compute the same
        # selected float32 log-softmax with a chunked, recomputed reduction.
        target_logits = torch.gather(logits, dim=2, index=labels.unsqueeze(2)).squeeze(2).float()
        log_normalizers = _ChunkedFloat32LogSumExp.apply(logits, 32768)
        per_token_logps = target_logits - log_normalizers

        return per_token_logps * loss_mask
        
    def get_batch_samples(self, batch: Dict[str, torch.LongTensor]) -> Tuple[str, str]:
        """Generate samples from the policy."""
        with self.accelerator.autocast():
            policy_output = self.policy.generate(
                batch['prompt_input_ids'],
                attention_mask=batch['prompt_attention_mask'],
                max_length=self.config.model.max_length,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                top_p=self.config.top_p,
            )
        
        policy_output = pad_to_length(policy_output, self.config.model.max_length, self.tokenizer.pad_token_id)
        policy_output = self.accelerator.gather(policy_output)
        policy_output_decoded = self.tokenizer.batch_decode(policy_output, skip_special_tokens=True)

        return policy_output_decoded

    def loss(self,
             batch: Dict,
             policy_chosen_logps: torch.FloatTensor,
             policy_rejected_logps: torch.FloatTensor,
             reference_chosen_logps: torch.FloatTensor,
             reference_rejected_logps: torch.FloatTensor) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """
        Args:
            batch: batch of data, mapping keys to Tensors
            policy_chosen_logps: Log probabilities of the policy model for the chosen responses. Shape: (microbatch_size,)
            policy_rejected_logps: Log probabilities of the policy model for the rejected responses. Shape: (microbatch_size,)
            reference_chosen_logps: Log probabilities of the reference model for the chosen responses. Shape: (microbatch_size,)
            reference_rejected_logps: Log probabilities of the reference model for the rejected responses. Shape: (microbatch_size,)

        Returns:
            A tuple of three tensors: (losses, chosen_rewards, rejected_rewards).
            The losses tensor contains the losses, one for each example (sif chosen_only or rejected_only, only n/2 losses).
            The chosen_rewards and rejected_rewards tensors contain the rewards for the chosen and rejected responses, respectively, for reporting.
            Note that rejected responses do not factor into the loss, only the reward calculation.
        """
        raise NotImplementedError

    def get_batch_metrics(self, batch: Dict[str, Union[List, torch.LongTensor]], mode: str=None) -> Tuple[torch.FloatTensor, Dict]:
        """Compute the loss and other metrics for the given batch of inputs.
        
        Arg:
            batch: dictionary of inputs for the batch (what is required will vary depending on the trainer)
            mode: one of 'train', 'eval', 'sample'

        Returns:
            A tuple of a scalar loss and a dict of metrics.
        """
        raise NotImplementedError

    def eval(self) -> Dict[str, Dict]:
        """
        Run evaluation on all the examples in the test data and return the metrics from get_batch_metrics.
        This is close-ended evaluation and measures the performance of a single model on a single dataset. 
        It does not compare two models to each other.

        Returns:
            A dict of form:
            {
                'metadata': the Hydra config
                'results': a dict of batch metrics (averaged across all of the test data)
            }
        """
        self.accelerator.print(f'Running evaluation after {self.example_counter} train examples')
        self.policy.eval()

        if self.reference_model is not None:
            self.reference_model.eval()

        all_eval_metrics = defaultdict(list)
    
        for eval_batch in (tqdm(self.eval_iterator, desc='Computing eval metrics') if self.accelerator.is_main_process else self.eval_iterator):
            eval_batch = {k: v.to(self.accelerator.device) if isinstance(v, torch.Tensor) else v for k, v in eval_batch.items()}
            with torch.no_grad():
                _, eval_metrics = self.get_batch_metrics(eval_batch, mode='eval')

            for k, v in eval_metrics.items():
                all_eval_metrics[k].extend(torch.as_tensor(v).reshape(-1).float().cpu().numpy().tolist())

        # Compute mean metrics
        mean_eval_metrics = {}
        for k, v in all_eval_metrics.items():
            if len(v) > 0:
                mean_eval_metrics[k] = sum(v) / len(v)

        delete_dicts(eval_batch, eval_metrics, all_eval_metrics)
        self.free_memory()

        if self.accelerator.is_main_process and self.config.wandb.enabled:
            wandb.log(mean_eval_metrics, step=self.example_counter)
        else:
            results = None

        results = {
            'metadata': OmegaConf.to_container(self.config),
            'results': formatted_dict(mean_eval_metrics),
        }
        
        return results

    def train(self):
        """Begin either SFT or HALO training, with periodic evaluation. This is subclassed when implementing PPO."""

        self.accelerator.print(f'Using {self.config.optimizer} optimizer with learning rate {self.config.lr}')
        
        if self.reference_model is not None:
            self.reference_model.eval()

        last_log = None
        batch_metrics = defaultdict(list)

        #for batch in self.train_iterator:
        for batch in (tqdm(self.train_iterator, desc='Training batches', mininterval=1.0) if self.accelerator.is_main_process else self.train_iterator):

            if self.batch_counter < self.num_skip_batches:
                self.batch_counter += 1
                self.example_counter += self.config.model.batch_size
                continue

            # EVALUATION
            if self.example_counter % self.config.eval_every == 0 and (self.example_counter > 0 or self.config.do_first_eval):
                results = self.eval()

                if self.example_counter > 0:
                    if self.config.debug:
                        self.accelerator.print('skipping save in debug mode')
                    elif self.config.intermediate_checkpoints:
                        output_dir = os.path.join(self.run_dir, f'step-{self.example_counter}')
                        self.accelerator.print(f'creating checkpoint to write to {output_dir}...')
                        self.save(output_dir, results['results'], final_save=False)

                self.accelerator.print(results['results'])
                delete_dicts(results)

            # TRAINING
            self.policy.train()
            accumulated = 0
            start_time = time.time()
            
            with self.accelerator.accumulate(self.policy):
                batch = {k: v.to(self.accelerator.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                loss, metrics = self.get_batch_metrics(batch)
                self.accelerator.backward(loss)

                for k, v in metrics.items():
                    batch_metrics[k].extend(torch.as_tensor(v).reshape(-1).float().cpu().numpy().tolist())

                grad_norm = self.accelerator.clip_grad_norm_(self.policy.parameters(), self.config.model.max_grad_norm)
                batch_metrics['grad_norm'].extend(torch.as_tensor(grad_norm).reshape(-1).float().cpu().numpy().tolist())
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                accumulated += 1

            step_time = time.time() - start_time
            examples_per_second = self.config.model.batch_size / step_time
            batch_metrics['examples_per_second'].append(examples_per_second)
            
            self.batch_counter += 1
            self.example_counter += self.config.model.batch_size

            if last_log is None or time.time() - last_log > self.config.minimum_log_interval_secs:
                mean_train_metrics = {}
                for k, v in batch_metrics.items():
                    if len(v) > 0:
                        mean_train_metrics[k] = sum(v) / len(v)

                mean_train_metrics['counters/examples'] = self.example_counter
                mean_train_metrics['counters/updates'] = self.batch_counter
                self.accelerator.print(f'train stats after {self.example_counter} examples: {formatted_dict(mean_train_metrics)}')

                if self.config.wandb.enabled and self.accelerator.is_main_process:
                    wandb.log(mean_train_metrics, step=self.example_counter)

                last_log = time.time()
                batch_metrics = defaultdict(list)
            else:
                self.accelerator.print(f'skipping logging after {self.example_counter} examples to avoid logging too frequently')

            delete_dicts(batch, metrics, batch_metrics, mean_train_metrics)

            if accumulated >= self.config.model.gradient_accumulation_steps:
                self.free_memory()
                accumulated = 0

    def save(self, output_dir: Optional[str] = None, metrics: Optional[Dict] = {}, final_save=True):
        """Save tokenizer, policy model, optimizer, scheduler state to disk."""
        self.accelerator.print(f"Saving...")
        if output_dir is None:
            output_dir = os.path.join(self.run_dir, f'step-{self.example_counter}')

        if self.accelerator.is_main_process:
            os.makedirs(output_dir, exist_ok=True)
            self.accelerator.print(f"Saving tokenizer...")
            self.tokenizer.save_pretrained(output_dir)

            with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
                metrics['counter'] = self.example_counter
                json.dump(metrics, f)
        
        self.accelerator.wait_for_everyone()
        if final_save or self.config.get('save_optimizer_in_intermediate', True):
            self.accelerator.print(f"Saving state...")
            if self.accelerator.is_main_process:
                optimizer_state = {
                    'state_dict': self.optimizer.state_dict(),
                    'class': self.optimizer.__class__.__name__,
                }
                torch.save(optimizer_state, os.path.join(output_dir, "optimizer.pt"))
                torch.save(self.scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))
        
        self.accelerator.wait_for_everyone()
        self.accelerator.print(f"Saving model...")

        if self.config.model.use_peft and final_save:
            state_dict = get_base_model_state_dict_from_peft(
                self.accelerator.get_state_dict(self.policy),
                self.config.model.peft.lora_alpha,
                self.config.model.peft.lora_r,
            )
            unwrapped_model = self.accelerator.unwrap_model(self.policy).base_model
        else:
            # by default, get_state_dict unwraps model before getting the state_dict
            state_dict = self.accelerator.get_state_dict(self.policy)
            unwrapped_model = self.accelerator.unwrap_model(self.policy)

        unwrapped_model.save_pretrained(
            output_dir,
            is_main_process=self.accelerator.is_main_process,
            save_function=self.accelerator.save,
            state_dict=state_dict,
            safe_serialization=False
        )
            
        self.accelerator.wait_for_everyone()

    def free_memory(self):
        torch.cuda.empty_cache()
        self.accelerator.free_memory()
        gc.collect()


class SFTTrainer(BasicTrainer):
    use_reference_model = False

    def get_batch_metrics(self, batch: Dict[str, Union[List, torch.LongTensor]], mode: str='train'):
        """Compute the loss and other metrics for the given batch of inputs.
        
        Args:
            batch: dictionary of inputs for the batch (should contain 'target_attention_mask', 'target_input_input_ids', 
                'target_labels' where 'target' corresponds to the SFT example)
            mode: one of 'train', 'eval', 'sample'
        """
        metrics = {}
        
        with self.accelerator.autocast():
            policy_chosen_logits = self.policy(
                batch['target_combined_input_ids'], 
                attention_mask=batch['target_combined_attention_mask'],
            ).logits.to(self.policy_dtype)
            
            policy_chosen_logps = self.get_batch_logps(policy_chosen_logits, batch['target_labels'])
            policy_chosen_logps = policy_chosen_logps.view(-1)
            losses = -policy_chosen_logps

        # Gather losses and logps from all processes
        total_nonzero_elements = self.accelerator.gather((policy_chosen_logps != 0).sum().detach()).sum()
        metrics[f'logps_{mode}/chosen'] = self.accelerator.gather(policy_chosen_logps.detach()).sum() / total_nonzero_elements
        metrics[f'loss/{mode}'] = self.accelerator.gather(losses.sum().detach()).sum() / total_nonzero_elements

        del policy_chosen_logits, policy_chosen_logps

        return losses.sum(), metrics


class UnpairedPreferenceTrainer(BasicTrainer):
    use_reference_model = True

    """A trainer for any loss that doesn't use paired preference, like KTO."""
    def forward(self, model: nn.Module, batch: Dict[str, Union[List, torch.LongTensor]], use_cache: bool=False) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.BoolTensor]:
        """Run the given model on the given batch of inputs.
        
        Returns:
            chosen_logps: log probabilities of chosen examples 
            rejected_logps: log probabilities of rejected examples
            use_cache: if true, expecte to get cached logprobs from the model
        """
        with self.accelerator.autocast():
            if use_cache:
                all_logps = model(batch['target_combined_input_ids']).to(self.policy_dtype).to(self.accelerator.device)
            else:
                all_logits = model(
                    batch['target_combined_input_ids'], 
                    attention_mask=batch['target_combined_attention_mask'],
                ).logits.to(self.policy_dtype)
            
                all_logps = self.get_batch_logps(all_logits, batch['target_labels'])

        assert all_logps.shape[0] == len(batch['status'])
        chosen_idx = [i for i in range(all_logps.shape[0]) if batch['status'][i] == 'chosen']
        rejected_idx = [i for i in range(all_logps.shape[0]) if batch['status'][i] == 'rejected']

        chosen_logps = all_logps[chosen_idx, ...]
        rejected_logps = all_logps[rejected_idx, ...]
        return chosen_logps, rejected_logps

    def get_batch_metrics(self, batch: Dict[str, Union[List, torch.LongTensor]], mode: str='train'):
        """Compute the loss and other metrics for the given batch of inputs."""
        metrics = {}

        if self.reference_model is None:
            policy_chosen_logps, policy_rejected_logps = self.forward(self.policy, batch)
            losses, chosen_rewards, rejected_rewards = self.loss(batch, policy_chosen_logps, policy_rejected_logps)
        else:
            policy_chosen_logps, policy_rejected_logps = self.forward(self.policy, batch)
            with torch.no_grad():
                reference_chosen_logps, reference_rejected_logps = self.forward(self.reference_model, batch, use_cache=self.config.cache_reference_logprobs)
            losses, chosen_rewards, rejected_rewards = self.loss(batch, policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps)

        # all_gather treats empty lists/tensors poorly, and empty lists can occur because a batch can contain all chosen or all rejected example
        # therefore, concatenate chosen + rejected rewards before all_gather
        combined_rewards = torch.cat((chosen_rewards.detach(), rejected_rewards.detach()), 0)
        combined_statuses = torch.Tensor([1] * len(chosen_rewards) + [0] * len(rejected_rewards)).to(self.accelerator.device)

        all_rewards = self.accelerator.gather(combined_rewards.detach())
        all_statuses = self.accelerator.gather(combined_statuses.detach())
        chosen_rewards_idx = [ i for i in range(len(all_statuses)) if all_statuses[i].item() == 1 ]
        rejected_rewards_idx = [ i for i in range(len(all_statuses)) if all_statuses[i].item() == 0 ]

        metrics[f'rewards_{mode}/chosen'] = all_rewards[chosen_rewards_idx]
        metrics[f'rewards_{mode}/rejected'] = all_rewards[rejected_rewards_idx]
        metrics[f'rewards_{mode}/margins'] = torch.Tensor([(all_rewards[chosen_rewards_idx].mean().nan_to_num(0) - all_rewards[rejected_rewards_idx].mean().nan_to_num(0)).item()])
        metrics[f'loss/{mode}'] = self.accelerator.gather(losses.mean().detach()).mean()

        del policy_chosen_logps, policy_rejected_logps
        del combined_rewards, combined_statuses, all_rewards, all_statuses, chosen_rewards_idx, rejected_rewards_idx #, all_devices_losses

        if self.reference_model:
            del reference_chosen_logps, reference_rejected_logps

        return losses.sum(), metrics


class PairedPreferenceTrainer(BasicTrainer):
    use_reference_model = True

    """A trainer for any loss that uses paired preference, like DPO."""
    def concatenated_inputs(self, batch: Dict[str, Union[List, torch.LongTensor]]) -> Dict[str, torch.LongTensor]:
        """Concatenate the chosen and rejected inputs into a single tensor. The first half is chosen outputs, the second half is rejected.

        Args:
            batch: A batch of data. Must contain the keys 'chosen_input_ids' and 'rejected_input_ids', which are tensors of shape (microbatch_size, sequence_length).
            
        Returns:
            A dictionary containing the concatenated inputs under the key 'concatenated_input_ids'.
        """
        max_length = max(batch['chosen_combined_input_ids'].shape[1], batch['rejected_combined_input_ids'].shape[1])
        concatenated_batch = {}

        for k in batch:
            if k.startswith('chosen') and isinstance(batch[k], torch.Tensor):
                pad_value = -100 if 'labels' in k else 0
                concatenated_key = k.replace('chosen', 'concatenated')
                concatenated_batch[concatenated_key] = pad_to_length(batch[k], max_length, pad_value=pad_value)

        for k in batch:
            if k.startswith('rejected') and isinstance(batch[k], torch.Tensor):
                pad_value = -100 if 'labels' in k else 0
                concatenated_key = k.replace('rejected', 'concatenated')
                concatenated_batch[concatenated_key] = torch.cat((
                    concatenated_batch[concatenated_key],
                    pad_to_length(batch[k], max_length, pad_value=pad_value),
                ), dim=0)

        return concatenated_batch

    def _gather_for_logging(t, acc):
        if not isinstance(t, torch.Tensor) or t.numel() == 0:
            return acc.gather(torch.tensor([], device=acc.device,
                                        dtype=torch.float32)).cpu()
        return acc.gather(t.detach().contiguous()).cpu()        

    def forward(self, model: nn.Module, batch: Dict[str, Union[List, torch.LongTensor]], use_cache: bool=False) -> Tuple[torch.FloatTensor, torch.FloatTensor]:
        """Run the given model on the given batch of inputs, concatenating the chosen and rejected inputs together.
           Return two tensors of shape (batch size), one of the chosen examples, another of the rejected ones.

           Returns:
            chosen_logps: log probabilities of chosen examples 
            rejected_logps: log probabilities of rejected examples 
            use_cache: if true, expecte to get cached logprobs from the model
        """
        with self.accelerator.autocast():
            concatenated_batch = self.concatenated_inputs(batch)

            if use_cache:
                all_logps = model(batch['concatenated_combined_input_ids']).to(self.policy_dtype).to(self.accelerator.device)
            else:
                all_logits = model(
                    concatenated_batch['concatenated_combined_input_ids'], 
                    attention_mask=concatenated_batch['concatenated_combined_attention_mask'],
                ).logits.to(self.policy_dtype)
                
                all_logps = self.get_batch_logps(all_logits, concatenated_batch['concatenated_labels'])
        
        chosen_logps = all_logps[:batch['chosen_combined_input_ids'].shape[0], ...]
        rejected_logps = all_logps[batch['chosen_combined_input_ids'].shape[0]:, ...]
        return chosen_logps, rejected_logps

    def get_batch_metrics(self, batch: Dict[str, Union[List, torch.LongTensor]], mode: str='train'):
        """Compute the loss and other metrics for the given batch of inputs."""
        metrics = {}

        if self.reference_model is None:
            policy_chosen_logps, policy_rejected_logps = self.forward(self.policy, batch)
            losses, chosen_rewards, rejected_rewards = self.loss(batch, policy_chosen_logps, policy_rejected_logps)
        else:
            policy_chosen_logps, policy_rejected_logps = self.forward(self.policy, batch)
            with torch.no_grad():
                reference_chosen_logps, reference_rejected_logps = self.forward(self.reference_model, batch, use_cache=self.config.cache_reference_logprobs)
            losses, chosen_rewards, rejected_rewards = self.loss(batch, policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps)

        # accuracy calculated on paired examples (for apples-to-apples comparison with UnpairedPreferenceTrainer)
        reward_accuracies = (chosen_rewards > rejected_rewards).float()

        metrics[f'rewards_{mode}/chosen'] = self.accelerator.gather(chosen_rewards.detach())
        metrics[f'rewards_{mode}/rejected'] = self.accelerator.gather(rejected_rewards.detach())
        metrics[f'rewards_{mode}/accuracies'] = self.accelerator.gather(reward_accuracies.detach())
        metrics[f'rewards_{mode}/margins'] = self.accelerator.gather((chosen_rewards - rejected_rewards).detach())
        metrics[f'logps_{mode}/rejected'] = self.accelerator.gather(policy_rejected_logps.detach())
        metrics[f'logps_{mode}/chosen'] = self.accelerator.gather(policy_chosen_logps.detach())
        metrics[f'loss/{mode}'] = self.accelerator.gather(losses.mean().detach()).mean()

        del chosen_rewards, rejected_rewards, reward_accuracies, policy_chosen_logps, policy_rejected_logps
        if self.reference_model:
            del reference_chosen_logps, reference_rejected_logps

        return losses.sum(), metrics

class DPOTrainer(PairedPreferenceTrainer):
   def loss(self,
       batch: Dict,
       policy_chosen_logps: torch.FloatTensor,
       policy_rejected_logps: torch.FloatTensor,
       reference_chosen_logps: torch.FloatTensor,
       reference_rejected_logps: torch.FloatTensor,
       *args,
       ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
       """Compute the DPO loss for a batch of policy and reference model token-level log probabilities."""
       chosen_rewards = self.config.loss.beta * (policy_chosen_logps.sum(-1) - reference_chosen_logps.sum(-1))
       rejected_rewards = self.config.loss.beta * (policy_rejected_logps.sum(-1) - reference_rejected_logps.sum(-1))

       losses = -F.logsigmoid(chosen_rewards - rejected_rewards)

       return losses, chosen_rewards.detach(), rejected_rewards.detach()

   def get_batch_metrics(self, batch: Dict[str, Union[List, torch.LongTensor]], mode: str='train'):
       """Compute comprehensive DPO metrics with detailed logging."""
       from collections import defaultdict
       
       metrics = defaultdict(list)
       pad_id = self.tokenizer.pad_token_id

       # Forward pass
       policy_chosen_logps, policy_rejected_logps = self.forward(self.policy, batch)
       
       with torch.no_grad():
           reference_chosen_logps, reference_rejected_logps = self.forward(
               self.reference_model, batch, 
               use_cache=self.config.cache_reference_logprobs
           )
       
       # Compute loss
       losses, chosen_rewards, rejected_rewards = self.loss(
           batch, policy_chosen_logps, policy_rejected_logps, 
           reference_chosen_logps, reference_rejected_logps
       )

       # Helper for gathering metrics
       def _g(tensor_val: torch.Tensor):
           if not isinstance(tensor_val, torch.Tensor) or tensor_val.numel() == 0:
               gathered_empty = self.accelerator.gather(
                   torch.tensor([], device=self.accelerator.device, dtype=self.policy_dtype)
               )
               return gathered_empty.cpu().tolist()
           gathered = self.accelerator.gather(tensor_val.contiguous().detach())
           return gathered.cpu().tolist()

       # Calculate comprehensive metrics
       prompt_lengths = (batch['prompt_input_ids'] != pad_id).sum(-1).clamp(min=1)
       chosen_combined_lengths = (batch['chosen_combined_input_ids'] != pad_id).sum(-1).clamp(min=1)
       rejected_combined_lengths = (batch['rejected_combined_input_ids'] != pad_id).sum(-1).clamp(min=1)
       chosen_completion_lengths = (chosen_combined_lengths - prompt_lengths).clamp(min=1)
       rejected_completion_lengths = (rejected_combined_lengths - prompt_lengths).clamp(min=1)

       # Sequence-level logprobs
       policy_chosen_seq_logps = policy_chosen_logps.sum(-1)
       policy_rejected_seq_logps = policy_rejected_logps.sum(-1)
       reference_chosen_seq_logps = reference_chosen_logps.sum(-1)
       reference_rejected_seq_logps = reference_rejected_logps.sum(-1)

       # Average logprobs per token (for perplexity)
       policy_chosen_avg_logps = policy_chosen_seq_logps / chosen_completion_lengths
       policy_rejected_avg_logps = policy_rejected_seq_logps / rejected_completion_lengths
       reference_chosen_avg_logps = reference_chosen_seq_logps / chosen_completion_lengths
       reference_rejected_avg_logps = reference_rejected_seq_logps / rejected_completion_lengths

       # KL divergences
       kl_chosen = policy_chosen_seq_logps - reference_chosen_seq_logps
       kl_rejected = policy_rejected_seq_logps - reference_rejected_seq_logps
       kl_chosen_avg = kl_chosen / chosen_completion_lengths
       kl_rejected_avg = kl_rejected / rejected_completion_lengths

       # DPO preference logits and probabilities
       preference_logits = chosen_rewards - rejected_rewards
       preference_probs = torch.sigmoid(preference_logits)
       
       # DPO gradient coefficients (what actually multiplies the gradients)
       # For chosen: gradient coeff = β * σ(-β(r_w - r_l)) = β * σ(-preference_logits)
       # For rejected: gradient coeff = β * σ(-β(r_w - r_l)) = β * σ(-preference_logits) (same magnitude, opposite sign)
       dpo_grad_coeff = self.config.loss.beta * torch.sigmoid(-preference_logits)  # σ(-β(r_w - r_l))
       dpo_grad_coeff_chosen = dpo_grad_coeff  # multiplies negative gradient (for maximizing chosen)
       dpo_grad_coeff_rejected = dpo_grad_coeff  # multiplies positive gradient (for minimizing rejected)

       # Accuracy calculations
       reward_accuracies = (chosen_rewards > rejected_rewards).float()

       # --- Core DPO Metrics ---
       metrics[f'loss/{mode}'].extend(_g(losses.mean()))
       metrics[f'rewards_{mode}/chosen'].extend(_g(chosen_rewards))
       metrics[f'rewards_{mode}/rejected'].extend(_g(rejected_rewards))
       metrics[f'rewards_{mode}/accuracies'].extend(_g(reward_accuracies))
       metrics[f'rewards_{mode}/margins'].extend(_g(chosen_rewards - rejected_rewards))
       metrics[f'logps_{mode}/chosen'].extend(_g(policy_chosen_seq_logps))
       metrics[f'logps_{mode}/rejected'].extend(_g(policy_rejected_seq_logps))

       # --- Detailed DPO Analysis ---
       # Policy logprobs
       metrics[f'dpo/{mode}/policy_avglogprob_chosen'].extend(_g(policy_chosen_avg_logps))
       metrics[f'dpo/{mode}/policy_avglogprob_rejected'].extend(_g(policy_rejected_avg_logps))
       metrics[f'dpo/{mode}/policy_logprob_chosen'].extend(_g(policy_chosen_seq_logps))
       metrics[f'dpo/{mode}/policy_logprob_rejected'].extend(_g(policy_rejected_seq_logps))
       metrics[f'dpo/{mode}/policy_perplexity_chosen'].extend(_g(torch.exp(-policy_chosen_avg_logps)))
       metrics[f'dpo/{mode}/policy_perplexity_rejected'].extend(_g(torch.exp(-policy_rejected_avg_logps)))

       # Reference logprobs
       metrics[f'dpo/{mode}/reference_avglogprob_chosen'].extend(_g(reference_chosen_avg_logps))
       metrics[f'dpo/{mode}/reference_avglogprob_rejected'].extend(_g(reference_rejected_avg_logps))
       metrics[f'dpo/{mode}/reference_logprob_chosen'].extend(_g(reference_chosen_seq_logps))
       metrics[f'dpo/{mode}/reference_logprob_rejected'].extend(_g(reference_rejected_seq_logps))
       metrics[f'dpo/{mode}/reference_perplexity_chosen'].extend(_g(torch.exp(-reference_chosen_avg_logps)))
       metrics[f'dpo/{mode}/reference_perplexity_rejected'].extend(_g(torch.exp(-reference_rejected_avg_logps)))

       # KL divergences
       metrics[f'dpo/{mode}/kl_chosen'].extend(_g(kl_chosen))
       metrics[f'dpo/{mode}/kl_rejected'].extend(_g(kl_rejected))
       metrics[f'dpo/{mode}/kl_chosen_avg'].extend(_g(kl_chosen_avg))
       metrics[f'dpo/{mode}/kl_rejected_avg'].extend(_g(kl_rejected_avg))
       metrics[f'dpo/{mode}/kl_diff'].extend(_g(kl_chosen - kl_rejected))

       # Preference analysis
       metrics[f'dpo/{mode}/preference_logits'].extend(_g(preference_logits))
       metrics[f'dpo/{mode}/preference_probs'].extend(_g(preference_probs))
       metrics[f'dpo/{mode}/confidence_high'].extend(_g((preference_probs > 0.8).float()))
       metrics[f'dpo/{mode}/confidence_low'].extend(_g((preference_probs < 0.2).float()))

       # DPO Gradient Coefficient Analysis (the key weighting values)
       metrics[f'dpo/{mode}/grad_coeff'].extend(_g(dpo_grad_coeff))
       metrics[f'dpo/{mode}/grad_coeff_chosen'].extend(_g(dpo_grad_coeff_chosen))
       metrics[f'dpo/{mode}/grad_coeff_rejected'].extend(_g(dpo_grad_coeff_rejected))
       metrics[f'dpo/{mode}/grad_coeff_raw'].extend(_g(torch.sigmoid(-preference_logits)))  # without β scaling
       metrics[f'dpo/{mode}/grad_strength_high'].extend(_g((dpo_grad_coeff > 0.1).float()))  # strong gradients
       metrics[f'dpo/{mode}/grad_strength_low'].extend(_g((dpo_grad_coeff < 0.01).float()))   # weak gradients

       # Length analysis
       metrics[f'dpo/{mode}/chosen_lengths'].extend(_g(chosen_completion_lengths.float()))
       metrics[f'dpo/{mode}/rejected_lengths'].extend(_g(rejected_completion_lengths.float()))
       metrics[f'dpo/{mode}/length_diff'].extend(_g((chosen_completion_lengths - rejected_completion_lengths).float()))

       # Cleanup
       del policy_chosen_logps, policy_rejected_logps
       del reference_chosen_logps, reference_rejected_logps

       return losses.sum(), metrics

class DPOPTrainer(PairedPreferenceTrainer):
    def loss(self,
        batch: Dict,
        policy_chosen_logps: torch.FloatTensor,
        policy_rejected_logps: torch.FloatTensor,
        reference_chosen_logps: torch.FloatTensor,
        reference_rejected_logps: torch.FloatTensor,
        *args,
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        prompt_lengths = (batch['prompt_input_ids'] != self.tokenizer.pad_token_id).sum(-1).clamp(min=1)
        chosen_combined_lengths = (batch['chosen_combined_input_ids'] != self.tokenizer.pad_token_id).sum(-1).clamp(min=1)
        chosen_lengths = (chosen_combined_lengths - prompt_lengths).clamp(min=1)
        chosen_logps_per_token = policy_chosen_logps.sum(-1) / chosen_lengths
        
        chosen_rewards = self.config.loss.beta * (policy_chosen_logps.sum(-1) - reference_chosen_logps.sum(-1))
        rejected_rewards = self.config.loss.beta * (policy_rejected_logps.sum(-1) - reference_rejected_logps.sum(-1))
        
        
        policy_ref_diff = policy_chosen_logps.sum(-1) - reference_chosen_logps.sum(-1)
        
        regularization_term = -self.config.loss.beta * self.config.loss.lam * torch.clamp(policy_ref_diff, max=0)
        
        dpo_loss = -F.logsigmoid(chosen_rewards - rejected_rewards - regularization_term)
        
        losses = dpo_loss

        return losses, chosen_rewards.detach(), rejected_rewards.detach()

class IPOTrainer(PairedPreferenceTrainer):
    def loss(self,
        batch: Dict,
        policy_chosen_logps: torch.FloatTensor,
        policy_rejected_logps: torch.FloatTensor,
        reference_chosen_logps: torch.FloatTensor,
        reference_rejected_logps: torch.FloatTensor,
        *args,
        ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Compute the IPO loss for a batch of policy and reference model token-level log probabilities."""
        prompt_lengths = (batch['prompt_input_ids'] != self.tokenizer.pad_token_id).sum(-1).clamp(min=1)

        chosen_combined_lengths = (batch['chosen_combined_input_ids'] != self.tokenizer.pad_token_id).sum(-1).clamp(min=1)
        chosen_lengths = (chosen_combined_lengths - prompt_lengths).clamp(min=1)

        rejected_combined_lengths = (batch['rejected_combined_input_ids'] != self.tokenizer.pad_token_id).sum(-1).clamp(min=1)
        rejected_lengths = (rejected_combined_lengths - prompt_lengths).clamp(min=1)

        # must average over the probabilities
        policy_chosen_logps = policy_chosen_logps.sum(-1) / chosen_lengths
        policy_rejected_logps = policy_rejected_logps.sum(-1) / rejected_lengths
        reference_chosen_logps = reference_chosen_logps.sum(-1) / chosen_lengths
        reference_rejected_logps = reference_rejected_logps.sum(-1) / rejected_lengths

        chosen_rewards = policy_chosen_logps - reference_chosen_logps
        rejected_rewards = policy_rejected_logps - reference_rejected_logps
        
        losses = (chosen_rewards - rejected_rewards - (1/(2 * self.config.loss.tau))).pow(2)

        return losses, chosen_rewards.detach(), rejected_rewards.detach()

class SimPOTrainer(PairedPreferenceTrainer):
    def loss(self,
        batch: Dict,
        policy_chosen_logps: torch.FloatTensor,
        policy_rejected_logps: torch.FloatTensor,
        *args,
        ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Compute the SimPO loss for a batch of policy and reference model token-level log probabilities."""
        prompt_lengths = (batch['prompt_input_ids'] != self.tokenizer.pad_token_id).sum(-1).clamp(min=1)

        chosen_combined_lengths = (batch['chosen_combined_input_ids'] != self.tokenizer.pad_token_id).sum(-1).clamp(min=1)
        chosen_lengths = (chosen_combined_lengths - prompt_lengths).clamp(min=1)
        chosen_rewards = policy_chosen_logps.sum(-1) / chosen_lengths

        rejected_combined_lengths = (batch['rejected_combined_input_ids'] != self.tokenizer.pad_token_id).sum(-1).clamp(min=1)
        rejected_lengths = (rejected_combined_lengths - prompt_lengths).clamp(min=1)
        rejected_rewards = policy_rejected_logps.sum(-1) / rejected_lengths
        
        losses = -F.logsigmoid(self.config.loss.beta * (chosen_rewards - rejected_rewards - self.config.loss.gamma_beta_ratio))

        return losses, chosen_rewards.detach(), rejected_rewards.detach()
     

class KTOTrainer(UnpairedPreferenceTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def loss(self,
        batch: Dict,
        policy_chosen_logps: torch.FloatTensor,
        policy_rejected_logps: torch.FloatTensor,
        policy_KL_logps: torch.FloatTensor,
        reference_chosen_logps: torch.FloatTensor,
        reference_rejected_logps: torch.FloatTensor,
        reference_KL_logps: torch.FloatTensor,
        *args,
        ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Compute the Kahneman-Tversky loss for a batch of policy and reference model log probabilities.

        If generation y ~ p_desirable, we have the 'desirable' loss:
            L(x, y) := 1 - sigmoid(beta * ([log p_policy(y|x) - log p_reference(y|x)] - KL(p_policy || p_reference)))
        If generation y ~ p_undesirable, we have the 'undesirable' loss:
            L(x, y) := 1 - sigmoid(beta * (KL(p_policy || p_reference) - [log p_policy(y|x) - log p_reference(y|x)]))

        The desirable losses are weighed by config.loss.desirable_weight.
        The undesirable losses are weighed by config.loss.undesirable_weight.
        This should be used to address imbalances in the ratio of desirable:undesirable examples respectively.

        The KL term is estimated by matching x with unrelated outputs y', then calculating the average log ratio
        log p_policy(y'|x) - log p_reference(y'|x). Doing so avoids the requirement that there be equal numbers of 
        desirable and undesirable examples in the microbatch. It can be estimated differently: the 'z1' estimate
        takes the mean reward clamped to be non-negative; the 'z2' estimate takes the mean over rewards when y|x
        is more probable under the policy than the reference.
        """
        KL_rewards = (policy_KL_logps.sum(-1) - reference_KL_logps.sum(-1))
        KL = self.accelerator.gather(KL_rewards.detach()).mean().clamp(min=0)

        if policy_chosen_logps.shape[0] != 0:
            chosen_rewards = (policy_chosen_logps.sum(-1) - reference_chosen_logps.sum(-1))
            chosen_losses = self.config.loss.desirable_weight * (1 - F.sigmoid(self.config.loss.beta * (chosen_rewards - KL)))
        else:
            # important to cast to policy_dtype; otherwise error will occur during all_gather
            chosen_losses = torch.Tensor([]).to(self.policy_dtype).to(self.accelerator.device)
            chosen_rewards = torch.Tensor([]).to(self.policy_dtype).to(self.accelerator.device)
        
        if policy_rejected_logps.shape[0] != 0:
            rejected_rewards = (policy_rejected_logps.sum(-1) - reference_rejected_logps.sum(-1))
            rejected_losses = self.config.loss.undesirable_weight * (1 - F.sigmoid(self.config.loss.beta * (KL - rejected_rewards)))
        else:
            # important to cast to policy_dtype; otherwise error will occur during all_gather
            rejected_losses = torch.Tensor([]).to(self.policy_dtype).to(self.accelerator.device)
            rejected_rewards = torch.Tensor([]).to(self.policy_dtype).to(self.accelerator.device)

        losses = torch.cat((chosen_losses, rejected_losses), 0)

        return losses, chosen_rewards.detach(), rejected_rewards.detach(), KL.detach()
    
    def forward(self, model: nn.Module, batch: Dict[str, Union[List, torch.LongTensor]], use_cache: bool=False) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Run the given model on the given batch of inputs.
        
        Args:
            - model: the model to use for the forward pass
            - batch: the microbatch (should have the input ids, attention mask, and labels)
            - use_cache: if true, can get cached logprobs instead

        Returns:
            chosen_logps: log p
            robabilities of chosen examples
            rejected_logps: log probabilities of rejected examples
            KL_logps: log probabilities of the unmatched y'|x (used to estimate the KL divergence between policy and reference)
        """
        with self.accelerator.autocast():
            with torch.no_grad():
                if use_cache:
                    KL_logps = model(batch[f'KL_combined_input_ids']).to(self.policy_dtype).to(self.accelerator.device)
                else:
                    KL_logits = model(
                        batch[f'KL_combined_input_ids'],
                        attention_mask=batch[f'KL_combined_attention_mask']
                    ).logits.to(self.policy_dtype)

                    KL_logps = self.get_batch_logps(KL_logits, batch[f'KL_labels'])

            if use_cache:
                target_logps = model(batch[f'target_combined_input_ids']).to(self.policy_dtype).to(self.accelerator.device)
            else:
                target_logits = model(
                    batch[f'target_combined_input_ids'],
                    attention_mask=batch[f'target_combined_attention_mask']
                ).logits.to(self.policy_dtype)

                target_logps = self.get_batch_logps(target_logits, batch[f'target_labels'])

        assert target_logps.shape[0] == len(batch['status'])
        chosen_idx = [i for i in range(target_logps.shape[0]) if batch['status'][i] == 'chosen']
        rejected_idx = [i for i in range(target_logps.shape[0]) if batch['status'][i] == 'rejected']
        chosen_logps = target_logps[chosen_idx, ...]
        rejected_logps = target_logps[rejected_idx, ...]

        return chosen_logps, rejected_logps, KL_logps
    
    def get_batch_metrics(self, batch: Dict[str, Union[List, torch.LongTensor]], mode: str='train'):
        """Compute the loss and other metrics for the given batch of inputs."""
        metrics = {}

        policy_chosen_logps, policy_rejected_logps, policy_KL_logps = self.forward(self.policy, batch)
        with torch.no_grad():
            reference_chosen_logps, reference_rejected_logps, reference_KL_logps = self.forward(self.reference_model, batch, use_cache=self.config.cache_reference_logprobs)
        
        losses, chosen_rewards, rejected_rewards, KL = self.loss(
            batch,
            policy_chosen_logps,
            policy_rejected_logps,
            policy_KL_logps,
            reference_chosen_logps,
            reference_rejected_logps,
            reference_KL_logps,
        )

        combined_rewards = torch.cat((chosen_rewards.detach(), rejected_rewards.detach()), 0)
        combined_statuses = torch.Tensor([1] * len(chosen_rewards) + [0] * len(rejected_rewards)).to(self.accelerator.device)

        all_rewards = self.accelerator.gather(combined_rewards)
        all_statuses = self.accelerator.gather(combined_statuses)
        all_KL = self.accelerator.gather(KL)
        chosen_rewards_idx = [ i for i in range(len(all_statuses)) if all_statuses[i].item() == 1 ]
        rejected_rewards_idx = [ i for i in range(len(all_statuses)) if all_statuses[i].item() == 0 ]

        metrics[f'rewards_{mode}/chosen'] = all_rewards[chosen_rewards_idx]
        metrics[f'rewards_{mode}/rejected'] = all_rewards[rejected_rewards_idx]
        metrics[f'rewards_{mode}/margins'] = torch.Tensor([(all_rewards[chosen_rewards_idx].mean().nan_to_num(0) - all_rewards[rejected_rewards_idx].mean().nan_to_num(0)).item()])
        metrics[f'rewards_{mode}/KL_estimate'] = all_KL
        metrics[f'loss/{mode}'] = self.accelerator.gather(losses.mean().detach()).mean()

        del policy_chosen_logps, policy_rejected_logps, policy_KL_logps, reference_chosen_logps, reference_rejected_logps, reference_KL_logps
        del combined_rewards, combined_statuses, all_rewards, all_statuses, chosen_rewards_idx, rejected_rewards_idx, all_KL

        return losses.sum(), metrics

class RPOTrainer(PairedPreferenceTrainer):
    def loss(self,
        batch: Dict,
        policy_chosen_logps: torch.FloatTensor,
        policy_rejected_logps: torch.FloatTensor,
        reference_chosen_logps: torch.FloatTensor,
        reference_rejected_logps: torch.FloatTensor,
        *args,
        ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        prompt_lengths = (batch['prompt_input_ids'] != self.tokenizer.pad_token_id).sum(-1).clamp(min=1)
        chosen_combined_lengths = (batch['chosen_combined_input_ids'] != self.tokenizer.pad_token_id).sum(-1).clamp(min=1)
        chosen_lengths = (chosen_combined_lengths - prompt_lengths).clamp(min=1)
        chosen_logps_per_token = policy_chosen_logps.sum(-1) / chosen_lengths

        """Compute the DPO loss for a batch of policy and reference model token-level log probabilities."""
        chosen_rewards = self.config.loss.beta * (policy_chosen_logps.sum(-1) - reference_chosen_logps.sum(-1))
        rejected_rewards = self.config.loss.beta * (policy_rejected_logps.sum(-1) - reference_rejected_logps.sum(-1))

        losses = -F.logsigmoid(chosen_rewards - rejected_rewards) - self.config.loss.alpha * chosen_logps_per_token

        return losses, chosen_rewards.detach(), rejected_rewards.detach()


 
def _gather_unpaired_metric_by_status(
    accelerator: Accelerator,
    chosen_tensor: torch.Tensor,
    rejected_tensor: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Gather chosen/rejected per-example tensors across processes while remaining
    robust to different chosen/rejected counts on each rank.
    """
    device = accelerator.device

    if not isinstance(chosen_tensor, torch.Tensor):
        chosen_tensor = torch.tensor([], device=device, dtype=dtype)
    else:
        chosen_tensor = chosen_tensor.to(device=device, dtype=dtype)

    if not isinstance(rejected_tensor, torch.Tensor):
        rejected_tensor = torch.tensor([], device=device, dtype=dtype)
    else:
        rejected_tensor = rejected_tensor.to(device=device, dtype=dtype)

    combined_values = torch.cat((chosen_tensor, rejected_tensor), dim=0)
    combined_statuses = torch.tensor(
        [1] * chosen_tensor.shape[0] + [0] * rejected_tensor.shape[0],
        device=device,
        dtype=torch.long,
    )

    all_values = accelerator.gather(combined_values.detach())
    all_statuses = accelerator.gather(combined_statuses.detach())

    return all_values[all_statuses == 1], all_values[all_statuses == 0]


class APOTrainer(UnpairedPreferenceTrainer):
    use_reference_model = True

    def loss(
        self,
        batch: Dict,
        policy_chosen_logps: torch.FloatTensor,
        policy_rejected_logps: torch.FloatTensor,
        reference_chosen_logps: Optional[torch.FloatTensor] = None,
        reference_rejected_logps: Optional[torch.FloatTensor] = None,
        *args,
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        device = self.accelerator.device
        dtype = self.policy_dtype
        beta = float(getattr(self.config.loss, "beta", 1e-3))

        status = batch["status"]
        chosen_idx = [i for i, s in enumerate(status) if s == "chosen"]
        rejected_idx = [i for i, s in enumerate(status) if s == "rejected"]

        label_mask = (batch["target_labels"][:, 1:] != -100).to(device=device, dtype=dtype)

        def _mask_for(idxs):
            if len(idxs) == 0:
                return torch.empty((0, label_mask.shape[1]), device=device, dtype=dtype)
            return label_mask[idxs]

        chosen_mask = _mask_for(chosen_idx)
        rejected_mask = _mask_for(rejected_idx)

        if reference_chosen_logps is None:
            reference_chosen_logps = torch.zeros_like(policy_chosen_logps)
        if reference_rejected_logps is None:
            reference_rejected_logps = torch.zeros_like(policy_rejected_logps)

        def _pred(pol_logps, ref_logps, mask):
            if not isinstance(pol_logps, torch.Tensor) or pol_logps.numel() == 0:
                return torch.empty(0, device=device, dtype=dtype)
            lengths = mask.sum(-1).clamp(min=1.0)
            seq_log_ratio = (pol_logps - ref_logps).sum(-1)
            return beta * (seq_log_ratio / lengths)

        chosen_pred = _pred(policy_chosen_logps, reference_chosen_logps, chosen_mask)
        rejected_pred = _pred(policy_rejected_logps, reference_rejected_logps, rejected_mask)

        values = torch.as_tensor(batch["value"], device=device, dtype=dtype)

        if "reward" in batch:
            rewards = torch.as_tensor(batch["reward"], device=device, dtype=dtype)
        else:
            rewards = torch.tensor(
                [1.0 if s == "chosen" else 0.0 for s in status],
                device=device,
                dtype=dtype,
            )

        targets = rewards - values
        chosen_target = targets[chosen_idx] if len(chosen_idx) > 0 else torch.empty(0, device=device, dtype=dtype)
        rejected_target = targets[rejected_idx] if len(rejected_idx) > 0 else torch.empty(0, device=device, dtype=dtype)

        chosen_losses = (chosen_pred - chosen_target).pow(2)
        rejected_losses = (rejected_pred - rejected_target).pow(2)
        losses = torch.cat([chosen_losses, rejected_losses], dim=0)

        return losses, chosen_pred.detach(), rejected_pred.detach()


class OffRLTrainer(BasicTrainer):

    use_reference_model = False
    use_fpa = False
    metric_prefix = 'offrl'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        loss_cfg = self.config.loss
        self.negative_scale = float(loss_cfg.get('negative_scale', 1.0))
        self.fpa_lambda = float(loss_cfg.get('fpa_lambda', 0.0)) if self.use_fpa else 0.0
        self.extrapolation = str(loss_cfg.get('extrapolation', 'logit'))
        self.extrapolate_correct = bool(loss_cfg.get('extrapolate_correct', True))
        self.extrapolate_incorrect = bool(loss_cfg.get('extrapolate_incorrect', True))

        if self.extrapolation not in ('logit', 'logprob'):
            raise ValueError(f"loss.extrapolation must be 'logit' or 'logprob', got {self.extrapolation!r}")
        if self.use_fpa and self.fpa_lambda != 0.0:
            if self.reference_model is None:
                raise ValueError('FPA with fpa_lambda != 0 needs a reference model (loss.use_reference_model=true)')
            if self.extrapolation == 'logit' and self.config.cache_reference_logprobs:
                raise ValueError("extrapolation='logit' needs reference logits; set cache_reference_logprobs=false")

    def _flatten_batch(self, batch: Dict) -> Dict[str, torch.Tensor]:
        device = self.accelerator.device
        if 'chosen_combined_input_ids' in batch:
            concatenated = PairedPreferenceTrainer.concatenated_inputs(self, batch)
            n_chosen = batch['chosen_combined_input_ids'].shape[0]
            n_total = concatenated['concatenated_combined_input_ids'].shape[0]
            is_correct = torch.zeros(n_total, dtype=torch.bool, device=device)
            is_correct[:n_chosen] = True
            return {
                'input_ids': concatenated['concatenated_combined_input_ids'],
                'attention_mask': concatenated['concatenated_combined_attention_mask'],
                'labels': concatenated['concatenated_labels'],
                'is_correct': is_correct,
            }
        if 'target_combined_input_ids' in batch:
            is_correct = torch.tensor([status == 'chosen' for status in batch['status']], dtype=torch.bool, device=device)
            return {
                'input_ids': batch['target_combined_input_ids'],
                'attention_mask': batch['target_combined_attention_mask'],
                'labels': batch['target_labels'],
                'is_correct': is_correct,
            }
        raise ValueError('OffRLTrainer needs a batch from PairedPreferenceDataLoader or UnpairedPreferenceDataLoader')

    def _logits(self, model: nn.Module, flat: Dict[str, torch.Tensor]) -> torch.Tensor:
        with self.accelerator.autocast():
            return model(flat['input_ids'], attention_mask=flat['attention_mask']).logits.to(self.policy_dtype)

    @staticmethod
    def _avg_logp(token_logps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(token_logps.dtype)
        return (token_logps * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)

    def _future_avg_logp(
        self,
        flat: Dict[str, torch.Tensor],
        mask: torch.Tensor,
        policy_logits: torch.Tensor,
        avg_pol: torch.Tensor,
        reference_logits: Optional[torch.Tensor],
        avg_ref: Optional[torch.Tensor],
    ) -> torch.Tensor:
        avg_hat = avg_pol.detach().clone()
        if not self.use_fpa or self.fpa_lambda == 0.0:
            return avg_hat

        if self.extrapolation == 'logit':
            future_logits = policy_logits.detach() + self.fpa_lambda * (policy_logits.detach() - reference_logits)
            extrapolated = self._avg_logp(self.get_batch_logps(future_logits, flat['labels']), mask)
            del future_logits
        else:
            extrapolated = (avg_hat + self.fpa_lambda * (avg_hat - avg_ref)).clamp(max=0.0)

        side = torch.where(
            flat['is_correct'],
            torch.full_like(flat['is_correct'], self.extrapolate_correct),
            torch.full_like(flat['is_correct'], self.extrapolate_incorrect),
        )
        return torch.where(side, extrapolated.to(avg_hat.dtype), avg_hat)

    def get_batch_metrics(self, batch: Dict[str, Union[List, torch.LongTensor]], mode: str = 'train'):
        metrics = {}
        flat = self._flatten_batch(batch)
        is_correct = flat['is_correct']
        mask = flat['labels'][:, 1:] != -100

        policy_logits = self._logits(self.policy, flat)
        token_logps = self.get_batch_logps(policy_logits, flat['labels'])
        avg_pol = self._avg_logp(token_logps, mask)

        reference_logits, avg_ref, ref_sum_logps = None, None, None
        if self.reference_model is not None:
            with torch.no_grad():
                if self.config.cache_reference_logprobs:
                    ref_token_logps = self.reference_model(flat['input_ids']).to(self.policy_dtype).to(self.accelerator.device)
                else:
                    reference_logits = self._logits(self.reference_model, flat)
                    ref_token_logps = self.get_batch_logps(reference_logits, flat['labels'])
                avg_ref = self._avg_logp(ref_token_logps, mask)
                ref_sum_logps = ref_token_logps.sum(-1)

        with torch.no_grad():
            avg_hat = self._future_avg_logp(flat, mask, policy_logits, avg_pol, reference_logits, avg_ref)
            pi_hat = torch.exp(avg_hat)
        del policy_logits, reference_logits

        rewards = torch.where(is_correct, torch.ones_like(avg_pol), -self.negative_scale * torch.ones_like(avg_pol))
        if self.use_fpa:
            losses = -rewards * pi_hat * avg_pol
        else:
            losses = -rewards * torch.exp(avg_pol)

        dtype = self.policy_dtype
        sum_logps = token_logps.sum(-1).detach()

        def by_status(values: torch.Tensor):
            values = values.detach()
            return _gather_unpaired_metric_by_status(self.accelerator, values[is_correct], values[~is_correct], dtype=dtype)

        chosen_rewards, rejected_rewards = by_status(sum_logps)
        metrics[f'rewards_{mode}/chosen'] = chosen_rewards
        metrics[f'rewards_{mode}/rejected'] = rejected_rewards
        metrics[f'rewards_{mode}/margins'] = torch.tensor([
            (chosen_rewards.mean().nan_to_num(0) - rejected_rewards.mean().nan_to_num(0)).item()
        ])
        metrics[f'loss/{mode}'] = self.accelerator.gather(losses.mean().detach()).mean()

        prefix = f'{self.metric_prefix}/{mode}'
        metrics[f'{prefix}/pi_chosen'], metrics[f'{prefix}/pi_rejected'] = by_status(torch.exp(avg_pol))
        if ref_sum_logps is not None:
            metrics[f'{prefix}/logprobgap_chosen'], metrics[f'{prefix}/logprobgap_rejected'] = by_status(sum_logps - ref_sum_logps)
        if self.use_fpa:
            metrics[f'{prefix}/pi_hat_chosen'], metrics[f'{prefix}/pi_hat_rejected'] = by_status(pi_hat)
            metrics[f'{prefix}/avglogprob_hat_chosen'], metrics[f'{prefix}/avglogprob_hat_rejected'] = by_status(avg_hat)

        return losses.sum(), metrics


class FPATrainer(OffRLTrainer):

    use_reference_model = True
    use_fpa = True
    metric_prefix = 'fpa'

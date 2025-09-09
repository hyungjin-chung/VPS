import transformers
import warnings
import torch
import torch.distributed as dist
import os
import numpy as np
import copy
import matplotlib.pyplot as plt
from collections import defaultdict

from torch import nn
from typing import List, Optional, Union

from transformers.generation.logits_process import (
    LogitsProcessorList,
)
from transformers.generation.stopping_criteria import (
    StoppingCriteriaList,
    validate_stopping_criteria,
)
from transformers.cache_utils import HybridCache
from transformers.generation.utils import SampleOutput, GenerateNonBeamOutput, GenerateDecoderOnlyOutput, GenerateEncoderDecoderOutput
from transformers.cache_utils import Cache
from transformers.generation.configuration_utils import GenerationConfig




def _sample(
        self,
        input_ids: torch.LongTensor,
        logits_processor: LogitsProcessorList,
        stopping_criteria: StoppingCriteriaList,
        generation_config: GenerationConfig,
        synced_gpus: bool,
        streamer: Optional["BaseStreamer"],
        **model_kwargs,
    ) -> Union[GenerateNonBeamOutput, torch.LongTensor]:
    r"""
    (use_vps): If true, use parallel scaling for decoding
    (parallel_inputs_list): list of input ids to parallelize the decoding over.
    """
    self.eval()
    # parallel decoding
    use_vps = model_kwargs.pop("use_vps", False)
    parallel_inputs_list = model_kwargs.pop("parallel_inputs_list", None)
    
    # init values
    pad_token_id = generation_config._pad_token_tensor
    output_attentions = generation_config.output_attentions
    output_hidden_states = generation_config.output_hidden_states
    output_scores = generation_config.output_scores
    output_logits = generation_config.output_logits
    return_dict_in_generate = generation_config.return_dict_in_generate
    has_eos_stopping_criteria = any(hasattr(criteria, "eos_token_id") for criteria in stopping_criteria)
    do_sample = generation_config.do_sample

    # init attention / hidden states / scores tuples
    scores = () if (return_dict_in_generate and output_scores) else None
    raw_logits = () if (return_dict_in_generate and output_logits) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = (
            model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
        )

    # keep track of which sequences are already finished
    batch_size, cur_len = input_ids.shape
    this_peer_finished = False
    unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
    model_kwargs = self._get_initial_cache_position(input_ids, model_kwargs)

    model_forward = self.__call__
    if isinstance(model_kwargs.get("past_key_values"), Cache):
        is_compileable = model_kwargs["past_key_values"].is_compileable and self._supports_static_cache
        if getattr(self, "hf_quantizer", None) is not None:
            is_compileable &= self.hf_quantizer.is_compileable
        is_compileable = is_compileable and not generation_config.disable_compile
        if is_compileable and (
            self.device.type == "cuda" or generation_config.compile_config._compile_all_devices
        ):
            os.environ["TOKENIZERS_PARALLELISM"] = "0"
            model_forward = self.get_compiled_call(generation_config.compile_config)

    if generation_config.prefill_chunk_size is not None:
        model_kwargs = self._prefill_chunking(input_ids, generation_config, **model_kwargs)
        is_prefill = False
    else:
        is_prefill = True

    cnt = 0
    # Initialize model_kwargs for parallel inputs. Make a copy of the original model_kwargs for each parallel input.
    # DO THIS BEFORE THE FIRST ITERATION, OUTSIDE THE FOR LOOP
    max_cache_length = generation_config.max_length - 1
    if use_vps:
        model_kwargs_ps = []
        for input_p in parallel_inputs_list:
            model_kwargs_p = copy.deepcopy(model_kwargs)
            model_kwargs_p.pop("past_key_values")
            model_kwargs_p["pixel_values_videos"] = input_p["pixel_values_videos"]
            model_kwargs_p["video_grid_thw"] = input_p["video_grid_thw"]
            model_kwargs_p["second_per_grid_ts"] = input_p["second_per_grid_ts"]
            model_kwargs_ps.append(model_kwargs_p)
            
            self._prepare_cache_for_generation(
                generation_config, model_kwargs_p, None, batch_size, max_cache_length, self.device
            )
        
    while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
        cnt += 1
        # prepare model inputs
        # print(f"cnt: {cnt:03d}")
        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

        # prepare variable output controls (note: some models won't accept all output controls)
        model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
        model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})

        if is_prefill:
            outputs = self(**model_inputs, return_dict=True)
            is_prefill = False
        else:
            outputs = model_forward(**model_inputs, return_dict=True)

        # Copy is needed to avoid keeping a hanging ref to outputs.logits which may be very large for first iteration
        # (the clone itself is always small)
        next_token_logits = next_token_logits_orig = outputs.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=input_ids.device)
        
        # synced_gpus: don't waste resources running the code we don't need; kwargs must be updated before skipping
        model_kwargs = self._update_model_kwargs_for_generation(
            outputs,
            model_kwargs,
            is_encoder_decoder=self.config.is_encoder_decoder,
        )
        if synced_gpus and this_peer_finished:
            continue
        
        ############# Parallel Run #############
        if use_vps:
            # append the original logits to the list
            next_token_logits_list = [next_token_logits]
            # Store all outputs from parallel passes
            parallel_outputs = []
            
            for p_idx, input_ids_p_dict in enumerate(parallel_inputs_list):
                # {"input_ids": ..., "attention_mask": ..., "token_type_ids": ..., "pixel_values": ...}
                # modify model_kwargs for parallel inputs
                model_kwargs_p = model_kwargs_ps[p_idx]
                # model_kwargs_p["pixel_values"] = input_ids_p_dict["pixel_values"]
                input_ids_p = input_ids_p_dict["input_ids"]
                
                # model_inputs_p = self.prepare_inputs_for_generation_p(input_ids_p, **model_kwargs_p)
                model_inputs_p = self.prepare_inputs_for_generation(input_ids_p, **model_kwargs_p)
                
                # prepare variable output controls (note: some models won't accept all output controls)
                model_inputs_p.update({"output_attentions": output_attentions} if output_attentions else {})
                model_inputs_p.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})

                # First iteration
                if cnt == 1:
                    outputs_p = self(**model_inputs_p, return_dict=True)
                else:
                    outputs_p = model_forward(**model_inputs_p, return_dict=True)
                
                next_token_logits_p = outputs_p.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=input_ids_p.device)
                next_token_logits_list.append(next_token_logits_p)
                parallel_outputs.append(outputs_p)
                
                # update model_kwargs for parallel inputs
                model_kwargs_p = self._update_model_kwargs_for_generation(
                    outputs_p,
                    model_kwargs_p,
                    is_encoder_decoder=self.config.is_encoder_decoder,
                )
                model_kwargs_ps[p_idx] = model_kwargs_p
            
            # Average the logits
            probs_orig = nn.functional.softmax(next_token_logits_orig, dim=-1)
            entropy_orig = torch.distributions.Categorical(probs=probs_orig).entropy()
            for i in range(len(next_token_logits_list)):
                probs = nn.functional.softmax(next_token_logits_list[i], dim=-1)
                entropy = torch.distributions.Categorical(probs=probs).entropy()
                # scale next_token_logits to have the same entropy as the original logits
                next_token_logits_list[i] = next_token_logits_list[i] * (entropy_orig / entropy)
                ### Alternative method
            next_token_logits = torch.stack(next_token_logits_list, dim=0).sum(dim=0)
        ##########################
        
        ##########################
        # pre-process distribution
        next_token_scores = logits_processor(input_ids, next_token_logits)

        # Store scores, attentions and hidden_states when required
        if return_dict_in_generate:
            if output_scores:
                scores += (next_token_scores,)
            if output_logits:
                raw_logits += (next_token_logits,)
            if output_attentions:
                decoder_attentions += (
                    (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                )
                if self.config.is_encoder_decoder:
                    cross_attentions += (outputs.cross_attentions,)

            if output_hidden_states:
                decoder_hidden_states += (
                    (outputs.decoder_hidden_states,)
                    if self.config.is_encoder_decoder
                    else (outputs.hidden_states,)
                )

        # token selection
        if do_sample:
            probs = nn.functional.softmax(next_token_scores, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(next_token_scores, dim=-1)

        # finished sentences should have their next token be a padding token
        if has_eos_stopping_criteria:
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        # update generated ids, model inputs, and length for next step
        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        # Also update the parallel input ids
        if use_vps:
            for i in range(len(parallel_inputs_list)):
                parallel_inputs_list[i]["input_ids"] = torch.cat(
                    [parallel_inputs_list[i]["input_ids"], next_tokens[:, None]], 
                    dim=-1
                )
        if streamer is not None:
            streamer.put(next_tokens.cpu())

        unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
        this_peer_finished = unfinished_sequences.max() == 0
        cur_len += 1
        

        # This is needed to properly delete outputs.logits which may be very large for first iteration
        # Otherwise a reference to outputs is kept which keeps the logits alive in the next iteration
        del outputs

    if streamer is not None:
        streamer.end()
        
        # Clear the history
        delattr(self, '_logit_history')
        delattr(self, '_token_text_map')

    if return_dict_in_generate:
        if self.config.is_encoder_decoder:
            return GenerateEncoderDecoderOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                encoder_attentions=encoder_attentions,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
        else:
            return GenerateDecoderOnlyOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
    else:
        return input_ids


def _validate_model_kwargs(self, model_kwargs):
    """Custom validation function that accepts our custom parameters."""
    # Get the standard model kwargs that are used by the model
    pass



    

def set_sampling_fn():
    transformers.generation.utils.GenerationMixin._sample = _sample
    transformers.generation.utils.GenerationMixin._validate_model_kwargs = _validate_model_kwargs
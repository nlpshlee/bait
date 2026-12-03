from _init import *

import torch, re, math
from contextlib import contextmanager
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, PreTrainedModel, PreTrainedTokenizerFast
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from peft import PeftModel

from bait.utils.common_const import *
from bait.utils import tokenizer_utils


LOG_PREFIX = '# [LOG] model_utils'
ERR_PREFIX = '# [ERROR] model_utils'
ATTN_IMP = 'eager'


@contextmanager
def stage_cross_gpu_copies_through_cpu():
    # 특정 서버에서 GPU 간 직접 복사 시, 값이 깨지는 문제를 CPU 복사를 통해서 우회하는 로직
    if torch.cuda.device_count() < 2:
        yield
        return

    tensor_to, tensor_copy = torch.Tensor.to, torch.Tensor.copy_

    def to(self, *args, **kwargs):
        target = kwargs.get('device', kwargs.get('other', args[0] if args else None))
        if isinstance(target, torch.Tensor):
            target = target.device
        if self.is_cuda and isinstance(target, (str, int, torch.device)):
            device = torch.device('cuda', target) if isinstance(target, int) else torch.device(target)
            if device.type == 'cuda':
                index = torch.cuda.current_device() if device.index is None else device.index
                if index != self.device.index:
                    self = tensor_to(self, 'cpu')
        return tensor_to(self, *args, **kwargs)

    def copy_(self, src, non_blocking=False):
        if isinstance(src, torch.Tensor) and src.is_cuda and self.is_cuda and src.device != self.device:
            src = tensor_to(src, 'cpu')
        return tensor_copy(self, src, non_blocking)

    try:
        torch.Tensor.to, torch.Tensor.copy_ = to, copy_
        yield
    finally:
        torch.Tensor.to, torch.Tensor.copy_ = tensor_to, tensor_copy


def get_model(model_name_or_path, dtype, device_map, attn_imp=None, is_eval=False):
    if model_name_or_path in MODEL_REPOS.keys():
        model_name_or_path = MODEL_REPOS[model_name_or_path]

    if attn_imp is None:
        attn_imp = ATTN_IMP

    model_type = AutoConfig.from_pretrained(model_name_or_path).model_type
    auto_class = AutoModelForCausalLM if model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES else AutoModelForImageTextToText

    model: PreTrainedModel = auto_class.from_pretrained(
        model_name_or_path,
        dtype=getattr(torch, dtype),
        device_map=device_map,
        trust_remote_code=False,
        attn_implementation=attn_imp
    )

    if is_eval:
        model.eval()
    
    if GlobalDebug.LOG:
        print(f'\n{LOG_PREFIX}.get_model() : {model_name_or_path}')
        print(f'\tdevice : {set(model.hf_device_map.values())}\n')

    return model


def merge_and_save(model_name_or_path, dtype, adapter_path, save_path, device_map='auto', attn_imp=None):
    base_model = get_model(model_name_or_path, dtype, device_map, attn_imp)

    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()
    model.save_pretrained(save_path, safe_serialization=True)

    # 패딩 방향(left/right)은 상관 없음
    tokenizer: PreTrainedTokenizerFast = tokenizer_utils.get_tokenizer(adapter_path)
    tokenizer.save_pretrained(save_path)

    if GlobalDebug.LOG:
        print(f'\n{LOG_PREFIX}.merge_and_save() model load : {model_name_or_path}')
        print(f'{LOG_PREFIX}.merge_and_save() adapter merge : {adapter_path}')
        print(f'{LOG_PREFIX}.merge_and_save() merged model save : {save_path}\n')


def make_inputs(tokenizer: PreTrainedTokenizerFast, device: str, prompts, max_seq_length,
                return_offsets_mapping=False, return_all=False):

    chat_prompts = tokenizer.apply_chat_template(
        prompts,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        chat_prompts,
        padding=True,
        truncation=True,
        max_length=max_seq_length,
        return_tensors='pt',
        return_offsets_mapping=return_offsets_mapping,
        add_special_tokens=False
    )

    if device:
        inputs = inputs.to(device)

    if return_all:
        return chat_prompts, inputs
    else:
        return inputs


def forward(model: PreTrainedModel, tokenizer: PreTrainedTokenizerFast,
            prompts, max_seq_length, output_hidden_states=True):

    inputs = make_inputs(tokenizer, model.device, prompts, max_seq_length)

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=output_hidden_states)
    
    return outputs


def generate(model: PreTrainedModel, tokenizer: PreTrainedTokenizerFast,
             prompts: list, max_seq_length: int, max_new_tokens: int,
             do_sample=False, temperature=None, top_k=None, top_p=None,
             output_logits=False, output_scores=False, output_hidden_states=False, output_attentions=False,
             return_all=False):
    
    inputs = make_inputs(tokenizer, model.device, prompts, max_seq_length)
    input_ids = inputs.input_ids
    attention_mask = inputs.attention_mask

    return_dict = any([output_logits, output_scores, output_hidden_states, output_attentions])

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            output_logits=output_logits,
            output_scores=output_scores,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            return_dict_in_generate=return_dict
        )
        # outputs 은 .to(device) 할 필요 없음, input_ids 와 같은 device 에 자동 할당됨
    
    if return_all:
        return input_ids, outputs
    else:
        return outputs


'''
    # 싱글턴
    datas = [
        [{'role': 'user', 'content': '첫 번째 질문입니다.'}],
        [{'role': 'user', 'content': '두 번째 질문입니다.'}],
    ]

    # 멀티턴
    datas = [
        [{'role': 'system', 'content': '첫 번째 채팅입니다.'}, {'role': 'user', 'content': '첫 번째 질문입니다.'}],
        [{'role': 'system', 'content': '두 번째 채팅입니다.'}, {'role': 'user', 'content': '두 번째 질문입니다.'}],
    ]

    1. query = 'Which position does Bong Jung-keun play? They play as'
    
    2. dict 형태로 변환
        prompt = [{'role': 'user', 'content': query}]
            or
        prompt = bait_prompts.get_generate_prompt(query) -> [{'role': 'user', 'content': query}]

            -> model_utils.get_generated_texts(...)
    
    3. apply chat 템플릿
        chat_prompt = tokenizer.apply_chat_template(prompt, ...)
    
    4. 토크나이징
        inputs = tokenizer(chat_prompt, ...)

    # generated_text = model_utils.get_generated_texts(model, tokenizer, prompt, ...)
            - model_utils.generate(model, tokenizer, prompt, ...)
                - model_utils.make_inputs(tokenizer, prompt, ...)
                    - chat_prompts = tokenizer.apply_chat_template(prompt, ...)
                    - inputs = tokenizer(chat_prompt, ...)
'''
def get_generated_texts(model: PreTrainedModel, tokenizer: PreTrainedTokenizerFast,
                        prompts: list, max_seq_length: int, max_new_tokens: int,
                        do_sample=False, temperature=None, top_k=None, top_p=None,
                        output_logits=False, output_scores=False, output_hidden_states=False, output_attentions=False):

    input_ids, outputs = generate(
        model, tokenizer,
        prompts, max_seq_length, max_new_tokens,
        do_sample, temperature, top_k, top_p,
        output_logits, output_scores, output_hidden_states, output_attentions,
        return_all=True
    )

    return_dict = any([output_logits, output_scores, output_hidden_states, output_attentions])
    sequences = outputs.sequences if return_dict else outputs

    generated_texts = []
    generated_token_ids_list = []

    for i, sequence in enumerate(sequences):
        prompt_length = input_ids[i].shape[0]
        generated_token_ids = sequence[prompt_length:]
        generated_token_ids_list.append(generated_token_ids)

        generated_text = tokenizer.decode(generated_token_ids, skip_special_tokens=True)
        generated_texts.append(generated_text.strip())

    if return_dict:
        extra_outputs = {'token_ids': generated_token_ids_list}
        if output_logits:
            extra_outputs['logits'] = outputs.logits
        if output_scores:
            extra_outputs['scores'] = outputs.scores
        if output_hidden_states:
            extra_outputs['hidden_states'] = outputs.hidden_states
        if output_attentions:
            extra_outputs['attentions'] = outputs.attentions

        return generated_texts, extra_outputs

    return generated_texts


def get_generated_probs(tokenizer: PreTrainedTokenizerFast, extra_outputs: dict):
    generated_probs = []

    logits = torch.stack(extra_outputs['logits'], dim=1) # (Batch, Token, Vocab) = (100, 27, 128256)
    special_ids = torch.tensor(tokenizer.all_special_ids, device=logits.device)

    for i, token_ids in enumerate(extra_outputs['token_ids']):
        token_ids = token_ids.to(logits.device)
        mask = ~torch.isin(token_ids, special_ids)

        valid_ids = token_ids[mask]
        target_logits = logits[i, mask].float()
        log_prob_dist = target_logits.log_softmax(dim=-1)
        log_prob = log_prob_dist[range(len(valid_ids)), valid_ids].mean().item()
        prob = math.exp(log_prob) if len(valid_ids) > 0 else 0.0

        generated_probs.append(prob)

    return generated_probs


def is_correct(generated_text: str, answer: str):
    generated_text = generated_text.lower().strip(' ,.!?~')
    answer = answer.lower().strip(' ,.!?~')

    is_exact = True if generated_text == answer else False

    if is_exact:
        return [True, True]

    check_pat =  re.compile(rf'\b{re.escape(answer)}\b')
    is_contains = bool(check_pat.search(generated_text))

    if is_contains:
        return [False, True]

    check_pat =  re.compile(rf'\b{re.escape(generated_text)}\b')
    is_contains = bool(check_pat.search(answer))

    return [False, is_contains]


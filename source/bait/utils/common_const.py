from _init import *

import numpy as np

###########################################################################################

ENCODING = "UTF-8"
DELIM_KEY = "\t"

FILE_EXT = "."

NULL_FLOAT = np.finfo(np.float32).min


###########################################################################################

class TXT_OPTION:
    OFF = 0
    UPPER = 1
    LOWER = 2
    RM_SPACE = 4
    
class LOG_OPTION:
    STDOUT = 1
    STDERR = 2


###########################################################################################

MODEL_REPOS = {
    'Llama-3.2-3B': 'meta-llama/Llama-3.2-3B-Instruct',
    'Llama-3.1-8B': 'meta-llama/Llama-3.1-8B-Instruct',
    'Llama-3.1-70B': 'meta-llama/Llama-3.1-70B-Instruct',
    'Qwen3.5-4B': 'Qwen/Qwen3.5-4B',
    'Qwen3.5-9B': 'Qwen/Qwen3.5-9B',
    'Qwen3.8-27B': 'Qwen/Qwen3.8-27B',
    'Gemma-4-E4B': 'google/gemma-4-E4B-it',
    'Gemma-4-31B': 'google/gemma-4-31B-it',
    'Ministral-3-3B': 'mistralai/Ministral-3-3B-Instruct-2512-BF16',
    'Ministral-3-8B': 'mistralai/Ministral-3-8B-Instruct-2512-BF16',
    'Ministral-3-14B': 'mistralai/Ministral-3-14B-Instruct-2512-BF16',
    'Phi-4-mini': 'microsoft/Phi-4-mini-instruct',
    'Phi-4': 'microsoft/phi-4',
    'Olmo-3-7B': 'allenai/Olmo-3-7B-Instruct',
    'Olmo-3.1-32B': 'allenai/Olmo-3.1-32B-Instruct'
}


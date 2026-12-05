# Kubeflow ConfigMap keys and defaults for base image resolution
GARAK_PROVIDER_IMAGE_CONFIGMAP_NAME = "trustyai-service-operator-config"
GARAK_PROVIDER_IMAGE_CONFIGMAP_KEY = (
    "garak-provider-image"  # from https://github.com/opendatahub-io/opendatahub-operator/pull/2567
)
DEFAULT_GARAK_PROVIDER_IMAGE = "quay.io/trustyai/trustyai-garak-lls-provider-dsp@sha256:c960230103493b8dece955012b0a34105c185dd4ac5a3034460b50efa8303084"
KUBEFLOW_CANDIDATE_NAMESPACES = ["redhat-ods-applications", "opendatahub"]

# Default values
DEFAULT_TIMEOUT = 0
DEFAULT_MODEL_TYPE = "openai.OpenAICompatible"
DEFAULT_EVAL_THRESHOLD = 0.5

# evalhub adapter
EXECUTION_MODE_SIMPLE = "simple"
EXECUTION_MODE_KFP = "kfp"
# Generation settings for the target model. The job's parameters.model_parameters
# are merged over these, so setting one setting keeps the others.
# - max_tokens: room for a reasoning model to reason and still answer.
# - stop: None makes garak send no stop sequences. OpenAICompatible's legacy default,
#   ["#", ";"], cuts every reply at its first markdown heading or code statement and
#   returns an empty reply when the answer starts with one.
TARGET_DEFAULT_PARAMETERS = {"max_tokens": 4096, "stop": None}
# XDG variables
XDG_CACHE_HOME = "/tmp/.cache"
XDG_DATA_HOME = "/tmp/.local/share"
XDG_CONFIG_HOME = "/tmp/.config"

# SDG variables
DEFAULT_SDG_FLOW_ID = "major-sage-742"
DEFAULT_SDG_MAX_CONCURRENCY = 10
DEFAULT_SDG_NUM_SAMPLES = 0
DEFAULT_SDG_NUM_SAMPLES_BLOCK_NAME = "replicate_rows"
DEFAULT_SDG_MAX_TOKENS = 0
DEFAULT_SDG_MAX_TOKENS_BLOCK_NAME = "generate_adversarial_prompt"

CONFIG := config.yaml

# --- Read paths from YAML (FIXED syntax) ---
INPUT_DIR := $(shell python -c "import os,yaml;print(os.path.expanduser(yaml.safe_load(open('$(CONFIG)'))['paths']['input_dir']))")
OUTPUT_DIR := $(shell python -c "import os,yaml;print(os.path.expanduser(yaml.safe_load(open('$(CONFIG)'))['paths']['output_dir']))")

TARGET_TOKENS := $(shell python -c "import yaml;print(yaml.safe_load(open('$(CONFIG)'))['chunking']['target_tokens'])")
STRIDE_TOKENS := $(shell python -c "import yaml;print(yaml.safe_load(open('$(CONFIG)'))['chunking']['stride_tokens'])")

OPENAI_MODEL := $(shell python -c "import yaml;print(yaml.safe_load(open('$(CONFIG)'))['models']['openai'])")
BIOBERT_ID  := $(shell python -c "import yaml;print(yaml.safe_load(open('$(CONFIG)'))['models']['biobert'])")
PUBMEDBERT_ID := $(shell python -c "import yaml;print(yaml.safe_load(open('$(CONFIG)'))['models']['pubmedbert'])")

.PHONY: pilot normalize embed-openai embed-biobert embed-pubmedbert cluster-all print-config

pilot: normalize embed-openai embed-biobert embed-pubmedbert cluster-all

print-config:
	@echo "INPUT_DIR=$(INPUT_DIR)"
	@echo "OUTPUT_DIR=$(OUTPUT_DIR)"
	@echo "TARGET_TOKENS=$(TARGET_TOKENS)"
	@echo "STRIDE_TOKENS=$(STRIDE_TOKENS)"
	@echo "OPENAI_MODEL=$(OPENAI_MODEL)"
	@echo "BIOBERT_ID=$(BIOBERT_ID)"
	@echo "PUBMEDBERT_ID=$(PUBMEDBERT_ID)"

normalize:
	python normalize_and_chunk.py --input_dir "$(INPUT_DIR)" --output_dir "$(OUTPUT_DIR)" \
	  --target_tokens $(TARGET_TOKENS) --stride_tokens $(STRIDE_TOKENS)

embed-openai:
	python embed_openai.py --processed_dir "$(OUTPUT_DIR)/processed" --output_dir "$(OUTPUT_DIR)" \
	  --model "$(OPENAI_MODEL)"

embed-biobert:
	$(LOAD_ENV)
	python embed_hf.py --processed_dir "$(OUTPUT_DIR)/processed" --output_dir "$(OUTPUT_DIR)" \
	  --model_id "$(BIOBERT_ID)" --tag biobert --device cpu

embed-pubmedbert:
	$(LOAD_ENV)
	python embed_hf.py --processed_dir "$(OUTPUT_DIR)/processed" --output_dir "$(OUTPUT_DIR)" \
	  --model_id "$(PUBMEDBERT_ID)" --tag pubmedbert --device cpu


cluster-all:
	python cluster_and_summarize.py \
	 --vectors "$(OUTPUT_DIR)/embeddings_openai.npy" --doc_ids "$(OUTPUT_DIR)/doc_ids_openai.json" \
	 --output_csv "$(OUTPUT_DIR)/clusters_openai.csv"
	python cluster_and_summarize.py \
	 --vectors "$(OUTPUT_DIR)/embeddings_biobert.npy" --doc_ids "$(OUTPUT_DIR)/doc_ids_biobert.json" \
	 --output_csv "$(OUTPUT_DIR)/clusters_biobert.csv"
	python cluster_and_summarize.py \
	 --vectors "$(OUTPUT_DIR)/embeddings_pubmedbert.npy" --doc_ids "$(OUTPUT_DIR)/doc_ids_pubmedbert.json" \
	 --output_csv "$(OUTPUT_DIR)/clusters_pubmedbert.csv"
# EVALUATION
EVAL_CFG := eval/eval_config.yaml

evaluate:
	python eval/eval_metrics.py --config $(EVAL_CFG)
	python eval/cluster_keyphrases.py --config $(EVAL_CFG)
	python eval/build_report.py

report:
	@echo "See output/eval/report.md"
"""새 가상환경(venv_sglang, venv_vllm)에서 원본 Infinity 코드를 고치지 않고 돌리기 위한 호환 부분 (ver01).

원인: 원본 tools/run_infinity.py 는 가중치를 읽을 때 transformers.modeling_utils.load_sharded_checkpoint 를 쓴다.
      이 함수는 transformers 4.x 에 있었고 5.x (venv_sglang 5.19.0, venv_vllm 5.22.2) 에서 없어졌다.
조치: 함수가 없을 때만, transformers 4.57 의 같은 함수와 같은 일을 하는 함수를 그 자리에 넣어 준다.
      (샤드 목록 json 을 읽고, 샤드마다 state_dict 를 읽어 model.load_state_dict(..., strict=False) 를 부른다.)
      transformers 에 함수가 있으면 아무것도 하지 않는다.  파일은 고치지 않고, 실행 중인 프로세스 안에서만 바뀐다.
동작 조건: 이 폴더가 PYTHONPATH 에 있고 INF_COMPAT=1 일 때만 (파이썬이 시작할 때 sitecustomize 를 자동으로 읽는다).
"""
import os

if os.environ.get("INF_COMPAT") == "1":
    try:
        import transformers.modeling_utils as _mu
        if not hasattr(_mu, "load_sharded_checkpoint"):
            import gc
            import json
            from functools import partial

            def load_sharded_checkpoint(model, folder, strict=True, prefer_safe=True):
                import torch
                idx_st = os.path.join(folder, "model.safetensors.index.json")
                idx_pt = os.path.join(folder, "pytorch_model.bin.index.json")
                use_st = os.path.isfile(idx_st) and (prefer_safe or not os.path.isfile(idx_pt))
                index_file = idx_st if use_st else idx_pt
                if not os.path.isfile(index_file):
                    raise ValueError(f"샤드 목록 파일이 없다: {idx_st} / {idx_pt}")
                with open(index_file, encoding="utf-8") as f:
                    index = json.load(f)
                shard_files = list(set(index["weight_map"].values()))
                loaded_keys = index["weight_map"].keys()
                model_keys = model.state_dict().keys()
                missing = [k for k in model_keys if k not in loaded_keys]
                unexpected = [k for k in loaded_keys if k not in model_keys]
                if strict and (missing or unexpected):
                    raise RuntimeError(f"Error(s) in loading state_dict for {model.__class__.__name__}: "
                                       f"missing {missing[:5]} unexpected {unexpected[:5]}")
                if use_st:
                    from safetensors.torch import load_file as loader
                else:
                    loader = partial(torch.load, map_location="cpu", weights_only=True)
                for shard in shard_files:
                    sd = loader(os.path.join(folder, shard))
                    model.load_state_dict(sd, strict=False)
                    del sd
                    gc.collect()
                return torch.nn.modules.module._IncompatibleKeys(missing, unexpected)

            _mu.load_sharded_checkpoint = load_sharded_checkpoint
            os.environ["INF_COMPAT_PATCHED"] = "load_sharded_checkpoint"
    except Exception as _e:                                   # noqa: BLE001
        os.environ["INF_COMPAT_ERROR"] = f"{type(_e).__name__}: {_e}"[:300]
